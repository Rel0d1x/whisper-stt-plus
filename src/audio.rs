//! Everything that happens to the microphone signal before the model sees it.
//!
//! The daemon ships f32-LE PCM, mono, at the rate it declares on the first
//! chunk (16 kHz in practice). Whisper wants f32 mono at exactly 16 kHz, at
//! roughly the loudness of its training data, and it degrades badly on an
//! utterance that is mostly silence — which is what a wake-word seed dump plus
//! a two-word command looks like.
//!
//! No dependencies: every function here is arithmetic on a `Vec<f32>`, and all
//! of it is unit-tested without a model.

/// The only rate whisper.cpp accepts.
pub const TARGET_RATE: u32 = 16_000;

/// How the signal should be conditioned. Mirrors the plugin's settings so this
/// module never has to know what a `Settings` is.
#[derive(Debug, Clone, Copy)]
pub struct Prep {
    pub normalize: bool,
    pub target_rms: f32,
    pub max_gain: f32,
    pub trim: bool,
    pub silence_threshold: f32,
    /// Silence to keep either side of the speech, so the model still hears the
    /// attack of the first word.
    pub keep_ms: u32,
    /// Whisper's own window. Anything shorter is padded rather than truncated
    /// by the model's internal buffer.
    pub min_len_ms: u32,
}

impl Default for Prep {
    fn default() -> Self {
        Self {
            normalize: true,
            target_rms: 0.08,
            max_gain: 12.0,
            trim: true,
            silence_threshold: 0.005,
            keep_ms: 120,
            min_len_ms: 1_000,
        }
    }
}

/// What `prepare` produced, and what it had to do to get there.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// 16 kHz mono f32, ready for `WhisperState::full`.
    pub samples: Vec<f32>,
    /// Length of the speech region *before* padding, in milliseconds. This is
    /// the number to compare against a minimum-speech setting; `samples.len()`
    /// is not, because it includes the pad.
    pub speech_ms: u32,
    /// The gain that was applied. > 1 means the microphone was quiet.
    pub gain: f32,
    /// RMS of the incoming signal, before anything was done to it.
    pub input_rms: f32,
}

/// Decode the daemon's wire format: f32 little-endian, four bytes a sample.
///
/// A trailing partial sample is dropped rather than mis-parsed — a chunk
/// boundary that is not a multiple of four is a bug somewhere else, and
/// guessing at it would make it invisible.
pub fn decode_f32_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Linear resampling to 16 kHz.
///
/// Linear interpolation is not a good resampler in general. It is good enough
/// here because the daemon already captures at 16 kHz, so this path normally
/// does nothing at all; it exists so that a daemon that one day declares 48 kHz
/// produces speech instead of a chipmunk.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || input.is_empty() {
        return input.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 / ratio;
        let lo = src.floor() as usize;
        let hi = (lo + 1).min(input.len() - 1);
        let frac = (src - lo as f64) as f32;
        let a = input[lo.min(input.len() - 1)];
        let b = input[hi];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Remove the DC offset some USB microphones carry. Left in place it eats
/// headroom and biases every RMS measurement below.
pub fn remove_dc(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let mean = samples.iter().map(|s| *s as f64).sum::<f64>() / samples.len() as f64;
    if mean.abs() < 1e-6 {
        return;
    }
    let mean = mean as f32;
    for s in samples.iter_mut() {
        *s -= mean;
    }
}

/// Root mean square — the loudness measure used everywhere in this module.
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// Bring the utterance to `target_rms`, never amplifying by more than
/// `max_gain` and never clipping.
///
/// The gain cap is the load-bearing half: without it, a session that captured
/// nothing at all gets multiplied until the room noise is as loud as speech,
/// and the model dutifully invents words for it.
pub fn normalize(samples: &mut [f32], target_rms: f32, max_gain: f32) -> f32 {
    let current = rms(samples);
    if current <= 1e-6 {
        return 1.0;
    }
    let mut gain = (target_rms / current).min(max_gain.max(1.0));
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak * gain > 0.99 {
        gain = 0.99 / peak.max(1e-6);
    }
    if (gain - 1.0).abs() < 0.01 {
        return 1.0;
    }
    for s in samples.iter_mut() {
        *s *= gain;
    }
    gain
}

/// The half-open sample range that holds speech, by short-window RMS.
///
/// Returns `None` when nothing in the buffer crosses the threshold — which is
/// the answer to "was anything said", and the caller is expected to treat it as
/// an empty transcript rather than as an error.
pub fn speech_range(samples: &[f32], rate: u32, threshold: f32, keep_ms: u32) -> Option<(usize, usize)> {
    if samples.is_empty() {
        return None;
    }
    let window = ((rate as f32) * 0.02).max(1.0) as usize; // 20 ms
    let keep = ((rate as u64 * keep_ms as u64) / 1000) as usize;

    let mut first: Option<usize> = None;
    let mut last: usize = 0;
    let mut i = 0;
    while i < samples.len() {
        let end = (i + window).min(samples.len());
        if rms(&samples[i..end]) > threshold {
            if first.is_none() {
                first = Some(i);
            }
            last = end;
        }
        i = end;
    }

    let first = first?;
    let start = first.saturating_sub(keep);
    let stop = (last + keep).min(samples.len());
    Some((start, stop))
}

/// Pad with silence up to `min_len_ms`, because whisper.cpp pads internally
/// anyway and doing it here keeps the sample count honest in the logs.
pub fn pad_to(mut samples: Vec<f32>, rate: u32, min_len_ms: u32) -> Vec<f32> {
    let min = ((rate as u64 * min_len_ms as u64) / 1000) as usize;
    if samples.len() < min {
        samples.resize(min, 0.0);
    }
    samples
}

/// Wire bytes in, model-ready samples out.
pub fn prepare(bytes: &[u8], sample_rate: u32, p: Prep) -> Prepared {
    let mut samples = decode_f32_le(bytes);
    let rate = if sample_rate == 0 { TARGET_RATE } else { sample_rate };
    if rate != TARGET_RATE {
        samples = resample(&samples, rate, TARGET_RATE);
    }
    remove_dc(&mut samples);
    let input_rms = rms(&samples);

    let speech: Vec<f32> = if p.trim {
        match speech_range(&samples, TARGET_RATE, p.silence_threshold, p.keep_ms) {
            Some((a, b)) => samples[a..b].to_vec(),
            // Nothing crossed the threshold. Report zero speech and let the
            // caller decide; handing the model a buffer of room tone is how
            // "Продолжение следует..." ends up in the command queue.
            None => Vec::new(),
        }
    } else {
        samples
    };

    let speech_ms = ((speech.len() as u64 * 1000) / TARGET_RATE as u64) as u32;
    let mut out = speech;
    let gain = if p.normalize && !out.is_empty() {
        normalize(&mut out, p.target_rms, p.max_gain)
    } else {
        1.0
    };
    if !out.is_empty() {
        out = pad_to(out, TARGET_RATE, p.min_len_ms);
    }

    Prepared {
        samples: out,
        speech_ms,
        gain,
        input_rms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(ms: u32, amp: f32) -> Vec<f32> {
        let n = (TARGET_RATE as u64 * ms as u64 / 1000) as usize;
        (0..n)
            .map(|i| amp * (i as f32 * 0.05).sin())
            .collect()
    }

    fn to_bytes(samples: &[f32]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn decodes_four_bytes_per_sample() {
        let s = vec![0.5f32, -0.25, 0.0];
        assert_eq!(decode_f32_le(&to_bytes(&s)), s);
    }

    #[test]
    fn a_trailing_partial_sample_is_dropped_not_guessed() {
        let mut b = to_bytes(&[1.0f32]);
        b.push(0x7f);
        assert_eq!(decode_f32_le(&b).len(), 1);
    }

    #[test]
    fn resampling_48k_to_16k_thirds_the_sample_count() {
        let input = tone(100, 0.3);
        let up: Vec<f32> = input.iter().flat_map(|s| [*s, *s, *s]).collect();
        let back = resample(&up, 48_000, 16_000);
        assert!((back.len() as i64 - input.len() as i64).abs() <= 2, "{}", back.len());
    }

    #[test]
    fn dc_offset_goes_away() {
        let mut s: Vec<f32> = tone(50, 0.2).iter().map(|v| v + 0.4).collect();
        remove_dc(&mut s);
        assert!(rms(&s) < 0.4, "the offset still dominates: {}", rms(&s));
    }

    #[test]
    fn a_quiet_microphone_is_brought_up() {
        let mut s = tone(500, 0.005);
        let gain = normalize(&mut s, 0.08, 12.0);
        assert!(gain > 5.0, "gain {gain}");
        assert!(rms(&s) > 0.02, "rms {}", rms(&s));
    }

    /// The cap is what stops a silent room from being amplified into speech.
    #[test]
    fn silence_is_not_amplified_without_limit() {
        let mut s = vec![0.00001f32; 16_000];
        let gain = normalize(&mut s, 0.08, 12.0);
        assert!(gain <= 12.0, "gain {gain}");
    }

    #[test]
    fn normalising_never_clips() {
        let mut s = tone(200, 0.9);
        normalize(&mut s, 0.5, 12.0);
        assert!(s.iter().all(|v| v.abs() <= 1.0), "clipped");
    }

    #[test]
    fn silence_around_the_words_is_trimmed() {
        let mut buf = vec![0.0f32; TARGET_RATE as usize * 3]; // 3 s of nothing
        buf.extend(tone(400, 0.3)); // the command
        buf.extend(vec![0.0f32; TARGET_RATE as usize * 2]);

        let prepared = prepare(&to_bytes(&buf), TARGET_RATE, Prep::default());
        assert!(prepared.speech_ms >= 400, "speech was cut: {}", prepared.speech_ms);
        assert!(prepared.speech_ms < 1_000, "silence was kept: {}", prepared.speech_ms);
    }

    /// A wake-word session with nothing in it must be distinguishable from one
    /// with a whispered command — this is the check the model never gets to run.
    #[test]
    fn an_empty_room_reports_zero_speech() {
        let buf = vec![0.0f32; TARGET_RATE as usize * 4];
        let prepared = prepare(&to_bytes(&buf), TARGET_RATE, Prep::default());
        assert_eq!(prepared.speech_ms, 0);
        assert!(prepared.samples.is_empty());
    }

    #[test]
    fn short_speech_is_padded_to_the_window() {
        let prepared = prepare(&to_bytes(&tone(300, 0.3)), TARGET_RATE, Prep::default());
        assert_eq!(prepared.samples.len(), TARGET_RATE as usize, "padded to 1 s");
        assert_eq!(prepared.speech_ms, 300, "but the speech length is honest");
    }
}
