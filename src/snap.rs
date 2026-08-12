//! Post-processing of the raw Whisper transcript: snap a near-miss back onto
//! the exact spelling of a known command phrase, and drop the phrases Whisper
//! invents over silence and room noise.
//!
//! Snapping is what tells a real command apart from a question about a
//! similar-sounding word. It compares the *whole* utterance to each
//! vocabulary phrase, so "поставь тайфер" (Whisper mishearing "таймер") is
//! close enough to "поставь таймер" to be corrected, while "что такое
//! таймер" — a real question, transcribed correctly — is not close enough to
//! "таймер" alone and passes through unchanged, exactly as said.

/// Phrases Whisper hallucinates over silence and low-level noise, mostly
/// bleeding in from the subtitle-heavy data it was trained on. Matched as a
/// case-insensitive substring because the model often pads them with partial
/// words on either side.
const HALLUCINATIONS: &[&str] = &[
    "продолжение следует",
    "субтитры сделал",
    "субтитры делал",
    "редактор субтитров",
    "корректор субтитров",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "ставьте лайк",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
];

/// Is `text` one of Whisper's known hallucinations rather than something the
/// user actually said?
pub fn is_hallucination(text: &str) -> bool {
    let normalized = text.to_lowercase();
    HALLUCINATIONS.iter().any(|h| normalized.contains(h))
}

fn normalize(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for i in 1..=n {
        curr[0] = i;
        for j in 1..=m {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

/// 1.0 for identical strings, 0.0 for nothing in common.
fn similarity(a: &str, b: &str) -> f32 {
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    1.0 - (levenshtein(a, b) as f32 / max_len as f32)
}

/// Snap `transcript` onto the closest phrase in `vocabulary` if it is close
/// enough, else return it unchanged.
///
/// `threshold` is `0.0..=1.0`; `1.0` (or an empty vocabulary) disables
/// snapping entirely — the transcript is always returned as Whisper produced
/// it. Ties go to the first, and therefore closest-declared, phrase.
pub fn snap(transcript: &str, vocabulary: &[String], threshold: f32) -> String {
    if threshold >= 1.0 || vocabulary.is_empty() {
        return transcript.to_string();
    }
    let norm_transcript = normalize(transcript);
    if norm_transcript.is_empty() {
        return transcript.to_string();
    }

    let mut best: Option<(&String, f32)> = None;
    for phrase in vocabulary {
        let sim = similarity(&norm_transcript, &normalize(phrase));
        if sim >= threshold && best.as_ref().is_none_or(|(_, b)| sim > *b) {
            best = Some((phrase, sim));
        }
    }

    match best {
        Some((phrase, _)) => phrase.clone(),
        None => transcript.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exact_match_is_returned_as_is() {
        let v = vec!["поставь таймер".to_string()];
        assert_eq!(snap("поставь таймер", &v, 0.78), "поставь таймер");
    }

    /// The whole point: a mis-hearing of a real command gets corrected.
    #[test]
    fn a_near_miss_is_snapped_to_the_vocabulary_spelling() {
        let v = vec!["поставь таймер".to_string()];
        assert_eq!(snap("поставь тайфер", &v, 0.78), "поставь таймер");
    }

    /// The other half of the point: a real question about the same word is
    /// far enough from the bare vocabulary entry that it is left alone.
    #[test]
    fn an_unrelated_question_about_the_word_is_left_alone() {
        let v = vec!["таймер".to_string()];
        assert_eq!(snap("что такое таймер", &v, 0.78), "что такое таймер");
    }

    #[test]
    fn empty_vocabulary_leaves_the_transcript_alone() {
        assert_eq!(snap("поставь таймер", &[], 0.78), "поставь таймер");
    }

    #[test]
    fn a_threshold_of_one_disables_snapping() {
        let v = vec!["поставь таймер".to_string()];
        assert_eq!(snap("поставь таймер", &v, 1.0), "поставь таймер");
    }

    #[test]
    fn the_closest_of_several_candidates_wins() {
        let v = vec!["выключи свет".to_string(), "выключи звук".to_string()];
        assert_eq!(snap("выключи звук", &v, 0.5), "выключи звук");
    }

    #[test]
    fn an_empty_transcript_is_left_alone() {
        let v = vec!["таймер".to_string()];
        assert_eq!(snap("", &v, 0.78), "");
    }

    #[test]
    fn hallucinations_are_detected_case_insensitively() {
        assert!(is_hallucination("Продолжение следует..."));
        assert!(is_hallucination("СУБТИТРЫ СДЕЛАЛ Иванов И."));
        assert!(is_hallucination("Thanks for watching!"));
    }

    #[test]
    fn real_speech_is_not_flagged() {
        assert!(!is_hallucination("поставь таймер на пять минут"));
        assert!(!is_hallucination("что такое таймер"));
    }
}
