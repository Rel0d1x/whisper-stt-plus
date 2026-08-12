//! Whisper STT+ — a local speech-to-text provider for Astra built on
//! whisper.cpp, tuned for short spoken commands rather than dictation.
//!
//! Three things beyond a bare whisper.cpp wrapper, each documented where it
//! lives:
//! - [`audio`] gain-normalises and silence-trims the utterance before it
//!   reaches the model, so a quiet mic or an empty wake-word session doesn't
//!   turn into an invented transcript.
//! - [`bias`] puts the user's own command phrases into Whisper's decoding
//!   prompt, so they are less likely to be misheard in the first place.
//! - [`snap`] compares the finished transcript against that same vocabulary
//!   and corrects a near-miss back to the exact phrase — but only when the
//!   *whole* utterance is close to a known command. That last part is what
//!   keeps a real question about a similar-sounding word ("что такое
//!   таймер") from being folded into the command it merely resembles
//!   ("таймер"): it is not close enough to be snapped, so it reaches Astra as
//!   the free-text question it was.
//!
//! Real transcription (`engine`) is behind the `whisper` feature (default
//! on). `cargo build --no-default-features` still builds and runs every hook
//! above — including the empty-buffer and hallucination paths, which need no
//! model at all — for machines without a C++ toolchain.

mod audio;
mod bias;
#[cfg(feature = "whisper")]
mod engine;
mod snap;

use astra_plugin_sdk::prelude::*;
#[cfg(not(feature = "whisper"))]
use astra_plugin_sdk::unimplemented;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct WhisperConfig {
    pub model_path: String,
    pub language: String,
    pub translate: bool,
    pub use_gpu: bool,
    pub preload: bool,
    pub threads: i32,
    pub beam_size: i32,
    pub temperature: f32,
    pub vocabulary: String,
    pub snap_threshold: f32,
    pub filter_hallucinations: bool,
    pub normalize_audio: bool,
    pub target_rms: f32,
    pub max_gain: f32,
    pub trim_silence: bool,
    pub silence_threshold: f32,
    pub min_speech_ms: u32,
    pub partials: bool,
    pub partial_interval_ms: u32,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            language: "ru".into(),
            translate: false,
            use_gpu: true,
            preload: true,
            threads: 0,
            beam_size: 5,
            temperature: 0.0,
            vocabulary: String::new(),
            snap_threshold: 0.78,
            filter_hallucinations: true,
            normalize_audio: true,
            target_rms: 0.08,
            max_gain: 12.0,
            trim_silence: true,
            silence_threshold: 0.005,
            min_speech_ms: 200,
            partials: false,
            partial_interval_ms: 900,
        }
    }
}

impl WhisperConfig {
    fn prep(&self) -> audio::Prep {
        audio::Prep {
            normalize: self.normalize_audio,
            target_rms: self.target_rms,
            max_gain: self.max_gain,
            trim: self.trim_silence,
            silence_threshold: self.silence_threshold,
            keep_ms: 120,
            min_len_ms: 1_000,
        }
    }

    fn vocabulary_list(&self) -> Vec<String> {
        bias::vocabulary(&self.vocabulary)
    }
}

pub struct WhisperSttPlus {
    config: Config<WhisperConfig>,
    #[cfg(feature = "whisper")]
    engine: engine::Engine,
}

impl Default for WhisperSttPlus {
    fn default() -> Self {
        Self {
            config: Config::default(),
            #[cfg(feature = "whisper")]
            engine: engine::Engine::default(),
        }
    }
}

#[async_trait]
impl PluginCapability for WhisperSttPlus {
    type Config = WhisperConfig;

    async fn on_start(&self, _ctx: &PluginContext) -> anyhow::Result<()> {
        #[cfg(feature = "whisper")]
        {
            // `.get()`, not `.load()`: the guard the latter returns is
            // thread-local and must not be held across an `.await`.
            let cfg = self.config.get();
            if cfg.preload && !cfg.model_path.is_empty() {
                // A bad model path shouldn't take the whole plugin down at
                // startup — `stt_load_state` reports `Failed` and the daemon
                // (or the user, via `health_check`) finds out from there.
                let _ = self.engine.load(&cfg.model_path, cfg.use_gpu).await;
            }
        }
        Ok(())
    }

    async fn on_config(&self, _ctx: &PluginContext, config: WhisperConfig) {
        self.config.store(config);
    }

    async fn stt_languages(&self) -> Vec<String> {
        vec!["ru".into(), "en".into(), "uk".into(), "de".into(), "fr".into(), "es".into()]
    }

    async fn stt_transcribe(
        &self,
        _ctx: &PluginContext,
        audio_bytes: &[u8],
        sample_rate: u32,
        options: &SttOptions,
    ) -> anyhow::Result<SttEvent> {
        let cfg = self.config.get();
        let prepared = audio::prepare(audio_bytes, sample_rate, cfg.prep());
        tracing::debug!(
            speech_ms = prepared.speech_ms,
            gain = prepared.gain,
            input_rms = prepared.input_rms,
            "prepared utterance"
        );

        // Nothing crossed the silence gate — answer with an honest empty
        // transcript instead of handing the model room tone, which is how
        // "Продолжение следует..." ends up in the command queue.
        if prepared.speech_ms < cfg.min_speech_ms {
            return Ok(SttEvent::transcript("").with_language(cfg.language.clone()));
        }

        let vocab = cfg.vocabulary_list();
        let prompt = bias::build_prompt(&options.initial_prompt, &vocab, bias::PROMPT_BUDGET);
        let language = if options.language.is_empty() {
            cfg.language.clone()
        } else {
            options.language.clone()
        };

        #[cfg(feature = "whisper")]
        let raw = self
            .engine
            .transcribe(
                &prepared.samples,
                &engine::Params {
                    model_path: cfg.model_path.clone(),
                    use_gpu: cfg.use_gpu,
                    threads: cfg.threads,
                    beam_size: cfg.beam_size,
                    temperature: cfg.temperature,
                    language: language.clone(),
                    translate: cfg.translate,
                    initial_prompt: prompt,
                },
            )
            .await?;

        #[cfg(not(feature = "whisper"))]
        let raw: String = {
            let _ = prompt;
            anyhow::bail!(
                "built without the `whisper` feature — no recognizer available. \
                 Rebuild with `cargo build --release` (whisper is the default feature)."
            );
        };

        let text = raw.trim();
        if cfg.filter_hallucinations && snap::is_hallucination(text) {
            return Ok(SttEvent::transcript("").with_language(language));
        }

        let text = if text.is_empty() {
            String::new()
        } else {
            snap::snap(text, &vocab, cfg.snap_threshold)
        };

        Ok(SttEvent::transcript(text).with_language(language))
    }

    async fn stt_load(&self, _ctx: &PluginContext, req: SttLoadRequest) -> anyhow::Result<()> {
        #[cfg(feature = "whisper")]
        {
            let path = if req.model_path.is_empty() {
                self.config.load().model_path.clone()
            } else {
                req.model_path
            };
            self.engine.load(&path, req.use_gpu).await
        }
        #[cfg(not(feature = "whisper"))]
        {
            let _ = req;
            Err(unimplemented("stt_load"))
        }
    }

    async fn stt_unload(&self, _ctx: &PluginContext) -> anyhow::Result<()> {
        #[cfg(feature = "whisper")]
        {
            self.engine.unload().await;
            Ok(())
        }
        #[cfg(not(feature = "whisper"))]
        Err(unimplemented("stt_unload"))
    }

    async fn stt_load_state(&self, _ctx: &PluginContext) -> anyhow::Result<SttLoadState> {
        #[cfg(feature = "whisper")]
        {
            Ok(self.engine.load_state().await)
        }
        #[cfg(not(feature = "whisper"))]
        Ok(SttLoadState::NotNeeded)
    }

    async fn health_check(&self) -> (bool, String) {
        #[cfg(feature = "whisper")]
        {
            let state = self.engine.load_state().await;
            let healthy = !matches!(state, SttLoadState::Failed(_));
            (healthy, format!("{state:?}"))
        }
        #[cfg(not(feature = "whisper"))]
        (false, "built without the `whisper` feature".into())
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    astra_plugin_sdk::run(WhisperSttPlus::default()).await
}
