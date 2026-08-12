//! The whisper.cpp engine: model lifecycle (`SttLoad` / `SttUnload` /
//! `SttGetLoadState`) and inference, kept out of `main.rs` so the hook
//! implementations there stay a thin translation from the plugin protocol.
//!
//! Every whisper-rs call is blocking FFI into a C++ inference loop, so it
//! always runs inside [`tokio::task::spawn_blocking`] — never directly on the
//! async runtime the SDK drives the gRPC server on. One loaded
//! `WhisperContext` is shared behind an `Arc`; whisper.cpp is built for this
//! — a context is read-only once loaded, and [`WhisperContext::create_state`]
//! hands out a fresh, independently-mutable state per call.

use std::sync::Arc;

use astra_plugin_sdk::prelude::SttLoadState;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Everything a single `stt_transcribe` call needs from the plugin's config.
/// Plain data so it can be cloned into a `spawn_blocking` closure.
#[derive(Debug, Clone)]
pub struct Params {
    pub model_path: String,
    pub use_gpu: bool,
    pub threads: i32,
    pub beam_size: i32,
    pub temperature: f32,
    pub language: String,
    pub translate: bool,
    pub initial_prompt: String,
}

enum State {
    Unloaded,
    Ready {
        ctx: Arc<WhisperContext>,
        path: String,
        use_gpu: bool,
    },
    Failed(String),
}

pub struct Engine {
    state: tokio::sync::RwLock<State>,
}

impl Default for Engine {
    fn default() -> Self {
        Self { state: tokio::sync::RwLock::new(State::Unloaded) }
    }
}

impl Engine {
    /// Load `model_path`, unless it (with the same GPU setting) is already
    /// loaded — the daemon's idle-unload / reload cycle calls this often, and
    /// reloading a multi-gigabyte model on every call would make it painful.
    pub async fn load(&self, model_path: &str, use_gpu: bool) -> anyhow::Result<()> {
        if model_path.is_empty() {
            anyhow::bail!(
                "no model configured — set \"Model file\" in this plugin's settings \
                 to a whisper.cpp GGML/GGUF model path"
            );
        }
        if self.already_loaded(model_path, use_gpu).await {
            return Ok(());
        }

        let path = model_path.to_string();
        let result = tokio::task::spawn_blocking(move || {
            let mut params = WhisperContextParameters::default();
            params.use_gpu(use_gpu);
            WhisperContext::new_with_params(&path, params)
        })
        .await
        .map_err(|e| anyhow::anyhow!("model load task panicked: {e}"))?;

        let mut s = self.state.write().await;
        match result {
            Ok(ctx) => {
                *s = State::Ready { ctx: Arc::new(ctx), path: model_path.to_string(), use_gpu };
                Ok(())
            }
            Err(e) => {
                let msg = e.to_string();
                *s = State::Failed(msg.clone());
                Err(anyhow::anyhow!(msg))
            }
        }
    }

    pub async fn unload(&self) {
        *self.state.write().await = State::Unloaded;
    }

    pub async fn load_state(&self) -> SttLoadState {
        match &*self.state.read().await {
            State::Unloaded => SttLoadState::Unloaded,
            State::Ready { .. } => SttLoadState::Ready,
            State::Failed(msg) => SttLoadState::Failed(msg.clone()),
        }
    }

    async fn already_loaded(&self, model_path: &str, use_gpu: bool) -> bool {
        matches!(
            &*self.state.read().await,
            State::Ready { path, use_gpu: g, .. } if path == model_path && *g == use_gpu
        )
    }

    async fn context(&self, p: &Params) -> anyhow::Result<Arc<WhisperContext>> {
        if let State::Ready { ctx, path, use_gpu } = &*self.state.read().await {
            if path == &p.model_path && *use_gpu == p.use_gpu {
                return Ok(Arc::clone(ctx));
            }
        }
        // Lazy-load: covers a config change or a fresh install where
        // `preload` is off and `SttLoad` was never called.
        self.load(&p.model_path, p.use_gpu).await?;
        match &*self.state.read().await {
            State::Ready { ctx, .. } => Ok(Arc::clone(ctx)),
            State::Failed(msg) => anyhow::bail!("{msg}"),
            State::Unloaded => anyhow::bail!("model failed to load"),
        }
    }

    /// Transcribe one already-prepared (16 kHz mono f32) utterance.
    pub async fn transcribe(&self, samples: &[f32], p: &Params) -> anyhow::Result<String> {
        let ctx = self.context(p).await?;
        let params = p.clone();
        let samples = samples.to_vec();
        tokio::task::spawn_blocking(move || run_full(&ctx, &samples, &params))
            .await
            .map_err(|e| anyhow::anyhow!("transcription task panicked: {e}"))?
    }
}

fn run_full(ctx: &WhisperContext, samples: &[f32], p: &Params) -> anyhow::Result<String> {
    let mut state = ctx.create_state()?;
    let mut params = FullParams::new(SamplingStrategy::BeamSearch {
        beam_size: p.beam_size.max(1),
        patience: -1.0,
    });
    if !p.language.is_empty() {
        params.set_language(Some(&p.language));
    }
    params.set_translate(p.translate);
    if p.threads > 0 {
        params.set_n_threads(p.threads);
    }
    if !p.initial_prompt.is_empty() {
        params.set_initial_prompt(&p.initial_prompt);
    }
    params.set_temperature(p.temperature);
    // One short command per call, not a running dictation — both cut wasted
    // work rather than change what is heard.
    params.set_no_context(true);
    params.set_single_segment(true);
    params.set_suppress_blank(true);

    state.full(params, samples)?;
    let n = state.full_n_segments();
    let mut text = String::new();
    for i in 0..n {
        if let Some(seg) = state.get_segment(i) {
            text.push_str(&seg.to_str_lossy()?);
        }
    }
    Ok(text.trim().to_string())
}
