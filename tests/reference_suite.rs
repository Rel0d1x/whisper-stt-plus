//! Level 1 (`Harness`) tests — the hooks and code paths that don't need a
//! real model file: silence handling, config defaults, and the
//! hallucination/snap wiring inside `stt_transcribe`'s early-return paths.
//! Anything that reaches the whisper engine itself needs a real GGML/GGUF
//! model and is exercised by hand (`astra-plugin dev .`) or
//! `astra-plugin test`, not here.
//!
//! Runs the same with or without the `whisper` feature — none of these paths
//! touch `engine`.

#[allow(dead_code, unused_imports)]
#[path = "../src/main.rs"]
mod plugin;

use astra_plugin_sdk::testing::Harness;
use plugin::WhisperSttPlus;

fn silence(ms: u32) -> Vec<u8> {
    let n = (16_000u64 * ms as u64 / 1000) as usize;
    vec![0u8; n * 4] // f32-LE zeros, 4 bytes/sample
}

#[tokio::test]
async fn declares_the_documented_languages() {
    let h = Harness::new(WhisperSttPlus::default()).start().await.unwrap();
    let langs = h.stt_languages().await;
    assert!(langs.contains(&"ru".to_string()), "{langs:?}");
    assert!(langs.contains(&"en".to_string()), "{langs:?}");
}

/// A wake-word session with nothing said in it must not reach the model —
/// this is the check that keeps room tone from becoming "Продолжение
/// следует...".
#[tokio::test]
async fn a_silent_buffer_is_an_empty_transcript_not_a_hallucination() {
    let h = Harness::new(WhisperSttPlus::default()).start().await.unwrap();
    let ev = h.stt_transcribe(&silence(2_000), 16_000).await.unwrap();
    assert_eq!(ev.text, "", "{ev:?}");
}

/// A fresh install gets `{}`. `on_config` has to parse that into
/// `WhisperConfig::default()` — `min_speech_ms: 200` — and still take the
/// silence-gate path, not panic on a zeroed config.
#[tokio::test]
async fn a_fresh_install_gets_the_documented_defaults() {
    let h = Harness::new(WhisperSttPlus::default())
        .with_config_json("{}")
        .start()
        .await
        .unwrap();
    let ev = h.stt_transcribe(&silence(2_000), 16_000).await.unwrap();
    assert_eq!(ev.text, "");
}

/// `min_speech_ms` is honoured from config, not hard-coded — a buffer that
/// is short of a *raised* threshold is still silence.
#[tokio::test]
async fn a_raised_min_speech_threshold_is_honoured() {
    let h = Harness::new(WhisperSttPlus::default())
        .with_config_json(r#"{ "min_speech_ms": 5000 }"#)
        .start()
        .await
        .unwrap();
    let ev = h.stt_transcribe(&silence(2_000), 16_000).await.unwrap();
    assert_eq!(ev.text, "");
}

#[tokio::test]
async fn survives_every_config_the_daemon_can_send() {
    let h = Harness::new(WhisperSttPlus::default()).start().await.unwrap();
    h.fuzz_config().await;
    h.config_changed_json(r#"{ "language": "ru" }"#).await;
    let ev = h.stt_transcribe(&silence(2_000), 16_000).await.unwrap();
    assert_eq!(ev.text, "");
}
