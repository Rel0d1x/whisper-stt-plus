//! Decoding bias — the cheapest accuracy win an STT plugin has.
//!
//! Whisper conditions its decoder on an `initial_prompt`, and the daemon
//! already sends one: `SttTranscribeOptions.initial_prompt` carries the
//! configured wake-word spellings, because they measurably change what a
//! Whisper-class model hears. This module adds the user's own command phrases
//! to it, deduplicates, and keeps the result inside the prompt window.
//!
//! The window matters. Whisper's prompt is capped at `n_text_ctx / 2` tokens —
//! 224 for the multilingual models — and a prompt that overruns it is silently
//! truncated from the *left*, which would drop the daemon's wake words and keep
//! the tail of the vocabulary. So the daemon's prompt goes first and the
//! vocabulary is cut instead.

/// Roughly the byte budget for 224 tokens of Cyrillic or Latin text. Cyrillic
/// tokenises worse than English, so the estimate is deliberately conservative.
pub const PROMPT_BUDGET: usize = 700;

/// Split the settings textarea into phrases: one per line, blanks and
/// `#` comments dropped, whitespace collapsed.
pub fn vocabulary(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let phrase = line.split_whitespace().collect::<Vec<_>>().join(" ");
        // `eq_ignore_ascii_case` only folds ASCII — "СТОП" and "стоп" stay
        // unequal under it, so a Cyrillic vocabulary never deduped. Command
        // phrases are short, so a `to_lowercase` per comparison is cheap.
        let lower = phrase.to_lowercase();
        if !out.iter().any(|p| p.to_lowercase() == lower) {
            out.push(phrase);
        }
    }
    out
}

/// The prompt to hand the model: the daemon's hint first, then as much of the
/// vocabulary as fits.
pub fn build_prompt(daemon_prompt: &str, vocab: &[String], budget: usize) -> String {
    let head = daemon_prompt.trim();
    let mut out = String::new();
    if !head.is_empty() {
        out.push_str(head);
    }

    for phrase in vocab {
        // Already in the daemon's hint — adding it again spends budget to say
        // the same thing.
        if out.to_lowercase().contains(&phrase.to_lowercase()) {
            continue;
        }
        let sep = if out.is_empty() { "" } else { ", " };
        if out.len() + sep.len() + phrase.len() > budget {
            break;
        }
        out.push_str(sep);
        out.push_str(phrase);
    }

    // A prompt that reads like a sentence primes better than a bare list.
    if !out.is_empty() && !out.ends_with('.') {
        if out.len() + 1 <= budget {
            out.push('.');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blank_lines_and_comments_are_not_phrases() {
        let v = vocabulary("включи свет\n\n# заметка\n  выключи свет  \n");
        assert_eq!(v, ["включи свет", "выключи свет"]);
    }

    #[test]
    fn a_repeated_phrase_is_listed_once() {
        assert_eq!(vocabulary("стоп\nСТОП\nстоп").len(), 1);
    }

    /// The daemon's wake words are the part that must survive, so they lead.
    #[test]
    fn the_daemons_hint_comes_first() {
        let p = build_prompt("Астра", &vocabulary("включи свет"), PROMPT_BUDGET);
        assert!(p.starts_with("Астра"), "{p}");
        assert!(p.contains("включи свет"), "{p}");
    }

    #[test]
    fn the_vocabulary_is_cut_not_the_wake_word() {
        let long: String = (0..200).map(|i| format!("команда номер {i}\n")).collect();
        let p = build_prompt("Астра", &vocabulary(&long), PROMPT_BUDGET);
        assert!(p.starts_with("Астра"), "{p}");
        assert!(p.len() <= PROMPT_BUDGET, "over budget: {}", p.len());
    }

    #[test]
    fn a_phrase_already_in_the_hint_is_not_repeated() {
        let p = build_prompt("Астра, включи свет", &vocabulary("включи свет"), PROMPT_BUDGET);
        assert_eq!(p.matches("включи свет").count(), 1, "{p}");
    }

    #[test]
    fn no_hint_and_no_vocabulary_is_an_empty_prompt() {
        assert!(build_prompt("", &[], PROMPT_BUDGET).is_empty());
    }
}
