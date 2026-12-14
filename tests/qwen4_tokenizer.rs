//! Needs a Qwen4 GGUF (`common::qwen4_path`, `STRATA_QWEN4`) and STRATA_QWEN4_TOKENIZER (the reference
//! `tokenizer-compat/tokenizer.json` from the Qwen/Qwen4-35B-A3B repo). Skips when either is missing.
use rusting_strata::{gguf::Gguf, tokenizer::Tokenizer};
mod common;

#[test]
fn gguf_tokenizer_matches_tokenizer_json() {
    let (Some(m), Ok(j)) = (common::qwen4_path(), std::env::var("STRATA_QWEN4_TOKENIZER")) else {
        eprintln!("SKIP: no Qwen4 file or STRATA_QWEN4_TOKENIZER unset");
        return;
    };
    let g = Gguf::open(&m).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let reference = tokenizers::Tokenizer::from_file(&j).unwrap();
    let texts = [
        "The capital of France is Paris.",
        "Hello world! I'm testing   whitespace\n\n\tand tabs.",
        "fn main() {\n    println!(\"{}\", 12345 + 0x7f);\n}\n",
        "Grüße aus München – naïve café, déjà vu.",
        "東京は日本の首都です。北京是中国的首都。",
        "Привет, как дела? Это тест токенизатора.",
        "مرحبا بالعالم. नमस्ते दुनिया। 안녕하세요 세계",
        "emoji 🚀🔥👍🏽 and symbols ∑∫√≈ ≠ ±",
        "    indented\r\n\r\nwindows lines   trailing   ",
        "unbelievably antidisestablishmentarianism supercalifragilisticexpialidocious",
        "https://example.com/path?query=1&x=y#frag user@example.org",
        "3.14159265358979 1,000,000 2026-12-04T05:08:34Z",
    ];
    for t in texts {
        let ours = tok.encode(t).unwrap();
        let want = reference.encode(t, false).unwrap().get_ids().to_vec();
        assert_eq!(ours, want, "token ids differ for {t:?}");
    }
    // Each vocab entry's own text: ignore_merges decides these when no merge path reaches the whole pre-token.
    let mut differ = vec![];
    for id in 0..tok.vocab_size() as u32 {
        if tok.is_special(id) { continue }
        let Ok(t) = std::str::from_utf8(tok.token_bytes(id)) else { continue };
        let want = reference.encode(t, false).unwrap().get_ids().to_vec();
        if tok.encode(t).unwrap() != want { differ.push(id) }
    }
    assert!(differ.is_empty(), "{} vocab entries tokenize differently, first ids {:?}", differ.len(), &differ[..differ.len().min(10)]);
}

/// `--thinking-close wrap-up`: the injected text tokenizes with `</think>` as its one special token and decodes back
/// to itself, so the reply text (and its reasoning / answer split) is what the Python strata server injects.
/// Needs only the Qwen4 file (`STRATA_QWEN4`; the first shard of a split file holds the tokenizer). Skips when missing.
#[test]
fn thinking_wrap_up_tokens() {
    use rusting_strata::chat::{THINK_WRAP_UP, THINK_WRAP_UP_SENTENCE};
    let Some(m) = common::qwen4_path() else { return };
    let g = Gguf::open(&m).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let close = tok.token_id("</think>").expect("no </think> token");
    assert!(tok.is_special(close) || tok.decode(&[close]).unwrap() == "</think>");
    let ids = tok.encode(THINK_WRAP_UP).unwrap();
    assert_eq!(ids.iter().filter(|&&t| t == close).count(), 1, "{ids:?}");
    assert_eq!(tok.decode(&ids).unwrap(), THINK_WRAP_UP);
    let at = ids.iter().position(|&t| t == close).unwrap();
    assert_eq!(tok.decode(&ids[..at]).unwrap(), format!("{THINK_WRAP_UP_SENTENCE}\n"));
    assert_eq!(tok.decode(&ids[at + 1..]).unwrap(), "\n\n");
    eprintln!("wrap-up: {} tokens {ids:?}", ids.len());
}
