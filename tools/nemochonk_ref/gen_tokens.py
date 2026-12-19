# Tokenize fixed strings with llama.cpp's llama-tokenize (NemoChonk, tekken-num3) and store them as a test fixture.
# Usage: python3 -I tools/nemochonk_ref/gen_tokens.py <model.gguf> <llama-tokenize> > tools/nemochonk_ref/tokens.json
# Each text goes in through a file with --no-escape, so its bytes reach the tokenizer as they are. --no-bos: the
# fixture is `Tokenizer::encode`, which never adds BOS. Special tokens are parsed (llama-tokenize's default, and what
# the server does with a rendered prompt).
import ast
import json
import os
import subprocess
import sys
import tempfile

TEXTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "I'm sure it's DON'T we'll they've",
    "camelCaseWord HTTPServer XMLHttpRequest iPhone McDonald's ALLCAPS",
    "Grüße aus München – naïve café, déjà vu. ÉCOLE École aÉb ßẞ",
    "Привет, как дела? ПРИВЕТ мир. ПривЕТ",
    "東京は日本の首都です。今日はいい天気ですね！",
    "カタカナとひらがな、漢字の混在テキスト。「引用」『二重』",
    "北京是中国的首都。我们今天学习人工智能。",
    "繁體中文：臺灣的資訊科技產業。",
    "안녕하세요 세계! 한국어 토크나이저 테스트입니다.",
    "def f(x):\n    return x ** 2  # square\n",
    'fn main() {\n    println!("{}", 12345 + 0x7f);\n}\n',
    '<div class="a">&nbsp;</div>\n/* comment */ // path/to/file.rs',
    "1 12 123 1234 12345",
    "123456 1234567 3.14159 1,000,000 2026-12-18 v1.2.3",
    "０１２３ ①② ٣٤٥ Ⅻ 12３45",
    "emoji 🚀🔥👍🏽 👨‍👩‍👧 and symbols ∑∫√≈ ≠ ±",
    "   spaces\t\ttabs\n\n\n",
    "    indented\r\n\r\nwindows lines   trailing   ",
    "全角　スペース nbsp　　end",
    "a\n\nb\n \n c\n",
    "!!! ??? ... --- ___ *** /// //\n",
    "[INST]Hello[/INST]Hi there</s>",
    '<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]質問[/INST]',
    "[THINK]Let me think.[/THINK]The answer is 42.",
    '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>[TOOL_RESULTS]Sunny, 22°C[/TOOL_RESULTS]',
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f"}}][/AVAILABLE_TOOLS]',
    "https://example.com/path?query=1&x=y#frag user@example.org",
    "unbelievably antidisestablishmentarianism supercalifragilisticexpialidocious",
    "مرحبا بالعالم. नमस्ते दुनिया। สวัสดีครับ",
    "𠀋𡈽𪚲 ꙮ 𓀀 \U000e0041 ﻿",
    "Ünïcödé ÀÉÎÕÜ àéîõü",
    "日本語の文章に English words と数字 2026年12月18日 が混ざる。",
    # Rendered prompts (chat::Template::Mistral): thinking on, off, with a system prompt. One BOS each.
    '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]日本の首都はどこですか？[/INST]',
    '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]日本の首都はどこですか？[/INST]',
    '<s>[SYSTEM_PROMPT]あなたは簡潔に答えるアシスタントです。[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}'
    '[/MODEL_SETTINGS][INST]日本の首都はどこですか？[/INST]',
]


def tokenize(model, exe, text):
    with tempfile.NamedTemporaryFile("wb", delete=False) as f:
        f.write(text.encode("utf-8"))
    try:
        r = subprocess.run(
            [exe, "-m", model, "-f", f.name, "--no-escape", "--ids", "--log-disable", "--no-bos"],
            capture_output=True, text=True, check=True,
        )
    finally:
        os.unlink(f.name)
    line = [l for l in r.stdout.splitlines() if l.startswith("[")][-1]
    return ast.literal_eval(line)


out = [{"text": t, "ids": tokenize(sys.argv[1], sys.argv[2], t)} for t in TEXTS]
json.dump(out, sys.stdout, ensure_ascii=False, indent=0)
sys.stdout.write("\n")
