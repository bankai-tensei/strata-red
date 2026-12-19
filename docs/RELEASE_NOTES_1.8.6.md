# Strata-Red 1.8.6

Strata-Red is an unofficial fork of [RustingStrata](https://github.com/RustingStudio/RustingStrata) by Vasyl
Trefilov, tuned for the AMD Radeon RX 9070 XT on ROCm. It is not affiliated with or endorsed by the RustingStrata
project. RustingStrata License 1.0.

### RustingStrata 1.8.6 underneath

- Strata-Red now sits on RustingStrata 1.8.6 (through 1.8.5): DeepSeek-V4.1-Flash-1214 images and multi-GPU splits,
  `--kv q5` on CUDA, Vulkan and HIP, Pascal (sm_61) on CUDA, and upstream's fixes. Upstream's notes:
  [1.8.5](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.5),
  [1.8.6](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.6).
- **Sampling defaults now come from the GGUF** (upstream 1.8.5). Some Qwen4 files set a temperature of 1.0; for
  greedy replies pass `--temp 0` (or `temperature: 0` per request).
- Strata-Red's HIP decode for several chats at once, `--thinking-close wrap-up` and `--thinking-answer-room` are kept.
  The forced thinking close now follows the template: a bare `</think>` for Qwen4 (as 1.8.5 does), `</think>` and
  two newlines elsewhere, `[/THINK]` for NemoChonk.

### Mistral 5 NemoChonk Nano

- New: [Mistral 5 NemoChonk Nano](https://github.com/bankai-tensei/strata-red#nemochonk) 95B-A7B on the CPU and on HIP.
  Static hyper-connections, Gated DeltaProduct, NoPE MQA with the DSA indexer and the latent MoE, with decode, batched
  decode for `--parallel` and a chunked GPU prefill with expert staging.
- Its v15 chat template, `[THINK]` reasoning, tool calls and `reasoning_effort` (`low`/`high`/`max`; thinking off
  renders `low`, as the model has no "off").
- On the RX 9070 XT with the Q3_K_M file (47.6 GB): prompt 674 / 1108 / 1228 tok/s at 2048 / 4096 / 8192 tokens,
  decode 80 tok/s for one chat (`bench`), 51-55 tok/s total for 4 chats at once in `serve`.
- Limits: HIP only (Vulkan refuses it, CUDA is untested), no speculative decoding, `--vram-margin 2048` under WSL, a
  slower first minute after load. The README lists the environment switches.

### Qwen4 on the RX 9070 XT

- 4 chats at once, Qwen4-35B-A3B Q4_K_M, `--kv q8 --vram-margin 2048`: 129 tok/s without thinking and 148 with it,
  1.09× RustingStrata 1.8.6 (118 and 135) and the same as Strata-Red 1.8.4 (130 and 147).
- These are at margin 2048; the 1.8.4 numbers in its README were at 1024, where more experts fit.

### How it was tested

- One machine: RX 9070 XT 16 GB, Ryzen 7 5700X, 48 GB RAM, WSL2 Ubuntu with ROCm 7.2.4.
- Qwen4: three rounds each of Strata-Red 1.8.6, Strata-Red 1.8.4 and RustingStrata 1.8.6 in turn (16 chats without
  thinking and 8 with, 4 at a time); `tools/parity.py` against llama.cpp: 190-191/192 (1.8.4: 190, upstream 1.8.6:
  189); replies read on topic; the wrap-up close checked.
- NemoChonk: all 29 strict GPU-against-CPU cases on synthetic models pass, the real model's decode logits are
  byte-identical to the pre-merge branch, and replies in Japanese and English, with and without thinking, with a
  budget, a tool call and 4 at once read correct. Speed matched the pre-merge branch in turn (4 chats 52.8 against
  53.2 tok/s, prompt and decode within their spread).
- `cargo test --release` passes except four tests that fail on upstream 1.8.6 too (one needs `/sys/class/drm`, three
  Vulkan TurboQuant tests). The Windows binary was built with the release workflow's flags and runs.

### Binaries

- `strata-red-linux-x86_64` and `strata-red-windows-x86_64.exe` are built by GitHub Actions from the tag, as
  upstream's are: x86-64-v3, CPU, CUDA (NVRTC), Vulkan and HIP in one binary, every GPU library loaded at run time.
- HIP needs a ROCm runtime with hiprtc (the HIP SDK on Windows). The speed-ups above are HIP on an RX 9070 XT under
  WSL2; the binaries' CUDA and Vulkan paths are upstream's, and the Windows HIP path was not run here.
- Nothing is published to crates.io; `cargo install rustingstrata` installs upstream RustingStrata.

[Full changelog](https://github.com/bankai-tensei/strata-red/compare/strata-red-v1.8.4...strata-red-v1.8.6)
