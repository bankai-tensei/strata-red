<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/strata-red-logo-dark.svg">
    <img alt="Strata-Red" src="docs/brand/strata-red-logo-light.svg" width="560">
  </picture>
</p>

<p align="center">
  <b>An unofficial fork of <a href="https://github.com/RustingStudio/RustingStrata">RustingStrata</a> by Vasyl Trefilov,
  tuned for the AMD Radeon RX 9070 XT (RDNA4, gfx1201) on ROCm.</b><br>
  Based on RustingStrata 1.8.6 · RustingStrata License 1.0 · not affiliated with or endorsed by the RustingStrata project
</p>

<p align="center"><b>1.09× RustingStrata 1.8.6, 4 chats at once on one RX 9070 XT, and Mistral 5 NemoChonk Nano on HIP.</b></p>

---

Strata-Red keeps RustingStrata as it is (a pure-Rust GGUF engine for MoE models that do not fit in VRAM, with the
experts that do not fit running on the CPU beside the GPU) and changes the HIP backend's decode of several chats at
once (`serve --parallel N`). It also runs **Mistral 5 NemoChonk Nano** (95B-A7B) on the CPU and on HIP; see
[NemoChonk](#nemochonk). Everything else, and the upstream documentation, is RustingStrata's:
[the upstream README](docs/RUSTINGSTRATA_README.md), [USAGE.md](docs/USAGE.md), [HIP.md](docs/HIP.md).

## Numbers (Qwen4)

Three builds on the same machine, the same model file and the same load, in turn (one round of each, then the next
round):

- **RustingStrata 1.8.6**, the upstream release, built from its tag.
- **Strata-Red 1.8.4**, the previous release (tag `strata-red-v1.8.4`).
- **Strata-Red 1.8.6**, this release.

The machine: an RX 9070 XT 16 GB, a Ryzen 7 5700X and 48 GB RAM, under WSL2 (Ubuntu, ROCm 7.2.4). The model:
Qwen4-35B-A3B Q4_K_M (21 GB, so part of the experts run on the CPU). Each build served 4 slots with 32K context,
`--kv q8 --vram-margin 2048`, calibrated (`rustingstrata calibrate`).

Each round restarts the server and sends one warm-up request. Then it sends 16 chats without thinking (up to 512
tokens each) and 8 with thinking (up to 2048), 4 at a time, greedy. Total tok/s is completion tokens over wall time.
Every round:

| total tok/s, 4 chats at once | No thinking | Thinking | Experts on the GPU |
|---|---|---|---|
| RustingStrata 1.8.6 | 118.6 / 121.5 / 115.0 | 137.3 / 135.2 / 133.5 | 4290-4300 |
| Strata-Red 1.8.4 | 129.9 / 128.9 / 129.6 | 146.2 / 151.3 / 144.4 | 4440-4450 |
| **Strata-Red 1.8.6** | **128.6 / 130.3 / 129.3** | **144.4 / 145.4 / 153.6** | 4450 |
| Strata-Red 1.8.6 against RustingStrata 1.8.6 | **1.09×** | **1.09×** | |
| Strata-Red 1.8.6 against Strata-Red 1.8.4 | 1.00× | 1.00× | |

- The ratios are of the means of the three rounds.
- Strata-Red 1.8.6 is as fast as Strata-Red 1.8.4: the upstream changes between 1.8.4 and 1.8.6 neither help nor
  hurt this load.
- RustingStrata 1.8.6 keeps about 270 MB more for weights and state, so about 150 fewer experts fit on the GPU.
- Thinking replies run until they end or reach 2048 tokens, so their totals move more between rounds (up to about 6%).
- The work is in the batched decode step. One chat at a time was not measured for this release; on 1.8.4 it was the
  same as upstream.

### Earlier numbers (1.8.4, margin 1024)

The 1.8.4 release was measured at `--vram-margin 1024`, against Strata (the Qwen4 port of the
[Strata](https://github.com/Niko1221/Strata) MoE engine for RDNA4, [markldn/Strata](https://github.com/markldn/Strata),
branch `qwen4-35b-a3b-port`, built from source for gfx1201). Margin 2048 leaves the experts less VRAM, so the numbers
above are not comparable with these.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/throughput-dark.svg">
    <img alt="4 chats at once, total tok/s, 1.8.4 at margin 1024. No thinking: Strata 97.0, RustingStrata 1.8.4 130.6, Strata-Red 144.5. Thinking: 120.3, 149.0, 167.6" src="docs/brand/throughput-light.svg" width="680">
  </picture>
</p>

| total tok/s, 4 chats at once, margin 1024 | No thinking | Thinking |
|---|---|---|
| Strata | 96 / 98 | 120 / 121 / 120 |
| RustingStrata 1.8.4 | 130.0 / 131.1 | 152.3 / 145.7 |
| Strata-Red 1.8.4 | 142.0 / 147.0 | 164.5 / 170.6 |

## NemoChonk

Strata-Red runs Mistral 5 NemoChonk Nano 95B-A7B (GGUF arch `nemochonk`) on the CPU and on HIP. Measured with the
Q3_K_M file (47.6 GB, about the size of the 48 GB of RAM it ran with, so part of it is read from disk) on the same RX 9070 XT
machine, `--kv q8 --vram-margin 2048`, calibrated.

**What works**

- The model: static hyper-connections (3 streams), Gated DeltaProduct layers, NoPE MQA with the DSA lightning
  indexer, clamped relu² FFNs and the latent MoE (sigmoid router, shared expert). CPU forward, and on HIP: decode,
  batched decode for `--parallel`, and a chunked GPU prefill with expert staging. The experts that do not fit in VRAM
  run on the CPU, as for every MoE model in RustingStrata.
- The chat template of tokenizer v15 (the official one): system prompt, tools, `[MODEL_SETTINGS]` with the effort,
  `[THINK]...[/THINK]` reasoning, `[TOOL_CALLS]`. Tool calls, streaming, the Anthropic Messages API, the thinking
  budget (`--thinking-close`, `--thinking-answer-room`) and the prefix cache work as for other models.
- `reasoning_effort` (top level or in `chat_template_kwargs`): `high`/`medium` render `high`, `max`/`xhigh` render
  `max`, `low`/`minimal` render `low`. Thinking off (`off`, `none`, `enable_thinking: false`) renders `low`: the model
  has no "off". Nothing given renders `high`.

**Speed** (Strata-Red 1.8.6, best of the reps; `bench` at ctx 16384 with `--short 1`, 3192 experts on the GPU; `serve`
with 4 slots and 32K context, 2800 experts on the GPU, short prompts, temperature 0.7, a fresh server each run):

| | tok/s |
|---|---|
| Prompt, 2048 tokens (`bench --pp 2048`) | 674 |
| Prompt, 4096 tokens | 1108 |
| Prompt, 8192 tokens | 1228 |
| Decode, 1 chat, 300 tokens (`bench --pp 512 --tg 300`) | 80 |
| `serve`, 1 chat of 768 tokens, thinking off | 59-63 |
| `serve`, 4 chats of 512 tokens at once, total, thinking off | 51-55 |

**Switches** (environment; the defaults are the measured best here):

| Variable | Default | What it does |
|---|---|---|
| `STRATA_NC_PREFILL=0` | on | Back to prompt forwards of 17 tokens instead of the chunked prefill (much slower on long prompts). |
| `STRATA_NC_CHUNK=N` | the load's chunk, at most 2048 | Tokens a prefill chunk. The prefill buffer (about 650 MB at 2048) takes VRAM from the experts; 1024 leaves more. |
| `STRATA_NC_ASYNC_SWAP=0` | on | Expert-cache swaps upload in the background; 0 makes them wait (slower in 4-chat decode). |
| `STRATA_NC_ARENA=1` | off | Experts in one arena: about 11% more fit, but the first minute after load and 4-chat decode were slower here. |
| `STRATA_EXPERT_MB=N` | from free VRAM | Pins the expert budget (as for every model), for comparable runs. |

**Known limits**

- **Margin 2048 under WSL.** With less, the first expert upload can hang at load, as for Qwen4.
- **The first minute after load can be slower:** the first chat after load ran at 29-30 tok/s in the first two
  runs of a session and at 47-49 tok/s in later ones, against 59-63 for the next chat. The file does not
  fit in the page cache whole, so what it holds varies.
- **No thinking off:** thinking off renders effort `low`, which still thinks for 100-300 tokens. The thinking is
  mostly in English, also for Japanese prompts (the model, not the engine).
- **HIP only on the GPU.** Vulkan refuses the model. The CUDA kernels compile but were never run. Speculative decoding
  (MTP, DFlash, n-gram drafts) is refused, and `STRATA_ROWS_BATCH=0` with `--parallel` above 1 too.
- The indexer's key cache is f32 (512 MB at 4 slots x 32K), which takes room from the experts.

## What changed

Per the license, these are the significant modifications to RustingStrata 1.8.6:

- **Batched decode step on PLE models.** `step_rows` (one decode step for several chats) runs the DeltaNet and
  attention kernels of all rows in one launch per layer, reading each row's state through a pointer table, instead of
  one launch per row (new backend calls `conv_silu_rows_nn`, `deltanet_rows_gated`, `qsa_pool_rows`,
  `rope_neox_rows`, `qsa_select_rows`, `attn_rows_qsa`, with new HIP kernels where the old ones could not take a
  table). The path now also runs on models with
  per-layer embeddings (Qwen4): there the step's graph is keyed by the slots in row order, since each row's PLE ring
  is an address in the graph. A 4-chat step of Qwen4 goes from 1389 launches to 1009. `STRATA_ROWS_BATCH=0` turns it
  off.
- **Split-column Q8_0 GEMV for 2-4 tokens** (`gemvn_sk_q8_0`). A Q8_0 matrix with too few rows to fill the card (the
  hyper-connection read, 256 + 4 rows x 8192) ran one row a warp, 32 blocks, at 52 us a launch for 4 tokens. Its
  columns are now split over the warps of a block and summed in a fixed order: 14.6 us. A float x is quantized in
  the block as gemvn does, so `gemvq` and `gemvn` still give the same bits. `STRATA_GEMVN_SK=0` turns it
  off.
- **Memory.** A small-buffer suballocator under `alloc`, the saved state of each `--parallel` slot in pinned host
  memory, and `STRATA_KV_HOST=all` working under WSL (pinned host memory through `hipHostMalloc`, as upstream does
  since 1.8.5).
- **RDNA:** a DPP reduction in `quant8`; the attention split count follows `gq_min` on HIP.
- **Thinking budget:** `--thinking-close close|wrap-up` and `--thinking-answer-room` (also per request as
  `thinking_close` and `thinking_answer_room`). `wrap-up` closes the thinking with
  `I have thought about this long enough; time to give my answer.` instead of a bare `</think>`. The close follows
  the template: a bare `</think>` for Qwen4 (as its template renders it), `</think>` and two newlines elsewhere,
  `[/THINK]` for NemoChonk. See [USAGE.md](docs/USAGE.md).
- **NemoChonk** (Mistral 5 NemoChonk Nano): the model on the CPU and on HIP, its chat template, and its own expert
  cache and prefill paths. See [NemoChonk](#nemochonk).
- **Diagnostics:** `STRATA_STEP_PROF=1` prints where each batched decode step's time goes (prep, forward, routing
  bookkeeping, CPU expert time); `STRATA_KBENCH=1` with `STRATA_NO_GRAPH=1` times every GEMV shape the model runs and
  prints its read rate at exit.
- **Opt-in only, measured slower here:** one weight read of `hc_up_mix_q8_0` for all rows (`STRATA_HC_SHARED=1`) and a
  grouped MoE GEMV for rows that share an expert (`STRATA_MOE_GRP=1`).

### Tried and left out

Measured the same way and not kept: `--short 16` (no-thinking 9% slower), `--threads 8` (slower), the dense prefetch
off (6% slower), more experts in VRAM through host KV or a smaller prefill chunk (no gain: the decode step is GPU-bound,
the CPU expert work overlaps it), fewer expert-cache swaps (hit rate down, no gain), and a 4-rows-a-warp float GEMV
(slower than the existing one).

## Correctness

- **Qwen4:** `tools/parity.py` against llama.cpp, 6 prompts x 32 tokens teacher-forced, `--fixed-experts`, margin 2048:
  Strata-Red 1.8.6 190/192 and 191/192 in two runs, Strata-Red 1.8.4 190/192, RustingStrata 1.8.6 189/192.
- **Qwen4 replies:** with and without thinking, 4 chats at once, read on topic. A thinking budget of 160 with
  `--thinking-close wrap-up` ends the reasoning on the wrap-up sentence and a bare `</think>`, and the answer follows.
- **NemoChonk, synthetic models:** `parity_gpu.py` runs 41 cases on small NemoChonk models (decode, prompt forwards,
  chunked prefill, staged experts, the indexer's sparse and dense paths) on HIP against the CPU reference. All 29 strict
  cases agree (top-1 on every row, max |diff| at most 5e-3); the 12 others (quantized weights, f16 paths) differ as
  expected.
- **NemoChonk, real model:** the logits of 600 prompt tokens and 64 decode steps (`score --fixed-experts`, 3220
  experts on the GPU) are byte-identical to the NemoChonk branch before the merge.
- **NemoChonk replies:** Japanese and English, thinking on and off, a thinking budget of 48 tokens (closed with
  `[/THINK]`), a tool call, and four chats at once, read correct.
- `cargo test --release` passes on this machine except four tests that fail on RustingStrata 1.8.6 the same way:
  `drm_free_finds_the_device_by_its_pci_address` (WSL has no `/sys/class/drm` entry for the card) and three Vulkan
  TurboQuant tests in `tests/vulkan_split_kv.rs` (`--kv turbo* is not ready on Vulkan yet`).
- Greedy replies are not compared bit for bit: RustingStrata itself does not repeat its own greedy text from one run
  to the next on this machine (the CPU experts' sums vary), so the check is parity plus reading.

## Running under WSL

Start the server with `--vram-margin 2048`. With less, the engine's VRAM plus the Windows desktop's can go past the
card, and the first expert upload then never returns under WSL (RustingStrata too). 1024 was enough for Qwen4 most of
the time, but stalled the first upload often enough that every number here is at 2048.

```bash
cargo build --release
M=path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
HSA_ENABLE_DXG_DETECTION=1 target/release/rustingstrata calibrate --model $M --backend hip
HSA_ENABLE_DXG_DETECTION=1 target/release/rustingstrata serve --model $M --gpu --backend hip \
  --parallel 4 --ctx 32768 --kv q8 --vram-margin 2048
```

## Binaries

Each release has two binaries, built by GitHub Actions from the release tag the same way as upstream's:
`strata-red-linux-x86_64` (Ubuntu 22.04 glibc) and `strata-red-windows-x86_64.exe`, both for x86-64-v3 (AVX2 and
FMA). They hold every backend RustingStrata has: CPU, CUDA (NVRTC), Vulkan and HIP. Nothing is linked at build time;
the GPU libraries are loaded at run time, so HIP needs a ROCm runtime with hiprtc (`libamdhip64.so` and
`libhiprtc.so`; the HIP SDK on Windows), as in [HIP.md](docs/HIP.md). The HIP speed-ups above were measured only on
an RX 9070 XT under WSL2 with ROCm 7.2.4; the Windows binary's HIP path is untested here.

The install scripts in the upstream README install RustingStrata, not this fork. Strata-Red is not on crates.io.

## License and credit

Strata-Red is a modified version of RustingStrata and is distributed under the same
[RustingStrata License 1.0](LICENSE.md). RustingStrata was created by **Vasyl Trefilov**; the changes listed above are
this fork's. The Strata-Red name and logo are this fork's and do not imply endorsement by the RustingStrata project.

Uses RustingStrata by Vasyl Trefilov.
