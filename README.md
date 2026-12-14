<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/strata-red-logo-dark.svg">
    <img alt="Strata-Red" src="docs/brand/strata-red-logo-light.svg" width="560">
  </picture>
</p>

<p align="center">
  <b>An unofficial fork of <a href="https://github.com/RustingStudio/RustingStrata">RustingStrata</a> by Vasyl Trefilov,
  tuned for the AMD Radeon RX 9070 XT (RDNA4, gfx1201) on ROCm.</b><br>
  Based on RustingStrata 1.8.5 · RustingStrata License 1.0 · not affiliated with or endorsed by the RustingStrata project
</p>

<p align="center"><b>1.49× Strata without thinking and 1.39× with it, 4 chats at once on one RX 9070 XT.</b></p>

---

Strata-Red keeps RustingStrata as it is (a pure-Rust GGUF engine for MoE models that do not fit in VRAM, with the
experts that do not fit running on the CPU beside the GPU) and changes the HIP backend's decode of several chats at
once (`serve --parallel N`). Everything else, and the upstream documentation, is RustingStrata's:
[the upstream README](docs/RUSTINGSTRATA_README.md), [USAGE.md](docs/USAGE.md), [HIP.md](docs/HIP.md).

## Numbers

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/throughput-dark.svg">
    <img alt="4 chats at once, total tok/s. No thinking: Strata 97.0, RustingStrata 1.8.4 130.6, Strata-Red 144.5. Thinking: 120.3, 149.0, 167.6" src="docs/brand/throughput-light.svg" width="680">
  </picture>
</p>

Three engines on the same machine, the same model file and the same load:

- **Strata**: the Qwen4 port of the [Strata](https://github.com/Niko1221/Strata) MoE engine for RDNA4
  ([markldn/Strata](https://github.com/markldn/Strata), branch `qwen4-35b-a3b-port`). It was built from source for
  gfx1201, with local patches to load the same Q4_K_M file through its own layout and expert pack.
- **RustingStrata 1.8.4**, calibrated (`rustingstrata calibrate`).
- **Strata-Red**, calibrated.

The machine: an RX 9070 XT 16 GB, a Ryzen 7 5700X and 48 GB RAM, under WSL2 (Ubuntu, ROCm 7.2.4). The model:
Qwen4-35B-A3B Q4_K_M (21 GB, so part of the experts run on the CPU). Each engine served 4 slots with 32K context;
RustingStrata and Strata-Red ran `--kv q8 --vram-margin 1024`.

Each round restarts the server and sends one warm-up request. Then it sends 16 chats without thinking (up to 512
tokens each) and 8 with thinking (up to 2048), 4 at a time, greedy. Total tok/s is completion tokens over wall time.
Every round:

| total tok/s, 4 chats at once | No thinking | Thinking | Peak decode |
|---|---|---|---|
| Strata | 96 / 98 | 120 / 121 / 120 | - |
| RustingStrata 1.8.4 | 130.0 / 131.1 | 152.3 / 145.7 | 189.8 / 191.8 |
| **Strata-Red** | **142.0 / 147.0** | **164.5 / 170.6** | **213.9 / 229.8** |
| Strata-Red against Strata | **1.49×** | **1.39×** | |
| Strata-Red against RustingStrata 1.8.4 | 1.11× | 1.12× | 1.16× |

- Peak decode is the server's highest decode reading. Strata does not print one.
- Strata was measured earlier the same day, with the same script and prompts. Its rounds did not alternate with
  Strata-Red's.
- Strata closes a long thought with its thinking budget. The two RustingStrata builds have no budget by default, so
  a thought can run to the token limit.
- Runs move by up to about 6% between rounds on this machine.
- One chat at a time is unchanged against RustingStrata 1.8.4 (and was 61 tok/s against Strata's 53): the work is
  in the batched decode step.

## What changed

Per the license, these are the significant modifications to RustingStrata 1.8.4:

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
  memory, and `STRATA_KV_HOST=all` working under WSL (pinned host memory through `hipHostMalloc`).
- **RDNA:** a DPP reduction in `quant8`; the attention split count follows `gq_min` on HIP.
- **Thinking budget:** `--thinking-close close|wrap-up` and `--thinking-answer-room` (also per request as
  `thinking_close` and `thinking_answer_room`). `wrap-up` closes the thinking with
  `I have thought about this long enough; time to give my answer.` instead of a bare `</think>`. See
  [USAGE.md](docs/USAGE.md).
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

- `tools/parity.py` against llama.cpp, 6 prompts x 32 tokens teacher-forced: 189/192 top-1 agreement
  (RustingStrata 1.8.4: 188/192).
- New GPU tests in `src/hip/mod.rs`: `gemvn_sk_matches_one_token_kernels` (2-4 tokens against each token alone
  through the one-token kernels, at Qwen4's shapes), `phase2a_batched_rows_match_loop` (the batched step against the
  per-row loop), and the suballocator and pinned-buffer tests.
- `cargo test --release` passes on this machine except `drm_free_finds_the_device_by_its_pci_address`, which looks for
  the card in `/sys/class/drm`; WSL has none there (the same on RustingStrata 1.8.4).
- Replies with and without thinking read on topic at 4 chats at once.
- Greedy replies are not compared bit for bit: RustingStrata 1.8.4 itself does not repeat its own greedy text from one
  run to the next on this machine (the CPU experts' sums vary), so the check is parity plus reading.

## Running under WSL

Start the server with `--vram-margin 1024` (or more). At the default 512 MB the engine's VRAM plus the Windows
desktop's can go past the card, and the first expert upload then never returns under WSL (RustingStrata 1.8.4 too).

```bash
cargo build --release
M=path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
HSA_ENABLE_DXG_DETECTION=1 target/release/rustingstrata calibrate --model $M --backend hip
HSA_ENABLE_DXG_DETECTION=1 target/release/rustingstrata serve --model $M --gpu --backend hip \
  --parallel 4 --ctx 32768 --kv q8 --vram-margin 1024
```

Strata-Red is source only: there are no release binaries, and the install scripts in the upstream README install
RustingStrata, not this fork.

## License and credit

Strata-Red is a modified version of RustingStrata and is distributed under the same
[RustingStrata License 1.0](LICENSE.md). RustingStrata was created by **Vasyl Trefilov**; the changes listed above are
this fork's. The Strata-Red name and logo are this fork's and do not imply endorsement by the RustingStrata project.

Uses RustingStrata by Vasyl Trefilov.
