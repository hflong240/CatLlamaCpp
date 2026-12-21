# llama.cpp

![llama](https://user-images.githubusercontent.com/1991296/230134379-7181e485-c521-4d23-a0d6-f7b3b61ba524.png)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp)](https://github.com/ggml-org/llama.cpp/releases)
[![Server](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[Manifesto](https://github.com/ggml-org/llama.cpp/discussions/205) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md)

LLM inference in C/C++

> [!NOTE]
> This is the **CatEngine** fork of `llama.cpp`. In addition to everything upstream provides, it adds
> **on-demand MoE expert streaming from disk** (run Mixture-of-Experts models whose expert weights are
> far larger than your VRAM/RAM), support for the **DeepSeek-V4-Flash (`deepseek4`)**, **DeepSeek-V4.1-Flash
> (`deepseek41`)**, and **Hunyuan-v3 (`hy_v3`)** architectures, and **remote speculative drafting**
> (`draft-remote`, run the draft model on a second machine over the network). See
> [CatEngine fork additions](#catengine-fork-additions) and
> [Remote speculative draft model](#remote-speculative-draft-model-draft-remote) below. All upstream
> functionality is unchanged.

## CatEngine fork additions

This fork runs very large Mixture-of-Experts (MoE) models on modest hardware by keeping the routed expert
weights **out of VRAM** and pulling only the experts each token actually needs, on the fly. It runs models
whose routed experts are several times the size of VRAM *and* system RAM combined - the primary targets are
**DeepSeek-V4-Flash** (78 GiB of routed experts, on a 24 GB GPU + 64 GB RAM) and a
**170 GB / 299B-parameter Hunyuan-v3 MoE on a single 32 GB GPU**.

Architectures added on top of upstream include **DeepSeek-V4-Flash** (`deepseek4`), **DeepSeek-V4.1-Flash**
(`deepseek41`), and **Hunyuan-v3** (`hy_v3`); everything else upstream is unchanged.

DeepSeek-V4.1 keeps its Engram lookup tables in a separate GGUF shard. The loader expects that shard under the
split name, so link `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` as
`...-IQ2_XXS-00006-of-00006.gguf` next to the other shards (a hardlink works on NTFS and avoids copying
110 GB). The tables are mmap'd and read lazily, one block of rows per token; do not use `--no-mmap`, which
would force the whole table into RAM. DeepSeek-V4.1 checkpoints now include the preceding token IDs for
Engram. Rebuild saved V4.1 prompt caches from the original tokens if they predate this change.

On top of upstream speculative decoding, the fork can also run the draft model on a second machine over the
network (`draft-remote`), keeping the target model and verification local. See
[Remote speculative draft model](#remote-speculative-draft-model-draft-remote).

### Technical background

In a MoE layer only a handful of experts (6 of 256 for DeepSeek-V4-Flash, 8 of 192 for Hunyuan-v3) are
active per token, yet upstream keeps the entire `[n_embd, n_ff, n_expert]` expert tensor resident. For large
models that tensor dwarfs the rest of the weights, which is what forces the huge VRAM/RAM requirement. This
fork treats the experts as a three-tier cache instead:

```
SSD (mmap, full weights)  ->  RAM (host pool)  ->  VRAM (routing-driven expert cache)
```

Each MoE step the router's selection drives which experts are materialized on the GPU. Hot experts stay
resident and are reused across tokens; a miss is served from the RAM pool (~25 GB/s) or faulted from disk.
The code reuses the stock `ggml_mul_mat_id` / `get_rows` kernels (no custom CUDA kernels): experts are
either **compacted** into a small tensor of just the selected experts, or served from a **persistent VRAM
cache** whose slot table is remapped on the GPU. Implementation:
[src/llama-moe-stream.cpp](src/llama-moe-stream.cpp), hooking into `build_moe_ffn` in
[src/llama-graph.cpp](src/llama-graph.cpp).

Prompt processing is **lossless**: the prefill expert-group sweep (on by default) evaluates every routed
expert a batch selects, so nothing is dropped or substituted. Decode trades a little quality for speed on a
model that overflows the caches - see `LLAMA_MOE_SYNC_BUDGET` and `LLAMA_MOE_STALE_VALUE_ZERO` below.

Streaming is separate from the fork's `-fit` device-memory fitting, and the two conflict (both decide where
the expert weights live). **Always pass `-fit off` when streaming.**

### Usage

Streaming is opt-in and off by default. Enabling it forces the routed-expert tensors to mmap-backed CPU
memory, so only the experts selected or cached each step occupy VRAM. Two flags:

| Flag | What it does | Correctness |
|------|--------------|-------------|
| `--moe-stream` | **Compaction.** Each step copies only the experts selected that step to VRAM and runs the stock kernels over that small tensor. | Byte-identical to a non-streamed run. Smallest VRAM, lowest throughput (experts cross PCIe every token). |
| `--moe-stream-async` | **Persistent VRAM cache** (recommended). Hot experts stay resident and are reused across tokens; a background loader fills VRAM and a host-RAM pool. | Diverges from a non-streamed run (opt-in via this flag). Best balance of VRAM vs speed. |

For the headline case - a MoE whose experts dwarf both VRAM and system RAM:

```bat
llama-completion -m model-q4.gguf -ngl 99 --moe-stream-async -fit off -no-cnv -p "..."
```

`--moe-stream-async` turns on the whole recommended configuration by default and auto-sizes both cache tiers
(printed at startup as `auto CACHE_CAP=N` / `auto RAM_CAP=N`) - you normally set nothing else. What it
enables:

- **VRAM expert cache + host-RAM pool + background loader**, both tiers auto-sized to fill the device and
  host uniformly across all MoE layers.
- **A top-2 synchronous budget** (`SYNC_BUDGET=2`): each layer's two highest-weight experts are loaded before
  its matmul, which is what keeps decode coherent on hard prompts.
- **A coverage early-stop** (`SYNC_COVER=0.2`): skip the second sync load when the resident experts already
  cover most of the routed gate weight - roughly +30% decode at coherent quality.
- **Lossless prefill** via the expert-group sweep, plus a one-shot startup RAM-pool prefill so decode runs at
  its warm steady state from the first token.

To opt out of any single piece, set its switch to `0` (e.g. `LLAMA_MOE_SYNC_COVER=0`). An explicit value
always wins over the default. For a model that fits in VRAM, or one only modestly larger, plain
`--moe-stream-async` is all you need.

#### Mixed-precision expert tiers (optional)

Register a low-quantization twin of every routed expert from a second GGUF of the same model. A routed
position the VRAM budget cannot hold is then served by the **correct** expert at lower precision instead of a
**wrong** (stale) one - identity is preserved everywhere, only precision degrades, and only where the budget
ran out.

```bat
llama-completion -m model-Q4.gguf --moe-expert-gguf-low model-IQ1_S.gguf ^
  -ngl 99 --moe-stream-async -fit off -no-cnv -p "..."
```

Both files are the same model at different quantizations; only their `ffn_*_exps` tensors need matching
shapes. The resident cap for each tier is auto-sized and printed at startup; `--moe-expert-cap` /
`--moe-expert-cap-low` override them but are normally unnecessary. Measured against lossless streaming of the
same model, a two-tier run cuts the mean KL divergence of the fast stale path by ~1.4x (99th percentile
~1.3x) at about half the decode rate - a middle rung between the fast path and full experts, and the gain is
largest in the tail (a single wrong token is what breaks an identifier). `--moe-expert-gguf FNAME` (without
`-low`) instead *replaces* the experts with a single different-quant tier. Add `LLAMA_MOE_TIERDBG=1` to see
the per-tier serve split.

### Switches

Environment variables tune the async path further; all have working defaults. These are the ones you
actually reach for:

| Variable | Default | Effect |
|----------|---------|--------|
| `LLAMA_MOE_CACHE_CAP=N` | auto | Experts/layer resident in the VRAM cache. **Auto by default** (sized from free VRAM). The main VRAM/quality knob. Sweep it against measured tok/s if you want to hand-tune; bigger is not always faster (past a threshold the driver silently pages the working set over PCIe, ~1.5x slower on both prefill and decode, invisible in any VRAM counter). |
| `LLAMA_MOE_RAM_CAP=N` | auto | Experts/layer held in the host-RAM pool (the middle tier). **Auto by default** (sized from free system RAM). Set `0` to disable the tier, or `N` to override. |
| `LLAMA_MOE_SYNC_BUDGET=N` | `2` | On decode, synchronously load each layer's `N` highest-weight missing experts before its matmul. This is what makes decode **correct on hard prompts**. Set `0` to run decode pure-GPU (much faster, but quality degrades on hard prompts). Decode only. |
| `LLAMA_MOE_SYNC_COVER=F` | `0.2` | Coverage early-stop on top of `SYNC_BUDGET`: skip a sync load once the resident experts already cover fraction `F` of the routed gate weight. ~+30% decode on IQ2 / ~+45% on Q4 at coherent quality. Set `0` for the fixed budget. Tuned on Hunyuan-v3; other MoEs may want a different `F`. Decode only. |
| `LLAMA_MOE_STALE_VALUE_ZERO` | **on** | On an uncovered decode miss (a routed position the budget could not load), contribute **zero** (omit that one expert) instead of reusing a stale donor expert. The stale donor is near-orthogonal to the correct expert, so omitting it stays closer to the full-expert output: measured mean KLD 0.40 -> 0.35 and Same-top-token +2.2 points, at zero cost. Set `LLAMA_MOE_STALE_VALUE_ZERO=0` to restore stale-donor reuse. Async decode only; no effect on lossless / compaction / prefill paths. |
| `LLAMA_MOE_PREFILL_SWEEP` | on | **Lossless prefill.** Evaluate the MoE FFN once per expert group so a prompt batch never drops experts it selected (~5.7x faster *and* more correct than the old `-ub 1` workaround on DeepSeek-V4-Flash). Set `0` to restore capacity-rationed, lossy prefill. |
| `LLAMA_MOE_PREFILL_STAGE=1` | off | **Layer-ahead prefill staging (experimental).** Stage a layer's experts into a shared VRAM buffer and run one `mul_mat_id` over the real ids instead of the group sweep. On dsv4.1 UD-Q2_K_XL / 4090D: 1.63x at 1.17k prompt, 1.77x at 4.7k, output byte-identical to the sweep. Reserves VRAM, so `CACHE_CAP` drops. |
| `LLAMA_MOE_STAGE_SINGLE=1` | off | One full-layer buffer instead of two. Halves the VRAM reserve (5 GiB vs 10 GiB on the 384-expert model); no layer-ahead overlap. The two-buffer default is slower on 24 GiB cards with 384 experts. |
| `LLAMA_MOE_STAGE_ALL=0` | auto | Stage only the routed experts (union mode). Whole-layer mode is chosen from `LLAMA_MOE_STAGE_ALL_MIN_TOKENS` (default 1024) and is slower here because it reads unused experts. |
| `LLAMA_MOE_STAGE_MIN_PICKS=N` | `1024` | Minimum `n_tokens * n_expert_used` before staging. Keep at 1024 for prefill-only; lowering it to 1 makes draft verify use staging too, which measured slower because the buffer shrinks the decode cache. |
| `LLAMA_MOE_STAGE_KEEP=1` | off | Keep the staging buffers at the first decode token (for verify/decode use). Default releases them, matching prefill-only use. |
| `LLAMA_MOE_STAGE_DECODE_CAP=N` | auto | Cap to rebuild after a one-shot staged prefill. Set 18 on the 384-expert dsv4.1 model so a 3-token draft verify (3 x 6 = 18) still fits the rebuilt cache. The buffers are released and the next graph rebuilds at this cap; with no value the auto sizer decides. |
| `--no-warmup` | - | On `llama-server`, the startup warmup consumes the one-shot staged prefill; pass this flag if you want the first real prompt to use staging. |
| `LLAMA_MOE_IO_THREADS=N` | `16` | Maximum parallel readers per expert loading pool. Workers are reused across layers and tokens. |
| `LLAMA_MOE_FILE_CACHE=0` | on | By default each reader keeps a private file stream per shard until pool shutdown. Set to 0 to close the streams after each job. A failed private open falls back to a shared stream with the seek and read locked together. |
| `LLAMA_MOE_H2D_RING=N` | `2` | Overlaps expert H2D with expert reads. A read submits its copy (disk staging or a RAM/mmap source) as soon as its bytes are available, instead of waiting for the whole read phase; staged slots are ringed so a slot is reused only after the device drains. `0` restores the old shape. Decode loads one unit per thread and never wraps, so `1` and `2` are identical there - use `1` to halve the pinned memory; raise to 3-4 only if a staged prefill still spends time in the drain. Costs `N x io_threads x projections x expert_slab` of pinned host memory. Measured on dsv4.1 Q2 / 4090D decode: +11% at normal system pressure, +19-27% under memory pressure, output md5 unchanged. |
| `LLAMA_MOE_FUSED=1` | off | Fused CUDA MoE-FFN op (eliminates the per-layer scheduler split). Quality-identical. Measured -2 to -3% on the current H2D-overlap decode path (it was ~20% slower before that overlap), so it is off by default. Enable only where the split, not the load, dominates. |
| `LLAMA_MOE_CPU_LANE_H2D_ONLY=1` | off | Decode-only CPU expert lane: compute sync-load misses on the CPU instead of H2D. Requires `LLAMA_MOE_FUSED=1`. |
| `LLAMA_MOE_CPU_LANE_MAX_PER_LAYER=N` | all eligible | Max experts per layer handed to the CPU lane. On dsv4.1 UD-Q2_K_XL / 4090D the lane measured negative in every shape tested (0.76-1.09x), so no value is recommended there. |
| `LLAMA_MOE_CPU_LANE_THREADS=N` | `LLAMA_MOE_IO_THREADS` | CPU-lane worker threads. `12` with the background loader active. |
| `LLAMA_MOE_DIAG=1` | off | Print decode miss-rate, per-token timing, top-2 residency, and the per-step prefill breakdown (loader time, disk vs H2D, RAM-pool hit rate). |

### Recommended profiles

Measured on DeepSeek-V4.1-Flash UD-Q2_K_XL (40 layers, 384 experts, 6 used) / RTX 4090D 24 GB / 64 GB RAM,
`llama-server -c 8192 -np 1 -ub 2048 -fa on -ngl 99 -fit off --moe-stream-async`. Decode quality is the
full-expert setting (`SYNC_BUDGET=6 SYNC_COVER=0`); other MoEs and other VRAM/RAM sizes need their own sweep.

**Decode (production, full experts).**

```sh
LLAMA_MOE_SYNC_BUDGET=6 LLAMA_MOE_SYNC_COVER=0 \
LLAMA_MOE_H2D_RING=2 \
llama-server -m <shard-1-of-N> --moe-stream-async -fit off -c 8192 -np 1 -ub 2048 -fa on -ngl 99
```

Warm decode 3.4-3.9 tok/s on the reference machine. `H2D_RING=2` overlaps expert copies with the reads
(+11% warm, +19-27% when the machine is under memory pressure; output md5 unchanged). `CACHE_CAP` and
`RAM_CAP` are left to the auto sizer - sweep them on the target device, because a cap past the real
headroom makes the driver page the working set and run slower.

**Long prompts (agentic prefill).** Layer-ahead staging, one shot per process:

```sh
LLAMA_MOE_PREFILL_STAGE=1 LLAMA_MOE_STAGE_SINGLE=1 LLAMA_MOE_STAGE_ALL=0 \
llama-server -m <shard-1-of-N> --moe-stream-async -fit off -c 8192 -np 1 -ub 2048 -fa on -ngl 99 --no-warmup
```

1.63x prefill at 1.17k tokens, 1.77x at 4.7k, byte-identical to the sweep. The startup warmup consumes
the one-shot staging, hence `--no-warmup`. If the first prompt is followed by drafting, set
`LLAMA_MOE_STAGE_DECODE_CAP` to `(n_max + 1) * n_expert_used` so the rebuilt decode cache still fits the
verify batch; otherwise the auto sizer decides.

**Remote draft.** Sequential verification is the only mode that does not lose to no-draft:

```sh
LLAMA_SPEC_SEQUENTIAL=1 LLAMA_MOE_H2D_RING=2 \
  --spec-draft-remote HOST:PORT --spec-draft-n-max 2 --spec-draft-p-min 0
```

3.75-3.79 tok/s with output md5 identical to a no-draft run; the remote request is hidden behind the
anchor decode. Batch verification (the default when `LLAMA_SPEC_SEQUENTIAL` is unset) measures 2.3-2.5
tok/s here: every draft column loads its own expert union and the remote round trip is on the critical
path.

**Measured negative - leave these off on this class of hardware.** Batch verify (2.3-2.5 vs 3.75
sequential); `LLAMA_MOE_VERIFY_GATE` / `LLAMA_MOE_VERIFY_DISK_MAX` (96-97% of drafts rejected, 0.92
tok/s); `LLAMA_MOE_FUSED=1` (-2 to -3%); the CPU expert lane in every tested shape (0.76-1.09x: the
per-layer join serializes once the CPU GEMV outlasts the GPU matmul); `--spec-draft-n-max 1` (0.98-1.00x);
`--no-mmap` (needs a 191 GB host buffer and fails to load); `LLAMA_DSV41_SPARSE=0` (neutral).

The staging path is one-shot per process: the first staged prefill uses it, then the buffers are released and the decode caches are rebuilt at `LLAMA_MOE_STAGE_DECODE_CAP` (or auto). On `llama-server`, the startup warmup consumes that one shot unless `--no-warmup` is passed; later prefills fall back to the sweep. Measured on dsv4.1 UD-Q2_K_XL / 4090D with `STAGE_SINGLE=1`, `STAGE_ALL=0`: 1.63x at a 1.17k prompt and 1.77x at 4.7k versus the sweep, with byte-identical output.

The CPU lane is not byte-identical to the GPU path: measured Mean KLD 0.0134 / Same-top 96.2% on
DeepSeek-V4.1 with `MAX_PER_LAYER=1`. The earlier ~1.3-1.4x decode figure came from a different
model/engine; on dsv4.1 UD-Q2_K_XL / 4090D it measured 0.76-1.09x across MAX_PER_LAYER, lane-thread and
IO-thread combinations, because the per-layer join serializes whenever the CPU GEMV outlasts the GPU
matmul. Leave it off when full-expert parity matters.

If the auto sizer overcommits (OOM) or leaves too little headroom (paging), nudge `LLAMA_MOE_VRAM_RESERVE_MB`
(VRAM held free, default 3072) or `LLAMA_MOE_RAM_RESERVE_MB` (system RAM held free, default 5120). Further
internal and experimental knobs exist (loader tuning, per-token freshness stride, two-tier sizing,
measurement probes); they have sensible defaults and are documented in the code comments in
[src/llama-moe-stream.cpp](src/llama-moe-stream.cpp).

> [!IMPORTANT]
> **Use `-fit off` with streaming.** `-fit` and expert streaming both manage where the weights live and work
> against each other: `-fit`'s measurement passes can make the VRAM auto-sizer freeze an oversized cap that
> later spills to system memory (a large decode slowdown). Streaming's own auto sizing already fills the
> device and host, so `-fit` is redundant here.

> [!IMPORTANT]
> **`llama-server`: run with `-np 1`.** The persistent-cache fast path only engages on single-token decode
> (`n_tokens <= 1`). Continuous batching (`-np N`, N > 1, or any batched requests) makes each step
> `n_tokens > 1` and falls back to slow per-step compaction. Server use of these features is validated only
> for single-stream decode (`llama-cli` / `llama-completion`) - treat it as experimental.

### Reusing the KV cache (skip cold-start prefill)

Under streaming the correct-quality decode path is slow to warm, so a long fixed prefix (an agentic system
prompt) is expensive to prefill the first time. Two fork-friendly ways to avoid re-paying it.

**Bake a fixed prefix once, restore it for ~0 ms.** This uses the stock session/prompt-cache mechanism - the
saved file holds only tokens and raw K/V bytes (no expert weights), so it is independent of where experts
live. Bake at `-ub 1` (a larger ubatch would persist a lower-quality KV):

```sh
# Bake: prefill the fixed prefix and write the KV to disk (one-time, slow).
llama-completion -m model.gguf --moe-stream-async -fit off -c 4096 -ub 1 -no-cnv \
  -p "$FULL_PREFIX" -n 1 --prompt-cache sys.kv --prompt-cache-all

# Reuse: load the baked KV; the shared prefix is skipped (prompt eval ~0 ms).
llama-completion -m model.gguf --moe-stream-async -fit off -c 4096 -ub 1 -no-cnv \
  -p "${FULL_PREFIX}your question here" --prompt-cache sys.kv --prompt-cache-ro
```

The saved file is rejected on a mismatch of session version, architecture, KV cache type, or context
geometry, so re-bake after rebuilding or changing those. A different *expert* quantization is fine (the KV is
independent of it).

**Evict token ranges from a live slot (server), with zero re-prefill.** Instead of summarizing history and
re-prefilling the summary, this deletes chosen token-position ranges directly from a slot's KV cache; the
surviving tokens keep their computed K/V (RoPE is re-applied to the shifted keys automatically). Deciding
*which* ranges to drop is the caller's job; the server only executes the deletion.

```sh
# Half-open [p0,p1) KV token-position ranges to delete (non-overlapping, within [0, n_tokens]).
curl -X POST 'localhost:8080/slots/0?action=evict' -d '{"ranges":[[50,1900]]}'
#   -> {"id_slot":0,"n_evicted":1850}
```

The next request must lead with the **surviving** token sequence (the kept ranges concatenated in order)
followed by the new turn - the server reuses the longest common prefix, so only the appended turn is
prefilled. Needs `-np 1`. Text-only slots (a multimodal slot is rejected). The slot's KV checkpoints are
dropped by an evict.

### Performance

Measured on an RTX 4090D (24 GB) + 64 GB RAM, coherent and non-degenerate through long generations:

| Model | Fits in | Decode | Prefill |
|-------|---------|--------|---------|
| DeepSeek-V4-Flash **IQ2** (78 GiB routed experts) | neither VRAM nor RAM | **~14.5 tok/s** | **~76 tok/s (lossless)** |
| Hunyuan-v3 **IQ2** (~92 GB) | neither VRAM nor RAM | **~13 tok/s** | ~20-40 tok/s |
| Hunyuan-v3 **Q4** (~170 GB) | neither VRAM nor RAM | **~3.8 tok/s** | ~10-15 tok/s |
| Qwen3.8-Flash-Next **two-tier** (Q4 + IQ1_S, ~109 GiB routed experts) | neither VRAM nor RAM | **~8 tok/s** | **~57 tok/s** |

The DeepSeek-V4-Flash row is the shipped default (`--moe-stream-async -fit off -ub 2048`), N=3 medians on a
1195-token prompt. Decode is bounded by NVMe read bandwidth once the per-token working set overflows VRAM+RAM,
so a smaller quantization (more experts fit resident) or more VRAM/RAM is the lever, not the execution model.
Long prompts are expert-byte-bound (each step must bring every expert it selects into VRAM once), so a larger
`-ub` is the main lever on long-prompt latency.

Caveats:

- **A MoE that fits in VRAM** is byte-identical under both `--moe-stream` and `--moe-stream-async` (used to
  validate correctness). `--moe-stream-async` on a model that overflows the caches diverges by design.
- On an uncovered decode miss the default omits that expert (contributes zero), which measures closer to full
  experts than reusing a stale one. With `LLAMA_MOE_SYNC_BUDGET=0`, or on a **fragile** merged model that
  cannot tolerate any approximation, output can still degrade - verify quality on your model before relying
  on it.
- Reproducing the tok/s figures requires pinning the auto-sized knobs (`LLAMA_MOE_CACHE_CAP`,
  `LLAMA_MOE_RAM_CAP`, `LLAMA_MOE_AUTOCAP_RECAP=0`) and purging the standby cache, or run-to-run spread
  (~1.7x) swamps the effect. Prefer counters (node counts, device syncs, bytes moved) over tok/s below ~1.1x.
- Expert LoRA is not applied on the streamed path.
- These features are a fork-local addition and are **not** proposed upstream.

## Remote speculative draft model (`draft-remote`)

The fork can run the speculative-decoding **draft model on a different machine** while the target model and the
verification stay local. The draft model's weights, KV cache and compute live on the second machine, so the
target machine reserves no VRAM for it. They do not need the same OS or GPU vendor - for example a macOS/Metal
draft server with a Windows/CUDA target works.

A regular draft model exchanges only token ids over HTTP: no weights and no logits cross the network. This is
useful when a separate draft model with the target's vocab exists (for example a small Qwen variant drafting a
larger Qwen MoE). MTP heads are not supported here: they consume the target model's hidden states and must stay
next to the target model.

A **DFlash/DSpark sidecar** is also supported. It has no token embeddings or output head of its own, so the
target uploads its `tok_embd` and `output` tensors once at startup and streams the hidden states of the
draft's `dflash.target_layers` with each draft request. The target must be a `deepseek41` model
(for example DeepSeek-V4.1-Flash). See the notes below.

### Build

Both machines build the same fork. The draft machine only needs the `llama-draft-server` target:

```sh
# draft machine (macOS + Metal shown; Linux/Windows work the same way)
cmake -B build -DGGML_METAL=ON
cmake --build build --target llama-draft-server -j

# target machine
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-server -j
```

The draft server does not require `LLAMA_BUILD_SERVER`, its HTTP server, or the UI.

### Run

Draft machine (for example a Mac mini on the LAN):

```sh
./build/bin/llama-draft-server -m draft.gguf -c 65536 -np 1 -ngl 99 --host 0.0.0.0 --port 8081
```

Target machine:

```sh
llama-server -m target.gguf -c 65536 -np 1 --spec-draft-remote 192.168.1.20:8081 -fit off
```

`--spec-draft-remote` implies `--spec-type draft-remote`. `--spec-draft-n-max`, `--spec-draft-n-min` and
`--spec-draft-p-min` work as usual; the draft server applies the same top-k/p-min early-stop rule as a local
draft model.

For a DFlash/DSpark sidecar, start the draft server first and use `--fit off` on it:

```sh
# draft machine
./build/bin/llama-draft-server -m dspark.gguf -c 65536 -np 1 -ngl 99 --fit off --host 0.0.0.0 --port 8081

# target machine (deepseek41 target)
llama-server -m target.gguf -c 65536 -np 1 --spec-draft-remote 192.168.1.20:8081 -fit off
```

The target uploads its `tok_embd` and `output` tensors once, then streams the target layer hidden states with
each request. No target weights are needed on the draft machine in advance.

### Requirements and caveats

- **Same vocab.** The draft server fingerprints its vocab (size, type, BOS/EOS and token texts) and the target
  rejects it on any mismatch; the draft GGUF must use the target model's tokenizer.
- **DSpark target.** A DFlash/DSpark sidecar requires a `deepseek41` target and must be started before the
  target server; the target sends the sidecar's `tok_embd` and `output` at startup. `--spec-draft-n-max` is
  clamped to `dflash.block_size`, and `--spec-draft-p-min` uses the sidecar's confidence head when present.
- **DSpark p-min.** With batch verification, a sidecar confidence head helps: `--spec-draft-p-min 0.5` drops
  low-confidence draft columns, cutting rejected columns and their expert loads. Values around 0.7 often
  return no draft at all, so extra remote round trips can cost more than the saved verification. In
  sequential verification p-min no longer changes target speed; 0 keeps the fewest remote calls.
- **Sequential verification (`LLAMA_SPEC_SEQUENTIAL=1`).** Batch verification is the wrong shape for
  streaming MoE: it loads the expert union of every draft column, so a 3-token verify costs about three
  single-token decodes. Sequential verification decodes one anchor token on the normal single-token path,
  runs the remote draft request on a worker thread while that decode runs, and checks drafts one by one.
  A rejected draft never enters the target KV, so no checkpoint or rollback is needed. On dsv4.1 Q2 /
  RTX 4090D this measured 3.75-3.79 tok/s versus 2.3-2.5 tok/s for batch verification (an earlier
  3.34-3.45 was a colder system state), with output md5 identical to a no-draft run. See
  "Recommended profiles" above for the full command. It does not beat no-draft (one target decode per
  token is the floor); it makes remote drafting free instead of a 30-50% regression. Only the remote
  draft implementation is affected.
- **Matching sequence geometry.** `-c` and `-np` must give the same per-sequence context on both sides
  (`n_ctx / n_parallel`), and the draft server must expose at least as many sequences as the target's `-np`.
- **Partial KV removal.** The draft context must support removing a partial sequence (standard attention KV
  caches do); the server refuses to start otherwise.
- **Text-only.** Multimodal prompts are skipped (no remote draft) because image placeholders break the
  token/position mapping.
- **Latency.** Without sequential verification, draft generation is on the critical path: each round is one
  LAN round trip plus the draft model's compute. With `LLAMA_SPEC_SEQUENTIAL=1` it overlaps the target
  anchor decode. Wired Ethernet is recommended.
- **First draft of a request** pays a prompt prefill on the draft server. The server reuses the longest common
  token prefix, so repeated and multi-turn prompts only pay for the new suffix.
- **State recovery.** The target hashes the full token prefix on every draft; a context shift or slot reuse
  that changes it makes the server replay the prompt instead of silently using a stale KV.
- **Failure handling.** If the draft server is unreachable, the target logs the error and disables remote
  drafting after 3 consecutive failures; generation continues without speculation. Restart the target after
  fixing or starting the draft server.
- **Security.** The protocol has no authentication; run it on a trusted LAN only and do not expose the port.
  Use one draft server per target server, because sequences are addressed by slot id.

Details and the wire protocol are in [docs/speculative.md](docs/speculative.md).

## Recent API changes

- [Changelog for `libllama` API](https://github.com/ggml-org/llama.cpp/issues/9289)
- [Changelog for `llama-server` REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

## Hot topics

- **Hugging Face cache migration: models downloaded with `-hf` are now stored in the standard Hugging Face cache directory, enabling sharing with other HF tools.**
- **[guide : using the new WebUI of llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/16938)**
- [guide : running gpt-oss with llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/15396)
- [[FEEDBACK] Better packaging for llama.cpp to support downstream consumers 🤗](https://github.com/ggml-org/llama.cpp/discussions/15313)
- Support for the `gpt-oss` model with native MXFP4 format has been added | [PR](https://github.com/ggml-org/llama.cpp/pull/15091) | [Collaboration with NVIDIA](https://blogs.nvidia.com/blog/rtx-ai-garage-openai-oss) | [Comment](https://github.com/ggml-org/llama.cpp/discussions/15095)
- Multimodal support arrived in `llama-server`: [#12898](https://github.com/ggml-org/llama.cpp/pull/12898) | [documentation](./docs/multimodal.md)
- VS Code extension for FIM completions: https://github.com/ggml-org/llama.vscode
- Vim/Neovim plugin for FIM completions: https://github.com/ggml-org/llama.vim
- Hugging Face Inference Endpoints now support GGUF out of the box! https://github.com/ggml-org/llama.cpp/discussions/9669
- Hugging Face GGUF editor: [discussion](https://github.com/ggml-org/llama.cpp/discussions/9268) | [tool](https://huggingface.co/spaces/CISCai/gguf-editor)
- WebGPU support is now available in the browser, see a blog/demo introducing it [here](https://reeselevine.github.io/llamas-on-the-web/).

----

## Quick start

Getting started with llama.cpp is straightforward. Here are several ways to install it on your machine:

- Install `llama.cpp` using [brew, nix or winget](docs/install.md)
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed, you'll need a model to work with. Head to the [Obtaining and quantizing models](#obtaining-and-quantizing-models) section to learn more.

Example command:

```sh
# Use a local model file
llama-cli -m my_model.gguf

# Or download and run a model directly from Hugging Face
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF

# Launch OpenAI-compatible API server
llama-server -hf ggml-org/gemma-3-1b-it-GGUF
```

## Description

The main goal of `llama.cpp` is to enable LLM inference with minimal setup and state-of-the-art performance on a wide
range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is the main playground for developing new features for the [ggml](https://github.com/ggml-org/ggml) library.

<details>
<summary>Models</summary>

Typically finetunes of the base models below are supported as well.

Instructions for adding support for new models: [HOWTO-add-model.md](docs/development/HOWTO-add-model.md)

#### Text-only

- [X] LLaMA 🦙
- [x] LLaMA 2 🦙🦙
- [x] LLaMA 3 🦙🦙🦙
- [X] [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1)
- [x] [Mixtral MoE](https://huggingface.co/models?search=mistral-ai/Mixtral)
- [x] [DBRX](https://huggingface.co/databricks/dbrx-instruct)
- [x] [Jamba](https://huggingface.co/ai21labs)
- [X] [Falcon](https://huggingface.co/models?search=tiiuae/falcon)
- [X] [Chinese LLaMA / Alpaca](https://github.com/ymcui/Chinese-LLaMA-Alpaca) and [Chinese LLaMA-2 / Alpaca-2](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2)
- [X] [Vigogne (French)](https://github.com/bofenghuang/vigogne)
- [X] [BERT](https://github.com/ggml-org/llama.cpp/pull/5423)
- [X] [Koala](https://bair.berkeley.edu/blog/2023/04/03/koala/)
- [X] [Baichuan 1 & 2](https://huggingface.co/models?search=baichuan-inc/Baichuan) + [derivations](https://huggingface.co/hiyouga/baichuan-7b-sft)
- [X] [Aquila 1 & 2](https://huggingface.co/models?search=BAAI/Aquila)
- [X] [Starcoder models](https://github.com/ggml-org/llama.cpp/pull/3187)
- [X] [Refact](https://huggingface.co/smallcloudai/Refact-1_6B-fim)
- [X] [MPT](https://github.com/ggml-org/llama.cpp/pull/3417)
- [X] [Bloom](https://github.com/ggml-org/llama.cpp/pull/3553)
- [x] [Yi models](https://huggingface.co/models?search=01-ai/Yi)
- [X] [StableLM models](https://huggingface.co/stabilityai)
- [x] [Deepseek models](https://huggingface.co/models?search=deepseek-ai/deepseek)
- [x] [Qwen models](https://huggingface.co/models?search=Qwen/Qwen)
- [x] [PLaMo-13B](https://github.com/ggml-org/llama.cpp/pull/3557)
- [x] [Phi models](https://huggingface.co/models?search=microsoft/phi)
- [x] [PhiMoE](https://github.com/ggml-org/llama.cpp/pull/11003)
- [x] [GPT-2](https://huggingface.co/gpt2)
- [x] [Orion 14B](https://github.com/ggml-org/llama.cpp/pull/5118)
- [x] [InternLM2](https://huggingface.co/models?search=internlm2)
- [x] [CodeShell](https://github.com/WisdomShell/codeshell)
- [x] [Gemma](https://ai.google.dev/gemma)
- [x] [Mamba](https://github.com/state-spaces/mamba)
- [x] [Grok-1](https://huggingface.co/keyfan/grok-1-hf)
- [x] [Xverse](https://huggingface.co/models?search=xverse)
- [x] [Command-R models](https://huggingface.co/models?search=CohereForAI/c4ai-command-r)
- [x] [SEA-LION](https://huggingface.co/models?search=sea-lion)
- [x] [GritLM-7B](https://huggingface.co/GritLM/GritLM-7B) + [GritLM-8x7B](https://huggingface.co/GritLM/GritLM-8x7B)
- [x] [OLMo](https://allenai.org/olmo)
- [x] [OLMo 2](https://allenai.org/olmo)
- [x] [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0924)
- [x] [Granite models](https://huggingface.co/collections/ibm-granite/granite-code-models-6624c5cec322e4c148c8b330)
- [x] [GPT-NeoX](https://github.com/EleutherAI/gpt-neox) + [Pythia](https://github.com/EleutherAI/pythia)
- [x] [Snowflake-Arctic MoE](https://huggingface.co/collections/Snowflake/arctic-66290090abe542894a5ac520)
- [x] [Smaug](https://huggingface.co/models?search=Smaug)
- [x] [Poro 34B](https://huggingface.co/LumiOpen/Poro-34B)
- [x] [Bitnet b1.58 models](https://huggingface.co/1bitLLM)
- [x] [Flan T5](https://huggingface.co/models?search=flan-t5)
- [x] [Open Elm models](https://huggingface.co/collections/apple/openelm-instruct-models-6619ad295d7ae9f868b759ca)
- [x] [ChatGLM3-6b](https://huggingface.co/THUDM/chatglm3-6b) + [ChatGLM4-9b](https://huggingface.co/THUDM/glm-4-9b) + [GLMEdge-1.5b](https://huggingface.co/THUDM/glm-edge-1.5b-chat) + [GLMEdge-4b](https://huggingface.co/THUDM/glm-edge-4b-chat)
- [x] [GLM-4-0414](https://huggingface.co/collections/THUDM/glm-4-0414-67f3cbcb34dd9d252707cb2e)
- [x] [SmolLM](https://huggingface.co/collections/HuggingFaceTB/smollm-6695016cad7167254ce15966)
- [x] [EXAONE-3.0-7.8B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct)
- [x] [FalconMamba Models](https://huggingface.co/collections/tiiuae/falconmamba-7b-66b9a580324dd1598b0f6d4a)
- [x] [Jais](https://huggingface.co/inceptionai/jais-13b-chat)
- [x] [Bielik-11B-v2.3](https://huggingface.co/collections/speakleash/bielik-11b-v23-66ee813238d9b526a072408a)
- [x] [RWKV-7](https://huggingface.co/collections/shoumenchougou/rwkv7-gxx-gguf)
- [x] [RWKV-6](https://github.com/BlinkDL/RWKV-LM)
- [x] [QRWKV-6](https://huggingface.co/recursal/QRWKV6-32B-Instruct-Preview-v0.1)
- [x] [GigaChat-20B-A3B](https://huggingface.co/ai-sage/GigaChat-20B-A3B-instruct)
- [X] [Trillion-7B-preview](https://huggingface.co/trillionlabs/Trillion-7B-preview)
- [x] [Ling models](https://huggingface.co/collections/inclusionAI/ling-67c51c85b34a7ea0aba94c32)
- [x] [LFM2 models](https://huggingface.co/collections/LiquidAI/lfm2-686d721927015b2ad73eaa38)
- [x] [Hunyuan models](https://huggingface.co/collections/tencent/hunyuan-dense-model-6890632cda26b19119c9c5e7) (incl. Hunyuan-v3 `hy_v3`, CatEngine fork)
- [x] [BailingMoeV2 (Ring/Ling 2.0) models](https://huggingface.co/collections/inclusionAI/ling-v2-68bf1dd2fc34c306c1fa6f86)
- [x] [Mellum models](https://huggingface.co/JetBrains/models?search=mellum)

#### Multimodal

- [x] [LLaVA 1.5 models](https://huggingface.co/collections/liuhaotian/llava-15-653aac15d994e992e2677a7e), [LLaVA 1.6 models](https://huggingface.co/collections/liuhaotian/llava-16-65b9e40155f60fd046a5ccf2)
- [x] [BakLLaVA](https://huggingface.co/models?search=SkunkworksAI/Bakllava)
- [x] [Obsidian](https://huggingface.co/NousResearch/Obsidian-3B-V0.5)
- [x] [ShareGPT4V](https://huggingface.co/models?search=Lin-Chen/ShareGPT4V)
- [x] [MobileVLM 1.7B/3B models](https://huggingface.co/models?search=mobileVLM)
- [x] [Yi-VL](https://huggingface.co/models?search=Yi-VL)
- [x] [Mini CPM](https://huggingface.co/models?search=MiniCPM)
- [x] [Moondream](https://huggingface.co/vikhyatk/moondream2)
- [x] [Bunny](https://github.com/BAAI-DCAI/Bunny)
- [x] [GLM-EDGE](https://huggingface.co/models?search=glm-edge)
- [x] [Qwen2-VL](https://huggingface.co/collections/Qwen/qwen2-vl-66cee7455501d7126940800d)
- [x] [LFM2-VL](https://huggingface.co/collections/LiquidAI/lfm2-vl-68963bbc84a610f7638d5ffa)

</details>

<details>
<summary>Bindings</summary>

- Python: [ddh0/easy-llama](https://github.com/ddh0/easy-llama)
- Python: [abetlen/llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- Go: [go-skynet/go-llama.cpp](https://github.com/go-skynet/go-llama.cpp)
- Node.js: [withcatai/node-llama-cpp](https://github.com/withcatai/node-llama-cpp)
- JS/TS (llama.cpp server client): [lgrammel/modelfusion](https://modelfusion.dev/integration/model-provider/llamacpp)
- JS/TS (Programmable Prompt Engine CLI): [offline-ai/cli](https://github.com/offline-ai/cli)
- JavaScript/Wasm (works in browser): [tangledgroup/llama-cpp-wasm](https://github.com/tangledgroup/llama-cpp-wasm)
- Typescript/Wasm (nicer API, available on npm): [ngxson/wllama](https://github.com/ngxson/wllama)
- Ruby: [yoshoku/llama_cpp.rb](https://github.com/yoshoku/llama_cpp.rb)
- Ruby: [docusealco/rllama](https://github.com/docusealco/rllama)
- Rust (more features): [edgenai/llama_cpp-rs](https://github.com/edgenai/llama_cpp-rs)
- Rust (nicer API): [mdrokz/rust-llama.cpp](https://github.com/mdrokz/rust-llama.cpp)
- Rust (more direct bindings): [utilityai/llama-cpp-rs](https://github.com/utilityai/llama-cpp-rs)
- Rust (automated build from crates.io): [ShelbyJenkins/llm_client](https://github.com/ShelbyJenkins/llm_client)
- C#/.NET: [SciSharp/LLamaSharp](https://github.com/SciSharp/LLamaSharp)
- C#/VB.NET (more features - community license): [LM-Kit.NET](https://docs.lm-kit.com/lm-kit-net/index.html)
- Scala 3: [donderom/llm4s](https://github.com/donderom/llm4s)
- Clojure: [phronmophobic/llama.clj](https://github.com/phronmophobic/llama.clj)
- React Native: [mybigday/llama.rn](https://github.com/mybigday/llama.rn)
- Java: [kherud/java-llama.cpp](https://github.com/kherud/java-llama.cpp)
- Java: [QuasarByte/llama-cpp-jna](https://github.com/QuasarByte/llama-cpp-jna)
- Zig: [deins/llama.cpp.zig](https://github.com/Deins/llama.cpp.zig)
- Flutter/Dart: [netdur/llama_cpp_dart](https://github.com/netdur/llama_cpp_dart)
- Flutter: [xuegao-tzx/Fllama](https://github.com/xuegao-tzx/Fllama)
- PHP (API bindings and features built on top of llama.cpp): [distantmagic/resonance](https://github.com/distantmagic/resonance) [(more info)](https://github.com/ggml-org/llama.cpp/pull/6326)
- Guile Scheme: [guile_llama_cpp](https://savannah.nongnu.org/projects/guile-llama-cpp)
- Swift [srgtuszy/llama-cpp-swift](https://github.com/srgtuszy/llama-cpp-swift)
- Swift [ShenghaiWang/SwiftLlama](https://github.com/ShenghaiWang/SwiftLlama)
- Delphi [Embarcadero/llama-cpp-delphi](https://github.com/Embarcadero/llama-cpp-delphi)
- Go (no CGo needed): [hybridgroup/yzma](https://github.com/hybridgroup/yzma)
- Android: [llama.android](/examples/llama.android)

</details>

<details>
<summary>UIs</summary>

*(to have a project listed here, it should clearly state that it depends on `llama.cpp`)*

- [AI Sublime Text plugin](https://github.com/yaroslavyaroslav/OpenAI-sublime-text) (MIT)
- [BonzAI App](https://apps.apple.com/us/app/bonzai-your-local-ai-agent/id6752847988) (proprietary)
- [cztomsik/ava](https://github.com/cztomsik/ava) (MIT)
- [Dot](https://github.com/alexpinel/Dot) (GPL)
- [eva](https://github.com/ylsdamxssjxxdd/eva) (MIT)
- [iohub/collama](https://github.com/iohub/coLLaMA) (Apache-2.0)
- [janhq/jan](https://github.com/janhq/jan) (AGPL)
- [johnbean393/Sidekick](https://github.com/johnbean393/Sidekick) (MIT)
- [KanTV](https://github.com/zhouwg/kantv?tab=readme-ov-file) (Apache-2.0)
- [KodiBot](https://github.com/firatkiral/kodibot) (GPL)
- [llama.vim](https://github.com/ggml-org/llama.vim) (MIT)
- [LARS](https://github.com/abgulati/LARS) (AGPL)
- [Llama Assistant](https://github.com/vietanhdev/llama-assistant) (GPL)
- [LlamaLib](https://github.com/undreamai/LlamaLib) (Apache-2.0)
- [LLMFarm](https://github.com/guinmoon/LLMFarm?tab=readme-ov-file) (MIT)
- [LLMUnity](https://github.com/undreamai/LLMUnity) (MIT)
- [LMStudio](https://lmstudio.ai/) (proprietary)
- [LocalAI](https://github.com/mudler/LocalAI) (MIT)
- [LostRuins/koboldcpp](https://github.com/LostRuins/koboldcpp) (AGPL)
- [MindMac](https://mindmac.app) (proprietary)
- [MindWorkAI/AI-Studio](https://github.com/MindWorkAI/AI-Studio) (FSL-1.1-MIT)
- [Mobile-Artificial-Intelligence/maid](https://github.com/Mobile-Artificial-Intelligence/maid) (MIT)
- [Mozilla-Ocho/llamafile](https://github.com/Mozilla-Ocho/llamafile) (Apache-2.0)
- [nat/openplayground](https://github.com/nat/openplayground) (MIT)
- [nomic-ai/gpt4all](https://github.com/nomic-ai/gpt4all) (MIT)
- [ollama/ollama](https://github.com/ollama/ollama) (MIT)
- [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) (AGPL)
- [PocketPal AI](https://github.com/a-ghorbani/pocketpal-ai) (MIT)
- [psugihara/FreeChat](https://github.com/psugihara/FreeChat) (MIT)
- [ptsochantaris/emeltal](https://github.com/ptsochantaris/emeltal) (MIT)
- [pythops/tenere](https://github.com/pythops/tenere) (AGPL)
- [ramalama](https://github.com/containers/ramalama) (MIT)
- [semperai/amica](https://github.com/semperai/amica) (MIT)
- [withcatai/catai](https://github.com/withcatai/catai) (MIT)
- [Autopen](https://github.com/blackhole89/autopen) (GPL)

</details>

<details>
<summary>Tools</summary>

- [akx/ggify](https://github.com/akx/ggify) – download PyTorch models from Hugging Face Hub and convert them to GGML
- [akx/ollama-dl](https://github.com/akx/ollama-dl) – download models from the Ollama library to be used directly with llama.cpp
- [crashr/gppm](https://github.com/crashr/gppm) – launch llama.cpp instances utilizing NVIDIA Tesla P40 or P100 GPUs with reduced idle power consumption
- [gpustack/gguf-parser](https://github.com/gpustack/gguf-parser-go/tree/main/cmd/gguf-parser) - review/check the GGUF file and estimate the memory usage
- [Styled Lines](https://marketplace.unity.com/packages/tools/generative-ai/styled-lines-llama-cpp-model-292902) (proprietary licensed, async wrapper of inference part for game development in Unity3d with pre-built Mobile and Web platform wrappers and a model example)
- [unslothai/unsloth](https://github.com/unslothai/unsloth) – 🦥 exports/saves fine-tuned and trained models to GGUF (Apache-2.0)

</details>

<details>
<summary>Infrastructure</summary>

- [Paddler](https://github.com/intentee/paddler) - Open-source LLMOps platform for hosting and scaling AI in your own infrastructure
- [GPUStack](https://github.com/gpustack/gpustack) - Manage GPU clusters for running LLMs
- [llama_cpp_canister](https://github.com/onicai/llama_cpp_canister) - llama.cpp as a smart contract on the Internet Computer, using WebAssembly
- [llama-swap](https://github.com/mostlygeek/llama-swap) - transparent proxy that adds automatic model switching with llama-server
- [Kalavai](https://github.com/kalavai-net/kalavai-client) - Crowdsource end to end LLM deployment at any scale
- [llmaz](https://github.com/InftyAI/llmaz) - ☸️ Easy, advanced inference platform for large language models on Kubernetes.
- [LLMKube](https://github.com/defilantech/llmkube) - Kubernetes operator for llama.cpp with multi-GPU and Apple Silicon Metal
  support"
</details>

<details>
<summary>Games</summary>

- [Lucy's Labyrinth](https://github.com/MorganRO8/Lucys_Labyrinth) - A simple maze game where agents controlled by an AI model will try to trick you.

</details>


## Supported backends

| Backend | Target devices |
| --- | --- |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [WebGPU](docs/build.md#webgpu) | All |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [Hexagon [In Progress]](docs/backend/snapdragon/README.md) | Snapdragon |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |

## Obtaining and quantizing models

The [Hugging Face](https://huggingface.co) platform hosts a [number of LLMs](https://huggingface.co/models?library=gguf&sort=trending) compatible with `llama.cpp`:

- [Trending](https://huggingface.co/models?library=gguf&sort=trending)
- [LLaMA](https://huggingface.co/models?sort=trending&search=llama+gguf)

You can either manually download the GGUF file or directly use any `llama.cpp`-compatible models from [Hugging Face](https://huggingface.co/) or other model hosting sites, by using this CLI argument: `-hf <user>/<model>[:quant]`. For example:

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF
```

By default, the CLI would download from Hugging Face, you can switch to other options with the environment variable `MODEL_ENDPOINT`. The `MODEL_ENDPOINT` must point to a Hugging Face compatible API endpoint.

After downloading a model, use the CLI tools to run it locally - see below.

`llama.cpp` requires the model to be stored in the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file format. Models in other data formats can be converted to GGUF using the `convert_*.py` Python scripts in this repo.

The Hugging Face platform provides a variety of online tools for converting, quantizing and hosting models with `llama.cpp`:

- Use the [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) to convert to GGUF format and quantize model weights to smaller sizes
- Use the [GGUF-my-LoRA space](https://huggingface.co/spaces/ggml-org/gguf-my-lora) to convert LoRA adapters to GGUF format (more info: https://github.com/ggml-org/llama.cpp/discussions/10123)
- Use the [GGUF-editor space](https://huggingface.co/spaces/CISCai/gguf-editor) to edit GGUF meta data in the browser (more info: https://github.com/ggml-org/llama.cpp/discussions/9268)
- Use the [Inference Endpoints](https://ui.endpoints.huggingface.co/) to directly host `llama.cpp` in the cloud (more info: https://github.com/ggml-org/llama.cpp/discussions/9669)

To learn more about model quantization, [read this documentation](tools/quantize/README.md)

## [`llama-cli`](tools/cli)

#### A CLI tool for accessing and experimenting with most of `llama.cpp`'s functionality.

- <details open>
    <summary>Run in conversation mode</summary>

    Models with a built-in chat template will automatically activate conversation mode. If this doesn't occur, you can manually enable it by adding `-cnv` and specifying a suitable chat template with `--chat-template NAME`

    ```bash
    llama-cli -m model.gguf

    # > hi, who are you?
    # Hi there! I'm your helpful assistant! I'm an AI-powered chatbot designed to assist and provide information to users like you. I'm here to help answer your questions, provide guidance, and offer support on a wide range of topics. I'm a friendly and knowledgeable AI, and I'm always happy to help with anything you need. What's on your mind, and how can I assist you today?
    #
    # > what is 1+1?
    # Easy peasy! The answer to 1+1 is... 2!
    ```

    </details>

- <details>
    <summary>Run in conversation mode with custom chat template</summary>

    ```bash
    # use the "chatml" template (use -h to see the list of supported templates)
    llama-cli -m model.gguf -cnv --chat-template chatml

    # use a custom template
    llama-cli -m model.gguf -cnv --in-prefix 'User: ' --reverse-prompt 'User:'
    ```

    </details>

- <details>
    <summary>Constrain the output with a custom grammar</summary>

    ```bash
    llama-cli -m model.gguf -n 256 --grammar-file grammars/json.gbnf -p 'Request: schedule a call at 8pm; Command:'

    # {"appointmentTime": "8pm", "appointmentDetails": "schedule a a call"}
    ```

    The [grammars/](grammars/) folder contains a handful of sample grammars. To write your own, check out the [GBNF Guide](grammars/README.md).

    For authoring more complex JSON grammars, check out https://grammar.intrinsiclabs.ai/

    </details>


## [`llama-server`](tools/server)

#### A lightweight, [OpenAI API](https://github.com/openai/openai-openapi) compatible, HTTP server for serving LLMs.

- <details open>
    <summary>Start a local HTTP server with default configuration on port 8080</summary>

    ```bash
    llama-server -m model.gguf --port 8080

    # Basic web UI can be accessed via browser: http://localhost:8080
    # Chat completion endpoint: http://localhost:8080/v1/chat/completions
    ```

    </details>

- <details>
    <summary>Support multiple-users and parallel decoding</summary>

    ```bash
    # up to 4 concurrent requests, each with 4096 max context
    llama-server -m model.gguf -c 16384 -np 4
    ```

    </details>

- <details>
    <summary>Enable speculative decoding</summary>

    ```bash
    # the draft.gguf model should be a small variant of the target model.gguf
    llama-server -m model.gguf -md draft.gguf
    ```

    </details>

- <details>
    <summary>Serve an embedding model</summary>

    ```bash
    # use the /embedding endpoint
    llama-server -m model.gguf --embedding --pooling cls -ub 8192
    ```

    </details>

- <details>
    <summary>Serve a reranking model</summary>

    ```bash
    # use the /reranking endpoint
    llama-server -m model.gguf --reranking
    ```

    </details>

- <details>
    <summary>Constrain all outputs with a grammar</summary>

    ```bash
    # custom grammar
    llama-server -m model.gguf --grammar-file grammar.gbnf

    # JSON
    llama-server -m model.gguf --grammar-file grammars/json.gbnf
    ```

    </details>


## [`llama-perplexity`](tools/perplexity)

#### A tool for measuring the [perplexity](tools/perplexity/README.md) [^1] (and other quality metrics) of a model over a given text.

- <details open>
    <summary>Measure the perplexity over a text file</summary>

    ```bash
    llama-perplexity -m model.gguf -f file.txt

    # [1]15.2701,[2]5.4007,[3]5.3073,[4]6.2965,[5]5.8940,[6]5.6096,[7]5.7942,[8]4.9297, ...
    # Final estimate: PPL = 5.4007 +/- 0.67339
    ```

    </details>

- <details>
    <summary>Measure KL divergence</summary>

    ```bash
    # TODO
    ```

    </details>

[^1]: [https://huggingface.co/docs/transformers/perplexity](https://huggingface.co/docs/transformers/perplexity)

## [`llama-bench`](tools/llama-bench)

#### Benchmark the performance of the inference for various parameters.

- <details open>
    <summary>Run default benchmark</summary>

    ```bash
    llama-bench -m model.gguf

    # Output:
    # | model               |       size |     params | backend    | threads |          test |                  t/s |
    # | ------------------- | ---------: | ---------: | ---------- | ------: | ------------: | -------------------: |
    # | qwen2 1.5B Q4_0     | 885.97 MiB |     1.54 B | Metal,BLAS |      16 |         pp512 |      5765.41 ± 20.55 |
    # | qwen2 1.5B Q4_0     | 885.97 MiB |     1.54 B | Metal,BLAS |      16 |         tg128 |        197.71 ± 0.81 |
    #
    # build: 3e0ba0e60 (4229)
    ```

    </details>

## [`llama-simple`](examples/simple)

#### A minimal example for implementing apps with `llama.cpp`. Useful for developers.

- <details>
    <summary>Basic text completion</summary>

    ```bash
    llama-simple -m model.gguf

    # Hello my name is Kaitlyn and I am a 16 year old girl. I am a junior in high school and I am currently taking a class called "The Art of
    ```

    </details>


## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- See [good first issues](https://github.com/ggml-org/llama.cpp/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) for tasks suitable for first contributions
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information
- Make sure to read this: [Inference at the edge](https://github.com/ggml-org/llama.cpp/discussions/205)
- A bit of backstory for those who are interested: [Changelog podcast](https://changelog.com/podcast/532)

## Other documentation

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development documentation

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)

#### Seminal papers and background on the models

If your issue is with model generation quality, then please at least scan the following links and papers to understand the limitations of LLaMA models. This is especially important when choosing an appropriate model size and appreciating both the significant and subtle differences between LLaMA models and ChatGPT:
- LLaMA:
    - [Introducing LLaMA: A foundational, 65-billion-parameter large language model](https://ai.facebook.com/blog/large-language-model-llama-meta-ai/)
    - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- GPT-3
    - [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- GPT-3.5 / InstructGPT / ChatGPT:
    - [Aligning language models to follow instructions](https://openai.com/research/instruction-following)
    - [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)

## XCFramework
The XCFramework is a precompiled version of the library for iOS, visionOS, tvOS,
and macOS. It can be used in Swift projects without the need to compile the
library from source. For example:
```swift
// swift-tools-version: 5.10
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "MyLlamaPackage",
    targets: [
        .executableTarget(
            name: "MyLlamaPackage",
            dependencies: [
                "LlamaFramework"
            ]),
        .binaryTarget(
            name: "LlamaFramework",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b5046/llama-b5046-xcframework.zip",
            checksum: "c19be78b5f00d8d29a25da41042cb7afa094cbf6280a225abe614b03b20029ab"
        )
    ]
)
```
The above example is using an intermediate build `b5046` of the library. This can be modified
to use a different version by changing the URL and checksum.

## Completions
Command-line completion is available for some environments.

#### Bash Completion
```bash
$ build/bin/llama-cli --completion-bash > ~/.llama-completion.bash
$ source ~/.llama-completion.bash
```
Optionally this can be added to your `.bashrc` or `.bash_profile` to load it
automatically. For example:
```console
$ echo "source ~/.llama-completion.bash" >> ~/.bashrc
```

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
