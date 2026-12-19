# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can significantly accelerate token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### Muse Glimmer 1.5 (`draft-dflash2`)

This fork backports the GGUF runtime from [llama.cpp b13489](https://github.com/ggml-org/llama.cpp/tree/b13489),
including the [1.5 still image projector](https://github.com/ggml-org/llama.cpp/pull/35153),
[DFlash2 sampling](https://github.com/ggml-org/llama.cpp/pull/30663) and the answer prefill
from [PR 35191](https://github.com/ggml-org/llama.cpp/pull/35191).

Run the following PowerShell commands from the repository root. Set `$dir` to the directory
containing the main GGUF and the 1.5 projector. The NVFP4 file belongs in its `dflash` subdirectory.

```powershell
$dir = 'D:\Models\Muse-Glimmer-1.5'
$target = Join-Path $dir 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
$vision = Join-Path $dir 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf'
$draft = Join-Path $dir 'dflash\dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'
$base = @('-m', $target, '--mmproj', $vision, '-c', '8192', '-np', '1', '-b', '1024', '-ub', '512',
          '-ngl', '99', '-fa', 'on', '--fit', 'off', '--jinja', '--reasoning', 'off', '--host', '127.0.0.1')
$spec = @('-md', $draft, '-ngld', '99', '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '15')
.\build\bin\Release\llama-server.exe @base @spec
```

- Use `@base` alone for regular decoding. Remove `--mmproj` and its path for text-only operation.
- Use `--reasoning auto` to allow reasoning. The template supports `reasoning_effort` values
  `low`, `medium`, `high`, and `xhigh`. When thinking is off, requests without tools prefill the answer header.
- The local draft shares token embeddings and the output head. Its 16 rows contain an anchor and
  up to 15 proposals. The loader detects DFlash2 from the selector tensors when only `-md` is given.
  Choose the depth explicitly for repeatable measurements. A lower `--spec-draft-n-max` or higher
  `--spec-draft-p-min` can improve the fraction accepted while reducing tokens per second.
- At nonzero temperature, use `--spec-draft-sampling probabilistic` to sample the selector and
  verify with rejection sampling. Greedy verification is used at temperature zero.
- For a separate greedy draft process on the same machine, first run
  `llama-draft-server -m $draft -ngl 99 -fa on -c 8192 -np 1 --host 127.0.0.1 --port 8081`.
  Then run `llama-server @base --spec-draft-remote 127.0.0.1:8081 --spec-draft-n-max 15`.
  Both executables are in `build\bin\Release`. The target transfers two weights at startup
  and sends the selected layer inputs for text and images during generation.

#### Device feature transfer

With a local DFlash2 draft on the same GPU, the target packs the selected layer inputs into
one device buffer. The draft gathers the corresponding rows in batch order, including image
embeddings. The buffer uses `4 * n_batch * n_embd * n_target_layers` bytes. For Glimmer 1.5
with `-b 1024` this is 130 MiB. Check for `DFlash target features via device buffer` at startup.

Set `LLAMA_DFLASH_DEV=0` before starting the process to compare against host copies. The host
path is also used for unavailable device buffers, incompatible devices, non-ascending layer IDs
and remote drafts. Use [GGML_CUDA_MMQ_PREC](build.md#ggml_cuda_mmq_prec) to control activation
precision separately. The feature transfer and precision policy follow
[llama.cpp b13489](https://github.com/ggml-org/llama.cpp/tree/b13489).

#### Measuring throughput

`scripts/bench-muse-glimmer.py` starts one localhost server at a time, checks arithmetic and
newspaper OCR, runs a Chinese prompt and measures a 4096-token C++ prompt. Use
`python scripts/bench-muse-glimmer.py $dir` for the default comparison. The optional
`--bigcodebench` argument uses the public [Magnitude code:4k fixture](https://github.com/magnitudedev/magnitude/blob/ba5c8e927dae0c393e7d016fc698ca1f15f0af8d/inference/evaluation/fixtures/README.md)
with its first probe, BigCodeBench/1139. It fits whole turns under 4096 tokens and withholds the
reference answer. This can produce fewer than 4096 input tokens. The script verifies the pinned
Parquet hash and uses the examples as text only.

```powershell
python -m pip install --target build/muse-pylibs duckdb
$env:PYTHONPATH = 'build/muse-pylibs'
$url = 'https://huggingface.co/datasets/bigcode/bigcodebench/resolve/b74c0d0bf70d2c0bc459be537895cca163007f1a/data/v0.1.4-00000-of-00001.parquet'
curl.exe -fL $url -o build/muse-bigcodebench.parquet
python scripts/bench-muse-glimmer.py $dir --bigcodebench build/muse-bigcodebench.parquet --depths 0 4 8 11 15 --reps 3
```

The test fixes the template date to 2026-12-19, temperature to zero, seed to 42, and disables
prompt reuse. For the coding tasks it reports the median server decode rate across repeats.
The JSON files under `build/muse-bench` include every run's wall time, prefill time, decode time,
generated text and draft counts. Compute acceptance as `draft_n_accepted / draft_n`. Compare
the number of tokens accepted per verification round as well as the fraction accepted.

### Remote Draft Model (`draft-remote`)

The draft model can run on another machine while the target model and the
verification stay local. This saves the VRAM that the draft model would
otherwise occupy on the target machine.

The remote side runs `llama-draft-server`, which loads the draft model and
serves draft tokens over HTTP. The local `llama-server` keeps its normal
speculative verification loop and only receives tokens. The two sides only need
TCP connectivity and do not share an OS or a GPU vendor; for example, the draft
server can run on macOS with Metal while the target runs on Windows with CUDA.

For a regular draft model only token ids cross the network; the draft GGUF is
the only file needed on the remote machine. A DFlash/DSpark sidecar additionally
needs the target model's `tok_embd` and `output` tensors plus the target layer
inputs at runtime. The target sends those weights once when it connects and then
streams the layer inputs with each draft request - see the DSpark notes below.

On the draft machine:

```bash
llama-draft-server -m draft.gguf -c 65536 -np 1 -ngl 99 --host 0.0.0.0 --port 8081
```

On the target machine:

```bash
llama-server -m target.gguf -c 65536 -np 1 --spec-draft-remote 192.168.1.20:8081 -fit off
```

Notes:

- `--spec-draft-remote` implies `--spec-type draft-remote`.
- The draft model vocab must match the target model exactly (size, type, BOS/EOS and token texts).
- `-c` and `-np` on the draft server must match the target server: the usable per-sequence
  context is `n_ctx / n_parallel` on both sides.
- The draft server must support partial sequence removal (standard attention KV caches do).
- Remote DFlash2 supports image prompts with Muse Glimmer 1.5. Other remote drafts skip multimodal prompts.
- The protocol has no authentication; run it on a trusted LAN only. Use one draft server
  per target server, because sequences are addressed by slot id.
- If the draft server is unreachable, the target server logs an error and disables remote
  drafting after a few failed requests; generation continues normally.

#### DFlash / DSpark drafts

A DFlash/DSpark sidecar (for example `dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf`)
has no token embeddings or output head of its own and consumes hidden states from
specific target layers. `llama-draft-server` detects the sidecar from its GGUF
metadata and switches to the extended protocol:

```bash
# draft machine, start this first
llama-draft-server -m dspark.gguf -c 65536 -np 1 -ngl 99 --fit off --host 0.0.0.0 --port 8081

# target machine (the target must be a deepseek41 model, e.g. DeepSeek-V4.1-Flash)
llama-server -m target.gguf -c 65536 -np 1 --spec-draft-remote 192.168.1.20:8081 -fit off
```

- Both machines must run this fork revision. The target's `llama-server` is
  what extracts the layer inputs, uploads `tok_embd`/`output` and streams the
  features; the draft side only provides `llama-draft-server`.
- The target uploads its `tok_embd` and `output` tensors once at startup (a few
  hundred MiB to a few GiB depending on the target quantization), then streams
  the hidden states of the draft's `dflash.target_layers` with each request.
  The upload blocks the target server's startup; the draft server keeps the
  tensors until it exits.
- `-fit off` is required on the draft server: the external target weights are not
  known during the fitting pass. (`llama-draft-server` now disables `-fit`
  automatically for a dflash GGUF.)
- DSpark supports `deepseek41`, `inkling2` and `inkling2_loop`. DFlash2 supports `muse-glimmer`.
  Target layer indices must be inside the target model.
- The draft server maps target positions into its own local range, so its `-c`
  only needs to cover the sliding window plus the number of tokens generated in
  one request - it does not need the target's prompt length. `-np` must still
  match the target server.
- `--spec-draft-n-max` is clamped to the draft's trained block size.
  `--spec-draft-p-min` uses the sidecar's confidence head when present.
- Unlike a regular remote draft, the first draft of each request pays for a full
  window of target features (the draft only needs the sliding-window range, not
  the whole prompt). Subsequent drafts in the same request send one feature row
  per accepted token.

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This implementation looks for the last n-gram in history that matches the current n-gram and creates a draft using the m tokens following the matched n-gram. It is the simplest self-speculative approach with minimal overhead.

```
llama-server [...] --spec-type ngram-simple --spec-draft-n-max 64
```

#### n-gram Map Key (`ngram-map-k`)

This implementation looks for the current n-gram of size n (called the _key_) in the token history. If the key n-gram is followed by the same m tokens (called the _mgram_) multiple times, it creates a draft using these m tokens. This approach requires a minimum number of occurrences (argument `--spec-ngram-map-k-min-hits`, default is 1) before generating drafts.

The number of accepted tokens is stored for each used n-gram.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --spec-draft-n-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This experimental implementation looks for the current n-gram of size n (called the _key_) in the token history. For each key, up to four _values_ (n-grams of size m, called _mgrams_) are tracked. An internal statistic counts the occurrences of each mgram after the key n-gram. If one mgram is significantly more frequent than the others, it is used as the draft.

The number of accepted tokens is stored for each used n-gram.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`

llama-server ... --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in llama.vim)
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

### General Speculative Parameters

```
--spec-type [none|draft-simple|draft-mtp|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod]
                                        comma-separated list of types of speculative decoding to use
                                        (default: none)
                                        (env: LLAMA_ARG_SPEC_TYPE)
--spec-default                          use default speculative decoding config
                                        (enables ngram-mod)
```

### Draft Model Parameters

```
--spec-draft-model, -md, --model-draft  FNAME
                                        draft model for speculative decoding (default: unused)
                                        (env: LLAMA_ARG_SPEC_DRAFT_MODEL)
--spec-draft-remote                     HOST:PORT
                                        run the draft model on a remote llama-draft-server
                                        and receive draft tokens over HTTP (implies --spec-type draft-remote)
                                        (env: LLAMA_ARG_SPEC_DRAFT_REMOTE)
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft  <user>/<model>[:quant]
                                        HuggingFace repository for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_HF_REPO)
--spec-draft-n-max                      N
                                        number of tokens to draft for speculative decoding (default: 3)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min                      N
                                        minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-p-split, --draft-p-split   P
                                        speculative decoding split probability (default: 0.10)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_SPLIT)
--spec-draft-p-min, --draft-p-min       P
                                        minimum speculative decoding probability (greedy) (default: 0.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft  N
                                        max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)
                                        (env: LLAMA_ARG_N_GPU_LAYERS_DRAFT)
--spec-draft-device, -devd, --device-draft  <dev1,dev2,..>
                                        comma-separated list of devices to use for offloading the draft model
                                        (use --list-devices to see available devices)
```

### Draft Model CPU Scheduling Parameters

```
--spec-draft-threads, -td, --threads-draft  N
                                        number of CPU threads to use during generation
--spec-draft-threads-batch, -tbd, --threads-batch-draft  N
                                        number of threads to use during batch and prompt processing (default: same as --threads-draft)
--spec-draft-cpu-mask, -Cd, --cpu-mask-draft  M
                                        Draft model CPU affinity mask. Complements cpu-range-draft
--spec-draft-cpu-range, -Crd, --cpu-range-draft  lo-hi
                                        Ranges of CPUs for affinity. Complements --cpu-mask-draft
--spec-draft-cpu-strict, --cpu-strict-draft  <0|1>
                                        Use strict CPU placement for draft model (default: same as --cpu-strict)
--spec-draft-prio, --prio-draft  N
                                        set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll, --poll-draft  <0|1>
                                        Use polling to wait for draft model work (default: same as --poll)
--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft  M
                                        Draft model CPU affinity mask for batch. Complements cpu-range-batch-draft
--spec-draft-cpu-range-batch, -Crbd, --cpu-range-batch-draft  lo-hi
                                        Ranges of CPUs for affinity for batch. Complements --cpu-mask-batch-draft
--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft  <0|1>
                                        Use strict CPU placement for draft model batch (default: --cpu-strict-draft)
--spec-draft-prio-batch, --prio-batch-draft  N
                                        set draft process/thread priority for batch : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll-batch, --poll-batch-draft  <0|1>
                                        Use polling to wait for draft model work for batch (default: --poll-draft)
```

### Draft Model KV Cache and Tensor Override Parameters

```
--spec-draft-type-k, -ctkd, --cache-type-k-draft  TYPE
                                        KV cache data type for K for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K)
--spec-draft-type-v, -ctvd, --cache-type-v-draft  TYPE
                                        KV cache data type for V for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V)
--spec-draft-override-tensor, -otd, --override-tensor-draft  <tensor name pattern>=<buffer type>,...
                                        override tensor buffer type for draft model
--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft
                                        keep all Mixture of Experts (MoE) weights in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_CPU_MOE)
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft  N
                                        keep the MoE weights of the first N layers in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE)
```

### n-gram Mod Parameters

```
--spec-ngram-mod-n-match                N
                                        ngram-mod lookup length (default: 24)
--spec-ngram-mod-n-min                  N
                                        minimum number of ngram tokens to use for ngram-based speculative decoding (default: 48)
--spec-ngram-mod-n-max                  N
                                        maximum number of ngram tokens to use for ngram-based speculative decoding (default: 64)
```

### n-gram Simple Parameters

```
--spec-ngram-simple-size-n              N
                                        ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-simple-size-m              N
                                        ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-simple-min-hits            N
                                        minimum hits for ngram-simple speculative decoding (default: 1)
```

### n-gram Map Key Parameters

```
--spec-ngram-map-k-size-n               N
                                        ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k-size-m               N
                                        ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k-min-hits             N
                                        minimum hits for ngram-map-k speculative decoding (default: 1)
```

### n-gram Map Key-4-Values Parameters

```
--spec-ngram-map-k4v-size-n             N
                                        ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k4v-size-m             N
                                        ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k4v-min-hits           N
                                        minimum hits for ngram-map-k4v speculative decoding (default: 1)
```

### `--spec-type TYPE`

Specifies a comma-separated list of speculative decoding types to use.

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default) |
| `draft-simple` | Use a simple draft model for speculation |
| `draft-remote` | Use a draft model running on a remote llama-draft-server |
| `draft-mtp` | Use Multi Token Prediction (MTP) heads from the main model |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

**Example:** Multiple speculative implementations.
```bash
./llama-server [...] --spec-type ngram-mod,ngram-map-k4v
```

### `--spec-ngram-*-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-n` for `ngram-simple`
- `--spec-ngram-map-k-size-n` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-n` for `ngram-map-k4v`
- `--spec-ngram-mod-n-match` for `ngram-mod`

### `--spec-ngram-*-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-m` for `ngram-simple`
- `--spec-ngram-map-k-size-m` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-m` for `ngram-map-k4v`

### `--spec-ngram-*-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-min-hits` for `ngram-simple`
- `--spec-ngram-map-k-min-hits` for `ngram-map-k`
- `--spec-ngram-map-k4v-min-hits` for `ngram-map-k4v`

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## Benchmarking

To measure the end-to-end effect of speculative decoding (throughput, latency, and draft acceptance) across diverse prompts, see the SPEED-Bench client in [tools/server/bench/speed-bench](../tools/server/bench/speed-bench/README.md).
It runs against a running `llama-server` and can compare a baseline run against a speculative-decoding run.
