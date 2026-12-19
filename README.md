<p align="center">
  <img src="assets/banner.png" alt="dynamic-engram-engine — Offline C++20 MoE + Engram Engine for Intel N100" width="100%" />
</p>

# dynamic-engram-engine

**Website:** [dee.titkin.com](https://dee.titkin.com) · **Benchmarks:** [BENCHMARK.md](BENCHMARK.md) · **License:** [Apache 2.0](LICENSE)

Offline, zero-dependency C++20 MoE + Engram inference engine and local knowledge base for low-TDP edge CPUs — developed and benchmarked on a **GMKtec NucBox G3** (**Intel N100**, 4 Gracemont cores, 1× DDR4-3200 16 GB RAM, Intel UHD Xe-LP iGPU, NVMe, **0 MiB process swap**).

It executes **Qwen4-35B-A3B (57B total with 20.5B static Engram)** entirely offline using exact `K=8` MoE routing, custom AVX2/AVX-VNNI/F16C kernels, and a persistent NVMe-backed memory layer without external ML frameworks or separate embedding models.

> ### Product status: **technology preview (v0.9-alpha)**
>
> - **Supported model: exactly one** — `Qwen4-35B-A3B` (40L hybrid GDN/QSA, 256 experts, 20.5B Engram). The geometry is hard-coded; other models are out of scope. See [PRODUCT.md](PRODUCT.md).
> - **Quality is not yet measured.** The engine runs the trunk at 3.06 bpw, expert gate/up at 2.06 bpw, the DeltaNet state in FP16, KV in INT8 and screens `lm_head` with a 1-bit sketch. None of that is benchmarked end-to-end against a reference implementation yet. **Treat output quality as unverified.** Tracked as DEE-101 in [PRODUCT.md](PRODUCT.md).
> - **Every number in this repository has a status** (measured / pending / withdrawn / unmeasured) in [RESULTS.md](RESULTS.md). That file is authoritative; where this README and `RESULTS.md` disagree, `RESULTS.md` wins.
> - **Not** an inference server, not multi-model, not for desktop use next to a browser, no tool-calling or grammars.

## Key Features

- **100% offline & zero external dependencies:** Pure C++20 with OpenMP, pthreads, and optional Vulkan iGPU prefill (`dlopen`).
- **Hybrid 57B MoE + Engram runtime:** 30-layer Gated DeltaNet (`FP16` state), 10-layer QSA (`INT8` KV cache), 256 routed experts (`K=8` exact, `144–152/256` resident in RAM as mmap page cache, cold experts streamed via `io_uring` / `pread` + `O_DIRECT`), and 20.5B static Engram table.
- **Dynamic User-Engram (`.engram_delta`):** Fixed-size builder with windowed ingestion for `.txt`, `.md`, `.pdf`, `.docx`, `.odt`, `.epub`, and `.csv`, with L2-normalized Layer-1 PLE blending (`gate <= 0.30`). The CLI buffers the extracted text and token sequence before ingestion.
- **QSA KV Splicing (`.qsa_kv`):** Precompiled 10-layer QSA INT8 KV blocks with RoPE-rebased multi-chunk stitching (`[#2][#1][Q]` ordering).
- **160-byte MoE Router Fingerprints (`.moe_fp`):** Zero-model semantic & cross-lingual fallback routing built from `L12..L31` Top-8 router histograms with optional mean-centering (`bg_mean`).
- **SAM-First Speculation (`--sam-only`):** Cross-session and document-seeded suffix automaton verification (`B=3..6`), skipping the ~528 MiB MTP `blk.40` drafter when desired.
- **Surprise Gate:** Passive auto-learning of high-NLL declarative facts with imperative-task and secret/PII prefiltering.

## Architecture Overview

```mermaid
flowchart LR
    U["User Prompt / CLI"] --> SG["Surprise Gate\n(prefilter + NLL)"]
    U --> RT["MoE Router\n(exact K=8)"]
    U --> UE["User-Engram Router\n(IDF + 160 B .moe_fp fallback)"]

    UE -->|"0-prefill splice\n[#2][#1][Q]"| QSA["10L QSA\n(INT8 KV cache)"]
    UE -->|"L1 PLE blend\n(gate <= 0.30)"| EN["Static 20.5B Engram\n+ .engram_delta (NVMe)"]

    RT -->|"hot (152/256)"| RAM["Hot Experts\n(mmap, 0 MiB swap)"]
    RT -->|"cold"| NVME["Cold Experts\n(NVMe io_uring / pread)"]

    EN --> DN["30L Gated DeltaNet\n(FP16 state)"]
    DN --> QSA
    RAM --> QSA
    NVME --> QSA

    QSA --> LM["1-bit FWHT lm_head Sieve\n(Top-1024 exact Q8_0)"]
    LM --> SAM["SAM-First Speculation\n(--sam-only, B=3..6)"]
    SAM --> OUT["Streaming Output"]
```

## Key Measured Results (Intel N100)

> All figures below are for an **otherwise idle machine**. See [Benchmarking](#benchmarking):
> with a desktop browser open, the same binary loses about 40% of its throughput.

| Metric / Optimization | Measured Result | Notes |
|---|---|---|
| Effective read ceiling | **>= 15.1 GB/s** (a floor, not a roof) | the in-decoder `hc` kernel sustains `15.1 GB/s` and `dense` `14.5 GB/s` on an idle machine; `bench/stream_roof.c` gives `copy` 12.18 / `triad` 10.15 GB/s, but that probe was run with background load, so the real ceiling is higher and needs re-measuring. `21.67 GB/s` is a **measured** STREAM *read* figure on this box (see `BENCHMARK.md`), not a theoretical peak and **not** a rate the decoder can reach - the decoder sustains `13.0 GB/s` aggregate (R-01/R-06 in [RESULTS.md](RESULTS.md)); the status of both figures is `PENDING` until one clean re-measurement settles them |
| Decode throughput, idle machine (`PURE_AR`, `--gen 400`, fan max) | **87.0-88.5 ms/t**, `11.3-11.4 tok/s`, **~13.0 GB/s** aggregate | 3 consecutive runs, **1.7% spread**. `1142 MB/token`: `dense` 549 MB @14.5 GB/s, `hc` 190 MB @15.1, `moe` 350 MB @11.4, `lm` 38.6 MB @12.0, `ple` 4.7 MB @5.9 |
| Thread scaling `-t1` -> `-t4` (`PURE_AR`, `--gen 400`) | **2.32x** (`220.8 -> 95.0 ms/t`) | one core reaches only 5.17 GB/s, four reach 12.02 GB/s, so `--threads 4` is required, not cosmetic. Both legs were taken with background load on the machine: the direction is certain, the ratio is **pending re-measurement** (a clean `-t4` run is `87.7 ms/t`) |
| Background load sensitivity (browser open vs idle, identical command) | **`87.7 -> 150-232 ms/t`** | idle runs are reproducible to **1.7%**; one browser session costs **1.7-2.7x**. Every stage degrades uniformly while `BEST` stays `~12.5 tok/s`; no swap (`VmSwap = 0`), flat `VmRSS`. A 4-core / 16 GB machine has no headroom for a second workload |
| `lm_head` 1-bit sieve (`sieve_k_cand`: `4096 → 1024`) | **-19.7% ms/t** (`4.962 → 3.986 ms/t`) | `160/160` (**100.0%**) Top-1 agreement, `19.97/20` Top-20 overlap |
| `ple_key` / `ple_value` (`Q8_0 → Q4_0 VNNI`) | **-10.00 MiB RAM**, **~-40.3% ms/t** | `21.25 → 11.25 MiB`; `2.621 → 1.564 ms/t` at matched clock (`rp=1.00`), 0 loops (`256 tok`), `3/3` factual recall |
| Process swap (`152/256` hot experts, `16K` ctx) | **0 MiB `VmSwap`** | `~6.96–6.98 GiB VmRSS` in `PURE_AR` (`--no-mtp --no-suffix`) |
| Best sustained OpenMP profile (`PURE_AR`, ~3 min) | **`4T_PASSIVE`** (`7.28 tok/s` mean, `7.70` steady) | `--threads 4`, `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_PROC_BIND=false`. The ranking of the profiles stands; the absolute value is **pending re-measurement** - an idle-machine `--gen 400` run on the same box reaches `11.4 tok/s` (`87.7 ms/t`), so this row predates the background-load finding noted above |

> **Thermal note (revised 2026-12-20):** Earlier versions of this file claimed that
> continuous decode exceeds `72 °C` and triggers EC/DPTF clock cycling. **That claim did not
> survive measurement and has been withdrawn.** On the reference N100, fan at maximum,
> `--gen 400 --no-mtp --no-suffix`:
>
> | probe | result |
> |---|---|
> | `thermal_throttle/*_throttle_count`, summed over all CPUs | `1616 -> 1616` (delta **0**) |
> | steady-state clock, tail of run | `2781 MHz` (`-t4`) vs `2964 MHz` (`-t1`), **-6.2%** |
> | package temperature | `48 -> 66 °C`, far below the trip point |
>
> A 6% clock difference cannot explain a 2.3x gap. What produced the apparent throttling
> was **background load**: the slow runs were taken with a desktop browser open. The
> identical command on an idle machine gives `87.0-88.5 ms/t` (3 runs, 1.7% spread);
> with a browser in the background it gives `150-232 ms/t`, with **every stage degraded
> uniformly** (1.7-2.7x) while `BEST` stays at `~12.5 tok/s` - a contended machine, not hot
> silicon. On a 4-core / 16 GB box there is no slack: one decode run holds ~7 GiB and the
> cache file wants another ~10 GiB, so a browser steals cores *and* the page cache that the
> hot experts are read from. See [Benchmarking](#benchmarking).

Full tables, methodology, and honest caveats are documented in [BENCHMARK.md](BENCHMARK.md).

## Interactive CLI

<p align="center">
  <img src="assets/cli-demo.png" alt="Qwen4-57B interactive CLI running on Intel N100 in SAM-Only mode with io_uring O_DIRECT" width="680" />
</p>

## Requirements

- **OS:** Linux (`x86_64`, kernel with `linux/io_uring.h` — included in standard `linux-libc-dev`)
- **CPU:** `AVX2`, `FMA3`, `AVX-VNNI`, `F16C` (e.g. Intel N95/N97/N100/N150/N200/i3-N305, Intel 12th gen+, or AMD Zen 5+; `CMakeLists.txt` compiles with `-march=gracemont`)
- **RAM:** 16 GB recommended (~6.5–7.5 GiB `VmRSS` depending on `--hot-experts` and MTP/SAM mode)
- **Disk:** ~54 GB free on a fast NVMe SSD (~23 GB GGUF + ~21 GB Engram + ~10 GB tiered v2 cache)
- **Toolchain:** C++20 compiler (GCC 12+ or Clang 16+), CMake 3.20+, OpenMP, pthreads (no `liburing-dev` or `libvulkan-dev` needed)
- **Optional:** Intel Vulkan driver (for iGPU DP4A prefill; disable with `--no-igpu`), `poppler-utils` (`pdftotext`) / `tesseract-ocr` (for PDF ingest), `unzip` (for `.docx` ingest and the smoke test's docx-extraction check)

## Quickstart (Step by Step)

### 1. Install build tools (Ubuntu / Debian / Linux Mint)
```bash
sudo apt update && sudo apt install -y build-essential cmake
# Optional, for PDF/docx ingest:
sudo apt install -y poppler-utils tesseract-ocr unzip
```

### 2. Clone, check CPU, and build
```bash
git clone https://github.com/marcin-titkin/dynamic-engram-engine.git
cd dynamic-engram-engine
./ui/setup_and_build.sh
```
The script verifies required CPU flags (`AVX2`, `FMA3`, `F16C`, `AVX-VNNI`), compiles `dynamic_engram_cli`, and runs the `ctest` smoke suite.

### 3. Download model files
Model weights are **not** included in this repository. Download the `unsloth/Qwen4-35B-A3B` files from Hugging Face and place them like this:

```text
/path/to/Qwen4-35B-A3B/
├── UD-Q4_K_M/
│   └── Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf   (~23 GB)
└── engram/
    └── Qwen4-35B-A3B-engram-Q8_0.gguf_file           (~21 GB)
```

### 4. Build the one-time tiered v2 cache (~10 GB)
```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
./ui/build_cache.sh
```
This creates `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache` (a few minutes on an N100).

### 5. Start chatting
```bash
./ui/start_engram_cli.sh
```
*(Add `export MODEL_DIR=/path/to/Qwen4-35B-A3B` to your `~/.bashrc` if you don't want to set it in every terminal. You can also override `MODEL_GGUF`, `ENGRAM_FILE`, and `CACHE_FILE` individually.)*

## Usage & Manual Commands

`ui/chat_dynamic.sh` defaults to `4T_PASSIVE`, `--sam-only`, `--hot-experts 152`, `--moe-top-p 1.00` (exact `K=8`), `--no-think`, and `--repeat-penalty 1.05`.

### Interactive chat (no document library)
```bash
./ui/chat_dynamic.sh --chat
```

### Interactive chat with a user engram library (`~/engrams`)
```bash
./ui/start_engram_cli.sh
```

### Stream-ingest a document (`.txt` / `.pdf`) into `.engram_delta`
```bash
./ui/chat_dynamic.sh \
  --ingest /path/to/manual.pdf \
  --save-engram ~/engrams/manual.engram_delta \
  --ingest-overlap 48
```

### Pure autoregressive baseline (`PURE_AR`)
```bash
./ui/chat_dynamic.sh --no-mtp --no-suffix --chat
```

### Manual build & cache commands
```bash
cmake -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure

./build/dynamic_engram_cli \
  "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" \
  --engram "$MODEL_DIR/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --cache "$MODEL_DIR/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf.tiered_v2.n100cache" \
  --build-cache --threads 4
```

### Direct CLI options
```bash
./build/dynamic_engram_cli --help
```

## Quality gate

Throughput without a quality figure is not a result. Two commands exist for this:

```bash
# 1. Kernel numerics: packed A2-4L/A2-8L tiles are decoded independently and compared
#    against a scalar reference; the packer SNR is bounded. No model file needed.
ctest --test-dir build -R kernel_numeric --output-on-failure

# 2. Model quality: compare two token-level logit dumps of the same prompt at temp 0
#    (reference = llama.cpp with the same GGUF). Self-test validates the maths first.
python3 tools/quality_eval.py --self-test
python3 tools/quality_eval.py --compare ref.jsonl test.jsonl \
    --min-top1 0.95 --max-kl 0.05 --max-dlogit 0.5
```

The gate reports top-1 agreement, top-20 overlap, a top-k-restricted KL (a lower bound on the
true KL) and a perplexity ratio when both dumps record the produced token. It exits non-zero
below threshold, so it can run in CI. **Wiring the logit dumps is still open** (DEE-101b): the
engine side needs `--dump-top-k` reshaped to JSONL, the reference side needs llama.cpp's
`--save-all-logits` converted. Until that lands, K1–K3 in [RESULTS.md](RESULTS.md) are
`UNMEASURED` and the preview status above stands.

## Benchmarking

All numbers in this file and in [BENCHMARK.md](BENCHMARK.md) are taken in `PURE_AR`
(`--no-mtp --no-suffix`) with `--gen 400`, so that the measurement sits in steady state
instead of inside the turbo window, and with the case fan at maximum.

Rule out the confounders in this order before believing any result:

```bash
cd dynamic-engram-engine

# 1. No leftover process holding RAM - one run needs ~7 GiB of a 16 GB machine.
ps -eo comm= | grep dynamic_engram
awk '/SwapTotal|SwapFree/{printf "%s %s kB\n", $1, $2}' /proc/meminfo

# 1b. Nothing else consuming CPU - a browser is enough to halve throughput.
ps -eo pcpu,comm --sort=-pcpu | head -5

# 2. Hardware throttle counters, summed over all CPUs. The delta must be 0.
thr() { cat /sys/devices/system/cpu/cpu*/thermal_throttle/*_throttle_count \
        | awk '{s+=$1} END{print s}'; }
echo "before: $(thr)"

# 3. Steady-state clock during the run (ignore the first ~10 s, that is turbo).
( while :; do grep -m1 'cpu MHz' /proc/cpuinfo; sleep 1; done ) > /tmp/clk.txt &
CLK=$!
./build/dynamic_engram_cli "$MODEL_GGUF" --engram "$ENGRAM_FILE" --cache "$CACHE_FILE" \
  --hot-experts 152 --no-mtp --no-suffix --threads 4 --gen 400 \
  --prompt "Explain hardware prefetching in three sentences."
kill $CLK
echo "after: $(thr)"    # must equal "before"
```

Rules this project learned the hard way:

- **Close everything else, especially a browser.** On this box a single browser session moves
  an identical run from `87.7` to `150-232 ms/t`: it takes CPU *and* it takes the page cache
  away from the hot experts, so the slowdown shows up in the decoder (`dense`, `hc`, `moe`),
  not in `io`. With the machine idle, three consecutive runs agree to **1.7%** - that is the
  reproducibility this benchmark is capable of, and the only regime where an A/B means
  anything.
- **An A/B must differ in exactly one variable.** Changing the fan, the cache state and the
  number of live processes at once produces irreproducible 2.3x effects.
- **Judge steady state, not the first tokens.** That is what `--gen 400` is for.
- **A slowdown that is uniform across all stages means a contended resource** (a stray
  process, a browser, a shared core) - not hot silicon.
- **A stage that gets slower with more threads** (here `io`: `0.9 ms` at `-t1` vs `2.2 ms`
  at `-t4`) points at contention or serialization in that stage, and is worth profiling on
  its own.
- **`/proc/cpuinfo` MHz alone is not a throttle signal.** Cross-check it against the
  `thermal_throttle` counters and the package temperature.

## Session snapshot compatibility

Session snapshots written by this version use format v2. Older `.n100state` files are rejected; regenerate them from the original session input. Version 2 binds a snapshot to the local model artifacts and runtime configuration. Copying or replacing a weight file may require regenerating snapshots even if its bytes are unchanged. Loading validates the payload in temporary memory, which adds up to one payload-sized buffer during restore.

## Repository Layout

- `src/` — Header-only C++20 runtime, SIMD/VNNI kernels, Vulkan DP4A prefill runner, GGUF tokenizer, and Dynamic User-Engram / QSA / SAM / MoE-FP modules.
- `tools/` — `dynamic_engram_cli.cpp` interactive/batch CLI and standalone validation tools.
- `tests/` — `dynamic_engram_smoke.test.cpp` (I/O, formats, session state) and `kernel_numeric.test.cpp` (A2-4L/A2-8L GEMV correctness, packer SNR) — both in `ctest`.
- `tools/quality_eval.py` — quality gate: top-1 / KL / perplexity-ratio against a reference logit dump (`--self-test` included).
- `PRODUCT.md` — scope, non-goals, KPIs, roadmap and release criteria. `RESULTS.md` — the single source of truth for every number.
- `ui/` — Helper and launch scripts (`setup_and_build.sh`, `build_cache.sh`, `chat_dynamic.sh`, `start_engram_cli.sh`) and icon.
- `assets/` — Repository hero banner (`banner.png`, `1280×640`, also sized for GitHub Social Preview) and live CLI screenshot (`cli-demo.png`).
- `BENCHMARK.md` — Measured hardware numbers, caveats, and experiment summaries.

## Known Limitations

- **Single-stream edge focus:** Designed for single-user interactive inference on constrained RAM, not multi-tenant serving or continuous batching.
- **Architecture target:** Compiled with `-march=gracemont` (Intel N100 / Alder Lake-N); older CPUs without AVX-VNNI are not supported.
- **Background load costs ~40% of throughput:** on this 4-core / 16 GB box a desktop browser is enough to move an identical run from `87.7 ms/t` (`11.4 tok/s`) to `150-232 ms/t` (`6.5-4.3 tok/s`). It takes cores *and* the page cache the hot experts are read from, so the loss appears in `dense` / `hc` / `moe`, not in `io`. That `6.5 tok/s` is the realistic figure for chatting while browsing; close the browser for the figures in the table above.
- **Benchmark hygiene:** with 4 cores and 16 GB, a leftover CLI process or any background app shows up as a `1.7-2.7x` slowdown of **every** stage - the same signature a throttled CPU would produce. Temperature has not been shown to affect steady-state throughput here (the `thermal_throttle` counters stayed flat across a 400-token run). Check `ps -eo comm= | grep dynamic_engram`, `ps -eo pcpu,comm --sort=-pcpu | head -5` and the `thermal_throttle` counters before trusting any number, including the ones in this file.
- **Five stacked approximations, quality unmeasured:** 3.06 bpw trunk, 2.06 bpw expert gate/up, FP16 DeltaNet state (the checkpoint is FP32), INT8 KV, 1-bit `lm_head` sieve. Each is defensible alone; the product of all five is not measured (`RESULTS.md` R-11). Do not quote this engine as "Qwen4-35B-A3B at Q4_K_M quality".
- **No cache integrity check:** the cache header validates magic, version and file size only — a bit-flip on the SSD degrades output silently. Tracked as DEE-106.
- **Memory has no plan B:** 5.56 GiB of hot experts sit in anonymous hugepages without `mlock`; under memory pressure the kernel will swap them and throughput collapses. Tracked as DEE-107.
- **No bundled weights:** You must supply your own Qwen4-35B-A3B GGUF, static Engram file, and tiered v2 cache (generated via `--build-cache`).

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
