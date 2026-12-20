# RESULTS.md — the single source of truth for every number

**Rule:** every figure that appears in the README, in BENCHMARK.md or in a conversation about the project must have a row here with a **status** and a **reproduction command**. Statuses:

| Status | Meaning |
|---|---|
| **MEASURED** | measured, configuration known, result reproducible (±spread given) |
| **PENDING** | measured, but the configuration is incomplete or stale — re-measure before quoting |
| **WITHDRAWN** | the claim has been withdrawn — do not quote it |
| **UNMEASURED** | no measurement exists; only an expectation does |

Reference machine: GMKtec NucBox G3, Intel N100 (4C/4T Gracemont), 1× DDR4-3200 16 GB, NVMe, case fan at maximum, machine idle.

---

## R-01 · Decoder, `PURE_AR`, `--gen 400`, `-t4`
- **Value:** 87.7 ms/t → **11.4 tok/s**; aggregate **1142 MB/token**, 13.0 GB/s; spread 1.7 % (3 runs)
- **Status:** MEASURED (2026-12-19/20)
- **Reproduction:** `README.md` §Benchmarking (full command + throttle and clock checks)
- **Caveat:** valid **only** on a machine with no background load.

## R-02 · Stage breakdown (sum = R-01)
| Stage | MB/token | ms/t | GB/s (derived) |
|---|---:|---:|---:|
| dense | 549 | 39.6 | 13.9 |
| hc | 190 | 13.9 | 13.7 |
| moe | 350 | 32.0 | **10.9** |
| lm_head | 38.6 | 3.3 | 11.7 |
| ple | 4.7 | 1.0 | 4.7 |
- **Status:** MEASURED (banner counters); GB/s is derived from nominal bytes over time
- **Caveat:** "GB/s" here is an **average over nominal bytes**, not a measured memory-controller utilisation. It can understate real traffic (speculative reads, prefetch) — treat it as an indicator, not a hardware measurement.

## R-03 · Thread scaling `-t1 → -t4`
- **Value:** 2.32× (220.8 → 95.0 ms/t); one core 5.17 GB/s, four cores 12.02 GB/s
- **Status:** PENDING — both runs were taken with background load; the direction is certain, the ratio needs re-measuring (a clean `-t4` run is 87.7 ms/t)

## R-04 · Sensitivity to background load
- **Value:** 87.7 → 150–232 ms/t with a browser open (1.7–2.7×), no swap, flat `VmRSS`
- **Status:** MEASURED
- **Product consequence:** the non-goal "runs alongside a browser" (PRODUCT.md §4.3)

## R-05 · Thermals / throttling
- **Value:** `thermal_throttle` counter delta **0**, 48 → 66 °C, clock 2781 MHz (`-t4`) vs 2964 MHz (`-t1`)
- **Status:** MEASURED (2026-12-20, fan at maximum)
- **WITHDRAWN:** the earlier claim of "continuous decode above 72 °C with EC/DPTF clock cycling" **did not survive measurement**. Section 1 of `BENCHMARK.md` (91 °C, 132 s above 72 °C) describes runs **with background load and the top lid removed** — do not quote it as current.
- **Reproduction:** the `thr()` helper in `README.md` §Benchmarking.

## R-06 · Memory read ceiling
- **Value:** STREAM AVX2, 512 MiB × 6: `copy` 12.18 GB/s, `triad` 10.15 GB/s (with background load); an earlier clean read: **21.67 GB/s** (`2T` 21.51 / `3T` 21.65 / `4T` 20.92)
- **Status:** PENDING — two conflicting sets; one clean run is required
- **Decision:** until that run exists, 21.67 GB/s is described neither as a "theoretical peak" nor as "the decoder's roof". The decoder reaches 13.0 GB/s (R-01) — that is its own measured figure.

## R-07 · "Standalone GEMV kernel 19.7 GB/s"
- **Status:** **UNMEASURED in context** — the repository records neither the matrix size nor the working set of that probe. On an N100 (6 MB L3) a matrix of ≲ 6 MB measures cache, not DDR4.
- **Action:** DEE-109 (the same kernel on a ≥ 51 MB matrix). Until then this is **not** a target for the decoder.

## R-08 · `lm_head` 1-bit sieve (`4096 → 1024`)
- **Value:** −19.7 % ms/t (4.962 → 3.986), Top-1 160/160, Top-20 19.97/20
- **Status:** MEASURED (160 positions, one technical prompt)
- **Risk:** 160 positions are not enough to claim "no regression on rare tokens" (Polish/code). Expand under DEE-101.

## R-09 · `ple_key`/`ple_value` `Q8_0 → Q4_0 VNNI`
- **Value:** −10.00 MiB RAM, ~−40.3 % ms/t (2.621 → 1.564 at matched clock)
- **Status:** MEASURED (256 tok, 3/3 recall)

## R-10 · Swap / memory
- **Value:** `VmSwap` 0 MiB, `VmRSS` 6.96–6.98 GiB (`152/256` hot experts, `PURE_AR`)
- **Status:** MEASURED

## R-11 · **Output quality (K1–K3 from PRODUCT.md)**
- **Value:** —
- **Status:** **UNMEASURED — blocking for v1.0**
- **What we measure:** top-1 agreement, KL(ref‖test) on top-k, PPL ratio vs `llama.cpp` with the same GGUF, `temp=0`, 200 tokens, 3 prompts (technical EN, PL, code); separately for `--native` and for the A2 cache.
- **Tool:** `python3 tools/quality_eval.py --compare ref.jsonl test.jsonl` (self-test: `--self-test`)
- **Owner:** DEE-101 / DEE-101b

## R-12 · Kernel numeric tests
- **Value:** `ctest -R kernel_numeric` → 8/8 PASS; A2-4L/A2-8L GEMV agrees with an independently decoded reference to **5–9 × 10⁻⁹** (relative error, with and without FWHT); packer SNR: **9.28 dB** (A2-4L) / **14.30 dB** (A2-8L)
- **Status:** MEASURED (2026-12-20, this branch)
- **Meaning:** the "format + algebra" layers lose no precision; the whole quality cost sits in weight quantisation (R-11), not in the kernel.

---

## What is deliberately absent

- Any number without a reproduction command.
- Any "should be faster" without an on-device measurement.
- Any comparison against `llama.cpp` — until DEE-101b lands.
