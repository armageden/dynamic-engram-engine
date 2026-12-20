# PRODUCT.md — dynamic-engram-engine

**Product status:** technology preview (v0.9-alpha) · **Owner:** Marcin Titkin · **Date:** 2026-12-20
**This document overrides the README on scope and quality criteria. For numbers, the only source of truth is `RESULTS.md`.**

---

## 1. Why this exists

> **Run a 35B-A3B model (57 B including the Engram table) fully offline on a 6 W CPU, in 7 GiB of RAM, with a swappable knowledge memory — and know what that costs in quality.**

Job-to-be-done: *"I want a local assistant that knows my documents, works without internet or a GPU, on hardware that sits in a closet — and I want to be sure it is not lying because of quantisation."*

Second JTBD (research): *"I want a platform for experiments with weight tiering, speculation and associative memory on edge hardware, with honest measurement."*

## 2. Who it is for

| Persona | Need | What they get | What they do not get |
|---|---|---|---|
| **Engineer/hobbyist with a mini-PC (N100/N150)** | a large model without GPU or cloud | 11 tok/s, 7 GiB RSS, one model, CLI + document library | running alongside a browser, any quality guarantee |
| **Edge-inference researcher** | a controlled testbed: precision tiering, `io_uring`, speculation, measurements | readable kernels, a 4K-aligned cache format, experimental flags | a stable API, reproducibility without a quiet machine |
| **Anti-persona: application teams** | server, batching, tool-calling, multiple models | — | **deliberately out of scope** (see §4) |

## 3. Value proposition (honestly stated)

**11.4 tok/s at 1142 MB of traffic per token on an N100.** For comparison: `llama.cpp` with the same Q4_K_M on the same machine streams ~1.7–1.9 GB/token → ~7.5 tok/s.

The entire gain **comes from bit-width, not from kernels**: trunk at 3.06 bpw, experts at 2.06/3.06 bpw, DeltaNet state in FP16, KV in INT8, `lm_head` screened by a 1-bit sketch. That is the point of the product — *compression plus tiering as a mixed-precision mechanism on single-channel DDR4 hardware*.

**The price of that gain is currently unknown.** Closing that unknown (DEE-101) is a precondition for v1.0 — see §6.

## 4. What this is NOT (deliberate non-goals)

1. **Not a general-purpose inference engine.** One hard-coded geometry (`N_LAYERS=40`, `D_MODEL=2048`, 256 experts). A new model means a recompile plus a new cache format.
2. **Not a server.** No batching, no concurrency, no priorities, no auth. `--json-chat` is an interface for one local GUI, not an API.
3. **Not a desktop tool to use next to a browser.** 1.7–2.7× slowdown under background load is documented; four cores have no headroom.
4. **No tool-calling, grammars or structured output.** If you need those, use `llama.cpp`.
5. **No Q4_K_M quality guarantee.** Until DEE-101 lands we do not know what we lose, so we promise nothing.
6. **Not cross-platform.** Linux x86_64, AVX-VNNI, `io_uring`. Windows/macOS are out of scope.

## 5. KPIs and thresholds

| # | Metric | Today | v1.0 threshold | How it is measured | CI gate |
|---|---|---:|---:|---|---|
| K1 | **Top-1 agreement vs `llama.cpp` (temp 0, 200 tok)** | **unknown** | ≥ 95 % | `tools/quality_eval.py` | yes |
| K2 | **KL(ref‖test) on top-k** | unknown | ≤ 0.05 | same | yes |
| K3 | **PPL ratio on 20 KB (PL+EN+code)** | unknown | ≤ 1.03 | same | yes |
| K4 | Throughput `PURE_AR`, `--gen 400` | 87.7 ms/t = 11.4 tok/s | ≥ 11.4 tok/s (no regression) | README §Benchmarking | no (hardware) |
| K5 | MoE GB/s | 10.9 | ≥ 15.0 | `--profile-dense` / stage counters | no |
| K6 | `VmRSS` / `VmSwap` | 6.96 GiB / 0 | ≤ 7.5 GiB / 0 | `/proc/self/status` | no |
| K7 | Startup | 12.2 s | ≤ 15 s | banner | no |
| K8 | Kernel numeric tests | **8/8 PASS (new)** | must stay green | `ctest` | yes |
| K9 | Cache integrity | none | `--verify-cache` + checksum | CLI | yes (nightly) |

Rule: **K1–K3 matter more than K4–K7.** A faster engine of unknown fidelity is a negative-value product.

## 6. Definition of Done — v1.0 "usable"

- [ ] **DEE-101** — quality harness; K1–K3 measured and written into `RESULTS.md` with the command and the commit hash.
- [x] **DEE-102** — kernel numeric tests for A2-4L/A2-8L in `ctest` (8 assertions, no model file needed).
- [x] **DEE-103** — `--profile-dense` no longer reports zeros in `PURE_AR`; no measurement means an explicit message.
- [x] **DEE-104** — a single source of truth for numbers (`RESULTS.md`); the README↔BENCHMARK contradiction is removed.
- [ ] **DEE-105** — MoE: row-block flattening, K5 ≥ 15 GB/s, with an equivalence test.
- [ ] **DEE-106** — cache integrity (`--verify-cache` plus a checksum written by `--build-cache`).
- [ ] **DEE-107** — `mlock`, a memory budget and automatic `--hot-experts` degradation under pressure.
- [ ] **DEE-108** — one CI workflow (`.github/workflows/ci.yml`): build + `ctest` + harness `--self-test`.

## 7. Roadmap

### Now (this sprint — shipped in this branch)
| ID | Goal | Acceptance |
|---|---|---|
| DEE-101 | quality harness `tools/quality_eval.py` | `--self-test PASS`; the gate rejects a 73 % top-1 model |
| DEE-102 | kernel numeric tests | `ctest` green; GEMV vs reference < 1e-4; SNR inside the expected window |
| DEE-103 | `--profile-dense` fix | sub-stages measured in `PURE_AR`; missing data reported on stderr |
| DEE-104 | `RESULTS.md` + README/BENCHMARK corrections | every figure has a status and a source; no contradictions |

### Next (two weeks)
| ID | Goal | Acceptance |
|---|---|---|
| DEE-101b | wire logit dumps from `llama.cpp` (its `--save-all-logits` → JSONL) and from our CLI (`--dump-top-k` → JSONL) | one command produces K1–K3 |
| DEE-105 | MoE: `gemv_*_multi_raw(ptr[], n_exp, ...)`, 8 experts × 32 row-blocks across 4 threads | bit-exact equivalence test vs 8 separate calls; K5 ≥ 15 GB/s on device |
| DEE-106 | cache: `--verify-cache` plus checksum | a corrupted file is caught before start, not after 200 tokens |
| DEE-109 | roof re-measurement: the same kernel on 51 MB (i.e. not L3-resident) | the number lands in `RESULTS.md`; end of the "34 %" argument |

### Later (quarter)
- Cross-layer pipelining (double-buffered dense weights + async `io_uring` fetch of `l+1`) — target +10–20 %.
- FP32 DeltaNet state as an option (`--dn-state fp32`, +60 MiB) with K1/K3 measured.
- `lm_head` sieve guard: every N tokens compute the full head, compare with the sieve, auto-fallback.
- Release binaries (tar/AppImage) and `--verify-cache` at startup.

### Won't do (deliberately)
- A second model / an abstraction over arbitrary geometries.
- HTTP server, queues, multi-tenancy.
- Multi-session prefix caching.

## 8. Risk register (audit summary)

| Risk | Impact | Mitigation | Status |
|---|---|---|---|
| Five unmeasured approximations | a product with no fidelity guarantee | DEE-101 (+ optionally FP32 state) | **open, blocking** |
| Single hard-coded geometry | no market beyond one model | accepted as a non-goal | closed |
| No cache checksums | silent weight corruption = fluent wrong text | DEE-106 | open |
| Memory pressure (5.56 GiB anon, no `mlock`) | 10× slowdown, OOM | DEE-107 | open |
| Inconsistent documentation | loss of reader trust | DEE-104 (done) | closed |
| Bus factor of one (227 KB header, 5 days of commits) | the project dies with its author | split translation units + CI (DEE-108) | open |

## 9. Working agreements

1. **One number, one source.** Every figure in the README must exist in `RESULTS.md` with a status and a reproduction command. Nothing enters the README without an entry there.
2. **No hot-path change without an equivalence test.** DEE-105 only lands with a bit-exact test.
3. **Green `ctest` before committing** (5 original tests + the new numeric one + the harness `--self-test`).
4. **Measure on a quiet machine or not at all.** A browser in the background means the result goes in the bin (README §Benchmarking).
5. **Experimental flags are labelled as such.** `--engram-prune`, `--teal`, `--igpu-decode` are experiments, not product features.
