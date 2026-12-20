#!/usr/bin/env python3
"""Quality gate for dynamic-engram-engine (PM ticket DEE-101).

WHY: the engine stacks five approximations (2-3 bit weights, FP16 DeltaNet state,
INT8 KV, 1-bit lm_head sieve, task-specific Engram deltas) and none of them is
measured. Without this tool "runs" and "is correct" are indistinguishable.

WHAT IT COMPARES: two token-by-token logit dumps of the SAME prompt and the SAME
sampling settings (temperature 0), produced by two engines - the reference
(llama.cpp + the same GGUF) and the engine under test.

INPUT FORMAT (JSONL, one record per generated position, ascending "pos"):
    {"pos": 0, "topk": [[id, logit], ...], "next_id": 1234}
  * "topk"    - at least --topn entries, sorted descending by logit, as the engine
                reports them (the engine's own --dump-top-k output can be mapped
                into this shape; see README "Quality gate").
  * "next_id" - optional: the token the reference engine actually produced at that
                position. When present in BOTH files a perplexity ratio is reported.

METRICS
  top1_agree   fraction of positions where argmax matches the reference. Primary KPI.
  top20_overlap mean |A n B| / k over the top-k sets. Catches "same answer, wrong tail".
  kl_topk      mean KL(P_ref || P_test) restricted to the union of both top-k sets,
               both sides renormalised. This is a LOWER BOUND on the true KL over the
               full vocabulary - good for tracking regressions, not for publishing.
  dlogit       mean |logit_ref - logit_test| over shared top-k ids (scale sanity).

EXIT CODE: 0 if all thresholds pass, 1 otherwise (usable as a CI gate).

USAGE
    python3 tools/quality_eval.py --emit-demo /tmp/demo        # synthetic pair + compare
    python3 tools/quality_eval.py --self-test                  # validate the maths
    python3 tools/quality_eval.py --compare ref.jsonl test.jsonl \
        --min-top1 0.95 --max-kl 0.05 --max-dlogit 0.5
"""

import argparse
import json
import math
import random
import sys


# ----------------------------------------------------------------------------- helpers

def load_dump(path, topn):
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: not JSON ({exc})")
            topk = obj.get("topk") or []
            if len(topk) < topn:
                raise SystemExit(f"{path}:{line_no}: need at least {topn} topk entries, got {len(topk)}")
            pairs = [(int(t), float(l)) for t, l in topk[:topn]]
            recs.append({"pos": int(obj.get("pos", len(recs))), "topk": pairs,
                         "next_id": obj.get("next_id")})
    if not recs:
        raise SystemExit(f"{path}: empty dump")
    recs.sort(key=lambda r: r["pos"])
    return recs


def softmax_from_logits(pairs):
    """Softmax over an explicit id->logit mapping (log-sum-exp stabilised)."""
    m = max(l for _, l in pairs)
    exps = {t: math.exp(l - m) for t, l in pairs}
    z = sum(exps.values())
    return {t: v / z for t, v in exps.items()}


def kl_topk(ref_pairs, test_pairs):
    """KL(ref || test) on the union of both supports; both renormalised.

    Lower bound on full-vocabulary KL: any probability mass that one engine puts on a
    token outside the union is invisible here. That is exactly why top1_agree and the
    perplexity ratio are reported alongside.
    """
    ref = softmax_from_logits(ref_pairs)
    test = softmax_from_logits(test_pairs)
    union = set(ref) | set(test)
    ref_u = {t: ref.get(t, 0.0) for t in union}
    test_u = {t: test.get(t, 0.0) for t in union}
    zr = sum(ref_u.values())
    zt = sum(test_u.values())
    if zr <= 0.0 or zt <= 0.0:
        return float("nan")
    kl = 0.0
    for t in union:
        p = ref_u[t] / zr
        q = test_u[t] / zt
        if p > 0.0:
            kl += p * math.log(p / max(q, 1e-12))
    return kl


def compare(ref, test, topn=20):
    ref = sorted(ref, key=lambda r: r["pos"])
    test = sorted(test, key=lambda r: r["pos"])
    if [r["pos"] for r in ref] != [t["pos"] for t in test]:
        raise SystemExit("position sets differ between the two dumps (same prompt/length required)")
    if len(ref) != len(test):
        raise SystemExit(f"dump length mismatch: ref={len(ref)} test={len(test)} (same prompt, same length required)")
    n = len(ref)
    top1 = top20 = dlogit = kl = 0.0
    ppl_ref = ppl_test = 0.0
    ppl_n = 0
    for r, t in zip(ref, test):
        rk = r["topk"][:topn]
        tk = t["topk"][:topn]
        top1 += 1.0 if rk[0][0] == tk[0][0] else 0.0
        ids_r = {i for i, _ in rk}
        ids_t = {i for i, _ in tk}
        top20 += len(ids_r & ids_t) / float(topn)
        kl += kl_topk(rk, tk)
        shared = ids_r & ids_t
        if shared:
            lr = dict(rk)
            lt = dict(tk)
            dlogit += sum(abs(lr[i] - lt[i]) for i in shared) / float(len(shared))
        # perplexity, only when both sides recorded the produced token
        if r["next_id"] is not None and t["next_id"] is not None and r["next_id"] == t["next_id"]:
            lp_ref = logprob_of(rk, r["next_id"])
            lp_test = logprob_of(tk, t["next_id"])
            if lp_ref is not None and lp_test is not None:
                ppl_ref -= lp_ref
                ppl_test -= lp_test
                ppl_n += 1
    out = {
        "positions": n,
        "top1_agree": top1 / n,
        "top20_overlap": top20 / n,
        "kl_topk": kl / n,
        "dlogit": dlogit / n,
    }
    if ppl_n:
        out["tokens_measured"] = ppl_n
        out["ppl_ref"] = math.exp(ppl_ref / ppl_n)
        out["ppl_test"] = math.exp(ppl_test / ppl_n)
        out["ppl_ratio"] = out["ppl_test"] / out["ppl_ref"]
    return out


def logprob_of(pairs, token_id):
    probs = softmax_from_logits(pairs)
    p = probs.get(token_id)
    if p is None or p <= 0.0:
        return None  # outside top-k: not measurable from a top-k dump
    return math.log(p)


def report(m, thresholds):
    print(f"  positions        : {m['positions']}")
    print(f"  top-1 agreement  : {m['top1_agree']*100:6.2f} %   (min {thresholds['min_top1']*100:.1f} %)")
    print(f"  top-20 overlap   : {m['top20_overlap']*100:6.2f} %")
    print(f"  KL(ref||test)    : {m['kl_topk']:8.5f}    (max {thresholds['max_kl']:.4f}, lower bound)")
    print(f"  mean |dlogit|    : {m['dlogit']:8.4f}    (max {thresholds['max_dlogit']:.2f})")
    if "ppl_ratio" in m:
        print(f"  ppl ref/test     : {m['ppl_ref']:8.3f} / {m['ppl_test']:8.3f}  "
              f"(ratio {m['ppl_ratio']:.4f}, {m['tokens_measured']} tok)")
    else:
        print("  ppl              : not measurable (dump has no shared next_id)")
    fails = []
    if m["top1_agree"] < thresholds["min_top1"]:
        fails.append("top1_agree")
    if not (m["kl_topk"] <= thresholds["max_kl"]):
        fails.append("kl_topk")
    if m["dlogit"] > thresholds["max_dlogit"]:
        fails.append("dlogit")
    return fails


# ----------------------------------------------------------------------------- synthetic data

def synth_dump(n_positions, vocab, jitter=0.0, seed=11, topn=20, with_next=True):
    """Logits from a seeded random model, optionally jittered per token id.

    jitter=0.0 reproduces the reference bit-for-bit. A small jitter (0.2-1.0) keeps the
    distributions close while letting the argmax flip on positions whose top-2 gap is
    smaller than the jitter - which is exactly the regime a 2-3 bit re-quantisation puts
    you in. Scaling all logits (the naive "perturbation") would never flip the argmax and
    therefore cannot exercise the KPI.
    """
    rng = random.Random(seed)
    jrng = random.Random(seed * 7919 + 13)
    base = [rng.gauss(0.0, 3.0) for _ in range(vocab)]
    recs = []
    for pos in range(n_positions):
        shift = pos * 0.37
        logits = [base[i] + 2.0 * math.sin(i * 0.01 + shift) for i in range(vocab)]
        if jitter > 0.0:
            logits = [l + jrng.gauss(0.0, jitter) for l in logits]
        ids = sorted(range(vocab), key=lambda i: -logits[i])[:topn]
        recs.append({
            "pos": pos,
            "topk": [[i, logits[i]] for i in ids],
            "next_id": ids[0] if with_next else None,
        })
    return recs


def cmd_emit_demo(out_prefix, n=64):
    ref = synth_dump(n, 1024, jitter=0.0, seed=11)
    test_same = synth_dump(n, 1024, jitter=0.0, seed=11)
    test_pert = synth_dump(n, 1024, jitter=0.45, seed=11)
    for name, recs in (("ref", ref), ("test_identical", test_same), ("test_perturbed", test_pert)):
        path = f"{out_prefix}.{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"  wrote {path}")
    return ref, test_same, test_pert


# ----------------------------------------------------------------------------- self test

def cmd_self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")
        ok = ok and cond

    # KL basics: identical support, then a genuinely asymmetric pair.
    p = [(1, 2.0), (2, 1.0), (3, 0.0)]
    check("KL(P||P) == 0", abs(kl_topk(p, p)) < 1e-12, f"{kl_topk(p,p):.2e}")
    a = [(1, 3.0), (2, 3.0)]
    b = [(1, 3.0), (2, 2.0), (3, 2.0)]
    check("KL(a||b) > 0 and KL(b||a) > 0", kl_topk(a, b) > 0 and kl_topk(b, a) > 0,
          f"{kl_topk(a,b):.4f} / {kl_topk(b,a):.4f}")
    check("KL is asymmetric", abs(kl_topk(a, b) - kl_topk(b, a)) > 1e-6,
          f"delta {abs(kl_topk(a,b)-kl_topk(b,a)):.4f}")

    ref = synth_dump(64, 512, jitter=0.0, seed=3)
    same = synth_dump(64, 512, jitter=0.0, seed=3)
    pert = synth_dump(64, 512, jitter=0.5, seed=3)
    m_same = compare(ref, same)
    m_pert = compare(ref, pert)
    check("identical dumps -> top1 100%", abs(m_same["top1_agree"] - 1.0) < 1e-12)
    check("identical dumps -> KL 0", m_same["kl_topk"] < 1e-12, f"{m_same['kl_topk']:.2e}")
    check("jittered dumps -> top1 drops", m_pert["top1_agree"] < 1.0,
          f"{m_pert['top1_agree']*100:.1f} %")
    check("jittered dumps -> KL grows", m_pert["kl_topk"] > m_same["kl_topk"],
          f"{m_pert['kl_topk']:.5f}")
    check("ppl computed when next_id present", "ppl_ratio" in m_same and abs(m_same["ppl_ratio"] - 1.0) < 1e-9)

    # Record order / position matching must not matter (dumps get produced in chunks).
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        pa = os.path.join(td, "a.jsonl")
        pb = os.path.join(td, "b.jsonl")
        with open(pa, "w", encoding="utf-8") as f:
            for r in ref:
                f.write(json.dumps(r) + "\n")
        with open(pb, "w", encoding="utf-8") as f:
            for r in reversed(ref):
                f.write(json.dumps(r) + "\n")
        ra, rb = load_dump(pa, 20), load_dump(pb, 20)
        m_order = compare(ra, rb)
        check("reversed file order still matches", abs(m_order["top1_agree"] - 1.0) < 1e-12)

    thr = {"min_top1": 0.95, "max_kl": 0.05, "max_dlogit": 0.5}
    check("gate passes on identical dumps", report(m_same, thr) == [])
    check("gate fails on jittered dumps", report(m_pert, thr) != [])

    print("[quality-eval] SELF-TEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Quality gate: compare two token-level logit dumps.")
    ap.add_argument("--compare", nargs=2, metavar=("REF", "TEST"))
    ap.add_argument("--emit-demo")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--min-top1", type=float, default=0.95)
    ap.add_argument("--max-kl", type=float, default=0.05)
    ap.add_argument("--max-dlogit", type=float, default=0.5)
    args = ap.parse_args()

    if args.self_test:
        return cmd_self_test()
    if args.emit_demo:
        ref, same, pert = cmd_emit_demo(args.emit_demo)
        thr = {"min_top1": args.min_top1, "max_kl": args.max_kl, "max_dlogit": args.max_dlogit}
        print("\n[identical]")
        fails_a = report(compare(ref, same, args.topn), thr)
        print("\n[perturbed]")
        fails_b = report(compare(ref, pert, args.topn), thr)
        print(f"\nidentical -> {'PASS' if not fails_a else 'FAIL ' + ','.join(fails_a)}")
        print(f"perturbed -> {'PASS (unexpected)' if not fails_b else 'FAIL as expected: ' + ','.join(fails_b)}")
        return 0
    if args.compare:
        ref = load_dump(args.compare[0], args.topn)
        test = load_dump(args.compare[1], args.topn)
        thr = {"min_top1": args.min_top1, "max_kl": args.max_kl, "max_dlogit": args.max_dlogit}
        fails = report(compare(ref, test, args.topn), thr)
        if fails:
            print(f"\nRESULT: FAIL ({', '.join(fails)})")
            return 1
        print("\nRESULT: PASS")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
