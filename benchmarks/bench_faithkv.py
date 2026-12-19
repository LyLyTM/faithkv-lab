"""Benchmark tables for faithkv-lab. Run: python3 benchmarks/bench_faithkv.py

Defaults: d=24, donor_dim=16, history N=256 noise tokens + 1 needle,
calibration 4000 tokens (1% needles), ridge lam=0.3, prior skew 0.55
(prior max ~0.43).  Every cell averages 4 world seeds x 150 episodes
unless noted.  Metrics: acc = answer accuracy, flip = output follows a
counterfactual donor needle swap, delta = accuracy drop after the swap
(0 for a content-insensitive soft prompt), mass = attention on needle.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from faithkv_lab.core import (
    World, evaluate, evaluate_two_hop, exhaustive_subset, fit_translator,
    translator_mse, upload_bytes,
)

SEEDS = range(4)
EP = 150


def avg(fn):
    rs = [fn(World(seed=s)) for s in SEEDS]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}


def row(label, r, extra=""):
    print(f"  {label:<28s} acc {r['acc']:.3f}  flip {r['flip']:.3f}  "
          f"delta {r['delta']:.3f}  mass {r['mass']:.3f}{extra}")


def main():
    t0 = time.time()

    print("== 1. Translators (full upload, N=256) ==")
    row("native edge KV", avg(lambda w: evaluate(w, None, EP)))
    for mode in ("direct", "softprompt", "ridge", "ridge_norm", "anchored",
                 "contrastive", "contrastive_norm", "oracle"):
        r = avg(lambda w, m=mode: evaluate(w, fit_translator(w, m), EP))
        mse = avg(lambda w, m=mode: translator_mse(w, fit_translator(w, m)))
        row(mode, r, f"  mse noise {mse['noise']:.3f} needle {mse['needle']:.3f}")

    print("== 2. Ridge lambda: shrinkage is the collapse knob ==")
    for lam in (0.001, 0.01, 0.1, 0.3, 1.0, 3.0):
        row(f"ridge lam={lam}",
            avg(lambda w, l=lam: evaluate(w, fit_translator(w, "ridge", lam=l), EP)))
    for lam in (0.001, 0.1, 0.3, 1.0):
        row(f"contrastive lam={lam}",
            avg(lambda w, l=lam: evaluate(w, fit_translator(w, "contrastive", lam=l), EP)))

    print("== 3. Contrastive weight (rare-token upweighting) ==")
    for c in (0, 3, 10, 30, 100, 300):
        row(f"contrast_w={c}",
            avg(lambda w, c=c: evaluate(w, fit_translator(w, "contrastive", contrast_w=c), EP)))

    print("== 4. Needle fraction in calibration (ridge) ==")
    for f in (0.0, 0.01, 0.05, 0.2, 0.5):
        row(f"needle_frac={f}",
            avg(lambda w, f=f: evaluate(w, fit_translator(w, "ridge", needle_frac=f), EP)))

    print("== 5. Donor bottleneck dim (contrastive) ==")
    for m in (8, 12, 16, 20, 24, 32):
        row(f"donor_dim={m}", avg(lambda w, m=m: evaluate(
            World(seed=w.seed, donor_dim=m),
            fit_translator(World(seed=w.seed, donor_dim=m), "contrastive"), EP)))

    print("== 6. Calibration size (contrastive) ==")
    for n in (256, 1024, 4000, 16000):
        row(f"n_cal={n}",
            avg(lambda w, n=n: evaluate(w, fit_translator(w, "contrastive", n_cal=n), EP)))

    print("== 7. Calibration topic shift (contrastive) ==")
    for s in (0.0, 0.5, 1.0, 2.0):
        row(f"shift={s}",
            avg(lambda w, s=s: evaluate(w, fit_translator(w, "contrastive", cal_topic_shift=s), EP)))

    print("== 8. Sparse upload m of 256, residual selection (contrastive) ==")
    for m in (4, 8, 16, 32, 64, 128, 256):
        r = avg(lambda w, m=m: evaluate(w, fit_translator(w, "contrastive"), EP,
                                        upload_m=m, strategy="residual"))
        row(f"m={m}", r, f"  kept {r['kept']:.3f}  bytes@4bit {upload_bytes(m, 16, 4):.0f}")

    print("== 9. Selection strategy at m=16 (contrastive) ==")
    for strat in ("random", "recent", "norm", "novelty", "query",
                  "residual", "oracle"):
        r = avg(lambda w, s=strat: evaluate(w, fit_translator(w, "contrastive"),
                                            EP, upload_m=16, strategy=s))
        row(strat, r, f"  kept {r['kept']:.3f}")

    print("== 10. Low-bit upload at m=32 residual (contrastive) ==")
    for b in (1, 2, 3, 4, 8, None):
        r = avg(lambda w, b=b: evaluate(w, fit_translator(w, "contrastive"), EP,
                                        upload_m=32, strategy="residual", bits=b))
        row(f"bits={b}", r, f"  bytes {upload_bytes(32, 16, b or 32):.0f}")

    print("== 11. Equal-byte Pareto: tokens vs bits (256 bytes) ==")
    for m, b in ((64, 1), (32, 2), (16, 4), (8, 8), (4, 16)):
        r = avg(lambda w, m=m, b=b: evaluate(w, fit_translator(w, "contrastive"),
                                             EP, upload_m=m,
                                             strategy="residual", bits=b))
        row(f"m={m} bits={b}", r, f"  bytes {upload_bytes(m, 16, b):.0f}")

    print("== 12. Prior strength: accuracy lies, delta does not ==")
    for ps in (0.0, 0.5, 1.0, 2.0, 4.0):
        row(f"ridge prior={ps}",
            avg(lambda w, p=ps: evaluate(w, fit_translator(w, "ridge"), EP,
                                         prior_strength=p)))
        row(f"contrastive prior={ps}",
            avg(lambda w, p=ps: evaluate(w, fit_translator(w, "contrastive"), EP,
                                         prior_strength=p)))

    print("== 13. History length N (contrastive, full upload) ==")
    for n in (32, 64, 128, 256, 512, 1024):
        row(f"N={n}",
            avg(lambda w, n=n: evaluate(w, fit_translator(w, "contrastive"), EP,
                                        n_tokens=n)))

    print("== 14. Quiet needle, residual m=16 (contrastive) ==")
    for q in (0.0, 0.3, 0.6, 0.8):
        r = avg(lambda w, q=q: evaluate(w, fit_translator(w, "contrastive"), EP,
                                        upload_m=16, strategy="residual",
                                        quiet=q))
        row(f"quiet={q}", r, f"  kept {r['kept']:.3f}")

    print("== 15. Two-hop retrieval + exhaustive subset oracle ==")
    for name, fn in (("native", lambda w: evaluate_two_hop(w, None, EP)),
                     ("ridge", lambda w: evaluate_two_hop(
                         w, fit_translator(w, "ridge"), EP)),
                     ("contrastive", lambda w: evaluate_two_hop(
                         w, fit_translator(w, "contrastive"), EP))):
        r = avg(fn)
        print(f"  two-hop {name:<14s} acc {r['acc']:.3f}  flip {r['flip']:.3f}"
              f"  hop1 {r['hop1']:.3f}")
    r = avg(lambda w: exhaustive_subset(w, episodes=40))
    print(f"  exhaustive subset (N=18,m=4,native) acc {r['exhaustive']:.3f}"
          f"  residual-greedy {r['greedy']:.3f}")

    print(f"\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
