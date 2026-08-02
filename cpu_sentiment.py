"""Approach 1: CPU-only rule-based sentiment (VADER lexicon engine).

No learning, no GPU: a hand-built lexicon + heuristic rules for negation,
intensifiers, punctuation, caps. Runs single-threaded here; scales
linearly with cores.

Power is MEASURED from the Intel RAPL package counter, which Windows exposes
through the "Energy Meter" PDH counter set (no kernel driver needed). Because
RAPL reports whole-package power for all 8 cores while this benchmark uses
one, an idle baseline is sampled first and the reported figure is the delta
over idle -- the power actually attributable to the work.

--watts is a fallback only, used when no RAPL counter is available.

Usage: python3 cpu_sentiment.py [--n 1000000] [--watts 6.0]

NOTE: typeperf samples at 1 Hz, so use --n large enough that the run lasts
tens of seconds or the average is meaningless.
"""

import argparse
import time

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import (CpuPowerSampler, PowerSampler, make_corpus,
                    measure_idle_baselines, report_system)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000000)
    ap.add_argument("--watts", type=float, default=None,
                    help="fallback only, used if RAPL is unavailable")
    ap.add_argument("--idle-seconds", type=float, default=6.0,
                    help="idle baseline window before the run")
    args = ap.parse_args()

    texts, labels = make_corpus(args.n)
    an = SentimentIntensityAnalyzer()

    # warmup
    for t in texts[:100]:
        an.polarity_scores(t)

    print(f"Sampling idle baseline for {args.idle_seconds:.0f}s...")
    cpu_idle, gpu_idle = measure_idle_baselines(args.idle_seconds)

    # The GPU is sampled here too even though this run never touches it: it
    # should come out at ~0 W attributable, which is the check that the
    # idle-subtraction is doing what it claims.
    cpu_sampler, gpu_sampler = CpuPowerSampler(), PowerSampler()
    cpu_sampler.start()
    gpu_sampler.start()
    t0 = time.perf_counter()
    correct = 0
    for text, label in zip(texts, labels):
        pred = 1 if an.polarity_scores(text)["compound"] >= 0 else 0
        correct += (pred == label)
    dt = time.perf_counter() - t0
    cpu_sampler.stop()
    gpu_sampler.stop()

    return report_system("CPU-only (VADER rules)", args.n, dt, correct,
                         cpu_stats=cpu_sampler.stats, cpu_idle=cpu_idle,
                         gpu_stats=gpu_sampler.stats, gpu_idle=gpu_idle)


if __name__ == "__main__":
    main()
