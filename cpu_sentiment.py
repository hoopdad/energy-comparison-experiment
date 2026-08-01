"""Approach 1: CPU-only rule-based sentiment (VADER lexicon engine).

No learning, no GPU: a hand-built lexicon + heuristic rules for negation,
intensifiers, punctuation, caps. Runs single-threaded here; scales
linearly with cores.

Usage: python3 cpu_sentiment.py [--n 50000] [--watts 6.0]
--watts is the power attributed to the compute actually used
(one busy core of a modern server CPU ~ 4-8 W; default 6 W).
"""

import argparse
import time

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from common import make_corpus, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--watts", type=float, default=6.0)
    args = ap.parse_args()

    texts, labels = make_corpus(args.n)
    an = SentimentIntensityAnalyzer()

    # warmup
    for t in texts[:100]:
        an.polarity_scores(t)

    t0 = time.perf_counter()
    correct = 0
    for text, label in zip(texts, labels):
        pred = 1 if an.polarity_scores(text)["compound"] >= 0 else 0
        correct += (pred == label)
    dt = time.perf_counter() - t0

    report("CPU-only (VADER rules)", args.n, dt, args.watts, correct)


if __name__ == "__main__":
    main()
