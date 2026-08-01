"""Shared helpers: synthetic review corpus + energy math.

Task: sentiment classification of short product reviews.
This is the "too fuzzy for CUDA" task: it's branchy, lexical, and
irregular -- nobody hand-writes a CUDA kernel for sarcasm -- yet it runs
fine as (1) a CPU rule engine, (2) a small ML model on GPU, and
(3) an LLM prompt on GPU.
"""

import random

POS = ["love", "excellent", "amazing", "works great", "highly recommend",
       "fantastic value", "exceeded expectations", "five stars", "superb",
       "delighted"]
NEG = ["hate", "terrible", "awful", "broke immediately", "waste of money",
       "very disappointed", "stopped working", "one star", "horrible",
       "returning it"]
FILLER = ["The packaging was standard.", "Shipping took a few days.",
          "I bought this last month.", "My spouse uses it daily.",
          "It sits on my desk.", "The color is as pictured."]

TEMPLATES = [
    "I {snt} this product. {fill} Overall it {snt2}.",
    "{fill} Honestly, {snt} -- {snt2}.",
    "After two weeks: {snt}. {fill}",
    "{fill} {fill} Verdict: {snt}, truly {snt2}.",
]


def make_corpus(n, seed=42):
    """Return (texts, labels) with labels 1=positive, 0=negative."""
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n):
        pos = rng.random() < 0.5
        bank = POS if pos else NEG
        t = rng.choice(TEMPLATES).format(
            snt=rng.choice(bank), snt2=rng.choice(bank),
            fill=rng.choice(FILLER))
        texts.append(t)
        labels.append(1 if pos else 0)
    return texts, labels


def joules_per_item(watts, items_per_sec):
    return watts / items_per_sec


def report(name, n, seconds, watts, correct=None):
    ips = n / seconds
    jpi = joules_per_item(watts, ips)
    print(f"\n=== {name} ===")
    print(f"items:            {n:,}")
    print(f"wall time:        {seconds:.3f} s")
    print(f"throughput:       {ips:,.1f} items/s")
    print(f"assumed power:    {watts:.1f} W")
    print(f"energy:           {jpi*1000:.4f} mJ/item  ({jpi:.6f} J/item)")
    print(f"per 1M items:     {jpi*1e6/3600:.3f} Wh")
    if correct is not None:
        print(f"accuracy:         {correct/n:.3f}")
    return jpi
