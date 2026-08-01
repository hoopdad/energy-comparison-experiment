"""Approach 2: GPU + "classic" ML -- DistilBERT fine-tuned for SST-2.

Requires: pip install torch transformers  (and a CUDA GPU).
Measures throughput at a given batch size; reads real GPU power via NVML
if pynvml is installed, else uses --watts (default 70 W = T4 TDP).

Usage: python3 gpu_ml_sentiment.py [--n 10000] [--batch 128] [--watts 70]
"""

import argparse
import time

from common import make_corpus, report


def gpu_power_watts():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--watts", type=float, default=70.0)
    args = ap.parse_args()

    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = "distilbert-base-uncased-finetuned-sst-2-english"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.to(device).eval().half() if device == "cuda" else model.eval()

    texts, labels = make_corpus(args.n)

    # warmup
    with torch.no_grad():
        b = tok(texts[:args.batch], padding=True, truncation=True,
                max_length=128, return_tensors="pt").to(device)
        model(**b)

    t0 = time.perf_counter()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(texts), args.batch):
            chunk = texts[i:i + args.batch]
            b = tok(chunk, padding=True, truncation=True, max_length=128,
                    return_tensors="pt").to(device)
            preds = model(**b).logits.argmax(-1).tolist()
            correct += sum(p == l for p, l in
                           zip(preds, labels[i:i + args.batch]))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    watts = gpu_power_watts() or args.watts
    report(f"GPU+ML (DistilBERT, {device}, batch={args.batch})",
           args.n, dt, watts, correct)


if __name__ == "__main__":
    main()
