"""Approach 3: GPU + LLM -- classify each review with a prompted LLM.

Works against any OpenAI-compatible endpoint (Ollama, llama.cpp server,
vLLM, or a cloud API).

Power is SAMPLED THROUGHOUT the run (pynvml if present, else nvidia-smi
subprocess) and averaged. The previous version took a single instantaneous
reading and otherwise fell back to a hardcoded --watts 300, which on a
laptop GPU drawing ~10 W produced a headline figure ~30x too high. If no
sampling source is available the output is explicitly labelled ASSUMED.

Usage:
  python gpu_llm_sentiment.py --base-url http://127.0.0.1:11434/v1 \
      --model llama3.2:3b --n 300
  python gpu_llm_sentiment.py ... --concurrency 8   # batched serving
  python gpu_llm_sentiment.py --estimate-only --n 300
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import (CpuPowerSampler, PowerSampler, make_corpus,
                    measure_idle_baselines, report_system)

PROMPT = ("Classify the sentiment of this product review as exactly one "
          "word, POSITIVE or NEGATIVE.\n\nReview: {text}\n\nAnswer:")

EST_PROMPT_TOK = 60
EST_OUT_TOK = 2


def classify(base_url, model, text, timeout=120):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(text=text)}],
        "max_tokens": 4, "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)["choices"][0]["message"]["content"]
    return 1 if "POS" in out.upper() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel in-flight requests; 1 = sequential")
    ap.add_argument("--watts", type=float, default=None,
                    help="fallback only, used if power sampling unavailable")
    ap.add_argument("--idle-seconds", type=float, default=8.0,
                    help="idle baseline window before the run")
    ap.add_argument("--joules-per-token", type=float, default=1.8)
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()

    texts, labels = make_corpus(args.n)

    if args.estimate_only:
        tok = EST_PROMPT_TOK + EST_OUT_TOK
        jpi = tok * args.joules_per_token
        print("\n=== GPU+LLM (modeled, no server) ===")
        print(f"tokens/item:      ~{tok}")
        print(f"J/token:          {args.joules_per_token} (published)")
        print(f"energy:           {jpi:.1f} J/item   [MODELED]")
        print(f"per 1M items:     {jpi*1e6/3.6e6:.1f} kWh")
        return

    print(f"Sampling idle baseline for {args.idle_seconds:.0f}s...")
    cpu_idle, gpu_idle = measure_idle_baselines(args.idle_seconds)

    # The CPU side is not incidental here: it runs the HTTP clients, and
    # Ollama's own server work (tokenizing, sampling, scheduling) lands on it
    # too. GPU board power alone would undercount this row badly.
    cpu_sampler, gpu_sampler = CpuPowerSampler(), PowerSampler()
    cpu_sampler.start()
    gpu_sampler.start()
    t0 = time.perf_counter()
    if args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            preds = list(ex.map(
                lambda t: classify(args.base_url, args.model, t), texts))
    else:
        preds = [classify(args.base_url, args.model, t) for t in texts]
    dt = time.perf_counter() - t0
    cpu_sampler.stop()
    gpu_sampler.stop()

    correct = sum(p == l for p, l in zip(preds, labels))
    report_system(f"GPU+LLM ({args.model}, concurrency={args.concurrency})",
                  args.n, dt, correct,
                  cpu_stats=cpu_sampler.stats, cpu_idle=cpu_idle,
                  gpu_stats=gpu_sampler.stats, gpu_idle=gpu_idle)


if __name__ == "__main__":
    main()
