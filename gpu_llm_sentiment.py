"""Approach 3: GPU + LLM -- classify each review with a prompted LLM.

Works against any OpenAI-compatible endpoint (llama.cpp server, vLLM,
Ollama, or a cloud API). Measures throughput; energy is real NVML power
if you host the model locally, else modeled from published J/token
figures via --joules-per-token.

Usage:
  python3 gpu_llm_sentiment.py --base-url http://localhost:8000/v1 \
      --model llama-3.1-8b-instruct [--n 200] [--watts 300]
  python3 gpu_llm_sentiment.py --estimate-only --n 200   # no server needed
"""

import argparse
import json
import time
import urllib.request

from common import make_corpus, report

PROMPT = ("Classify the sentiment of this product review as exactly one "
          "word, POSITIVE or NEGATIVE.\n\nReview: {text}\n\nAnswer:")

# ~4 chars/token heuristic for prompt; 1-3 output tokens
EST_PROMPT_TOK = 60
EST_OUT_TOK = 2


def classify(base_url, model, text, timeout=60):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user",
                      "content": PROMPT.format(text=text)}],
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
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="llama-3.1-8b-instruct")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--watts", type=float, default=300.0,
                    help="GPU board power while serving (NVML if local)")
    ap.add_argument("--joules-per-token", type=float, default=1.8,
                    help="published mid-range estimate for LLM inference")
    ap.add_argument("--estimate-only", action="store_true")
    args = ap.parse_args()

    texts, labels = make_corpus(args.n)

    if args.estimate_only:
        tok_per_item = EST_PROMPT_TOK + EST_OUT_TOK
        jpi = tok_per_item * args.joules_per_token
        print("\n=== GPU+LLM (modeled, no server) ===")
        print(f"tokens/item:      ~{tok_per_item}")
        print(f"J/token:          {args.joules_per_token}")
        print(f"energy:           {jpi:.1f} J/item")
        print(f"per 1M items:     {jpi*1e6/3.6e6:.1f} kWh")
        return

    t0 = time.perf_counter()
    correct = sum(classify(args.base_url, args.model, t) == l
                  for t, l in zip(texts, labels))
    dt = time.perf_counter() - t0

    report(f"GPU+LLM ({args.model})", args.n, dt, args.watts, correct)


if __name__ == "__main__":
    main()
