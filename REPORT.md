# Energy Cost of One Task, Three Ways: Sentiment Classification

Narrative write-up. The complete measured data lives in [RESULTS.md](RESULTS.md);
this document explains what the experiment is, what changed, and what not to
claim from it.

## Why this task

Sentiment classification of short product reviews *looks* impossible for
traditional GPU programming: it's lexical, branchy, and full of irregular
special cases (negation, sarcasm, intensifiers) — nothing like the dense
regular arithmetic CUDA kernels want. Yet it runs in all three regimes: a
hand-written CPU rule engine (VADER), a small learned model on GPU
(DistilBERT), and a prompted LLM. That makes it a lens for comparing what each
paradigm costs for the same unit of work.

## Headline

All three regimes run, all power is measured, and both processors are counted
in every row.

| Approach | Throughput | GPU + CPU power | Energy/item | Accuracy @300 |
|---|---|---|---|---|
| CPU rules (VADER, 1 core) | 25,156 items/s | 0 + 9.5 W | 0.374 mJ | 88.0% |
| GPU+ML (DistilBERT fp16) | 3,555 items/s | 27.0 + 11.9 W | 10.96 mJ | 92.7% |
| GPU+LLM (llama3.2:3b, seq) | 2.23 items/s | 8.1 + 22.0 W | 13.460 J | 97.0% |
| GPU+LLM (llama3.2:3b, conc. 4) | 6.65 items/s | 19.7 + 43.4 W | 9.486 J | 97.0% |
| GPU+LLM (llama3.1:8b, seq) | 0.84 items/s | 2.9 + 28.5 W | 37.521 J | 100.0% |
| GPU+LLM (llama3.1:8b, conc. 4) | 1.11 items/s | 1.8 + 41.2 W | 38.691 J | 100.0% |

Going from 3B to 8B costs **2.8× the energy per item** and buys the last 3
accuracy points — but on a 4 GB card it also pushes 58% of the model onto the
CPU, so that multiplier is about this hardware, not parameter count alone.

Hardware: Intel i5-13420H and NVIDIA GeForce RTX 2050 laptop, 4 GB, driver
566.36. Ollama llama3.2:3b (Q4_K_M).

**The middle row is the interesting one.** DistilBERT buys +4.7 accuracy points
over the lexicon for 29× the energy, then the LLM buys +4.3 points more for
another 1,228×. Framing this as "CPU vs LLM" skips the option that is actually
competitive.

## Four corrections to earlier drafts

**1. The GPU+ML row had never been run.** It is now the most useful row in the
table. Getting it required installing torch — no dependency was present on this
machine at all.

**2. The CPU row's power was never measured.** `--watts 6.0` was an argparse
default, justified in the docstring as "one busy core of a modern server CPU"
on a machine that is a mobile i5. Windows exposes Intel RAPL through the
`Energy Meter` PDH counter set, readable with `typeperf` and no kernel driver,
so this was always measurable — nobody had written the code. Measured
attributable power is **9.5 W**, not 6 W.

**3. The GPU rows ignored CPU power entirely.** A GPU workload is never only a
GPU workload: something tokenizes, drives the driver, and for the LLM runs HTTP
clients and the server's scheduling and sampling loops. Counting both
processors raised DistilBERT by 9% and the LLM by **152%**.

**4. The earlier 300 W figure.** An older run printed
`energy: 97220.9607 mJ/item` because the script fell back to a hardcoded
`--watts 300` while the PowerShell wrapper separately measured ~10 W. Every
script now samples power throughout the run and refuses to report energy with
no measurement.

Corrections 2 and 3 pull in opposite directions, which is worth noting: on the
old assumed 6 W with GPU-only accounting the CPU-to-LLM ratio computed to
22,973×; measuring the CPU alone dropped it to 13,913×; counting CPU in the GPU
rows raised it to **35,941×**. Each correction moved the headline by more than
50%, in both directions. That is the argument for measuring rather than
estimating.

## The LLM row is VRAM-limited

`ollama ps` reports:

```
llama3.2:3b   2.9 GB   20%/80% CPU/GPU   4096 context
```

A 3B model at Q4_K_M needs ~2.9 GB and the card has 4 GB, so Ollama keeps a
fifth of the layers on the CPU. That is why the LLM's CPU draw (22.0 W) is
nearly three times its GPU draw (8.1 W). **This is not a clean GPU
measurement.** On a card that holds the model outright, expect the CPU share
and the energy per item to fall substantially. Anyone reproducing this on a
larger GPU should check `ollama ps` first.

## Batching is a real slice of the story

| Concurrency | Throughput | Energy/item |
|---|---|---|
| 1 | 2.23 items/s | 13.460 J |
| 4 | 6.65 items/s | 9.486 J |

Concurrency 4 gives 2.98× throughput and 30% less energy per item, then
flattens — Ollama's default `OLLAMA_NUM_PARALLEL` is 4. Sequential requests
left both processors idling between items.

So part of "LLMs are expensive" is really "unbatched serving on an undersized
card is expensive." Not all of it: even batched, the LLM is 25,330× the CPU
energy.

## Caveats that belong in any post

**Idle subtraction is a choice worth stating.** Attributable power (idle
subtracted from both counters) gives 35,941× for CPU→LLM; raw total draw with
idle included gives 17,694×. A 2× swing from accounting alone. Attributable is
the fairer workload comparison; total draw better predicts a bill.

**Nothing here is whole-system.** Both bases exclude PSU losses, RAM, storage
and display. A wall plug meter remains the only honest total.

**The idle baseline is noisy.** Repeated CPU runs measured 10.6, 9.7 and 9.5 W
attributable — a small difference between two large numbers. Treat as ~10 W ± 1.

**The corpus is synthetic and template-generated**, which flatters VADER. Real
reviews carry sarcasm, typos, and mixed sentiment; expect VADER in the 65–75%
range on real data, which would *widen* the accuracy gaps.

**LLM accuracy varies run to run.** Two sequential n=300 runs at
`temperature 0` gave 98.3% and 97.0%.

**This is one laptop.** An RTX 2050 is not a datacenter GPU and llama3.2:3b is
not a frontier model. The shape of the result travels; the magnitudes do not.

## What earlier drafts got wrong

**T4 and A100 rows.** Two cited GPU-ML throughput figures (T4 1,581 inf/s,
A100 11,963 inf/s, from commercial GPU-comparison blogs) were removed. A
roofline check — forward pass ≈ 2 × params × tokens — put the A100 figure at
**108% of theoretical FP16 peak** for BERT-base, i.e. physically impossible.
The sources also said "BERT-class," conflating BERT-base with DistilBERT,
models that differ ~2× in cost. Neither card was ever part of this experiment.
Now that DistilBERT has actually been run, cite this repo's own measurement;
for a datacenter baseline use
[MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/), not
a comparison blog.

**The "~112 J for a self-hosted 8B, batched" row.** Never measured, and traced
to source: it is exactly the output of `gpu_llm_sentiment.py --estimate-only`,
which multiplies ~62 tokens/item by the published 1.8 J/token constant to get
111.6 J. That code path prints `[MODELED]` for this reason. Measured batched
llama3.2:3b is 9.486 J/item — 12× lower, because the published constant
describes datacenter frontier models, not a 3B quantized model on a laptop.

**The "frontier API query" row** (1,080–3,600 J, ~4.5M–15M× vs CPU) was the
most serious problem. That range is the arXiv paper's 0.3–1 Wh for a *whole
frontier chat query* — a long generation over a long context. This
experiment's unit of work is a two-token POSITIVE/NEGATIVE answer. Putting them
in one column implies a like-for-like comparison and inflates the ratio by
orders of magnitude. If the frontier point is worth making, give it its own
units: one frontier chat query costs 0.3–1 Wh, roughly what this laptop spends
classifying 300–1,000 reviews with the local model.

## Reproducing

See [RESULTS.md](RESULTS.md#reproducing) for the full dependency install and
the three commands, including the `HF_HUB_DISABLE_XET` and Ollama-VRAM gotchas.

## Sources

- [How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference (arXiv 2505.09598)](https://arxiv.org/pdf/2505.09598) — per-query 0.3–1 Wh for frontier models
- [Energy use of AI inference, efficiency pathways, and test-time scaling (Joule)](https://www.cell.com/joule/fulltext/S2542-4351(26)00114-5) — 0.0001–0.002 Wh/output token, mid ≈1.8 J/token
