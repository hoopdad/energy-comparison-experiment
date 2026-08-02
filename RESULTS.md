# Results — Sentiment Classification, Three Compute Regimes

Every number here was produced by running the scripts on 2026-07-31. All power
is measured — no assumed constants — and **both processors are sampled during
every run**, so the GPU rows carry their CPU cost.

**Environment.** Intel i5-13420H (8 cores / 12 threads) · NVIDIA GeForce RTX
2050 laptop, 4 GB, driver 566.36 · Python 3.13.7 · torch 2.13.0+cu126 ·
transformers 5.14.1 · Ollama 0.32.5 with llama3.2:3b and llama3.1:8b (both
Q4_K_M).

Task: binary sentiment on short synthetic product reviews from
`common.make_corpus`, seed 42. The generator is sequential, so the first 300
items are identical across all three methods.

## How power is measured

| Regime | Source | Rate | Covers |
|---|---|---|---|
| CPU | Intel RAPL, `\Energy Meter(RAPL_Package0_PKG)\Power` via `typeperf` | 1 Hz | Whole package: 8 cores + uncore |
| GPU | NVML via `pynvml` | 5 Hz | Whole board |

Neither needs a kernel driver, admin rights, or a vendor tool.

Every run samples an idle baseline first and subtracts it from both counters,
so the machine's resting draw is not billed to whichever workload happened to
be running. The headline figures are this **attributable** basis. The raw
**total draw** (package + board, idle included) is also printed — see
[accounting](#the-accounting-choice-matters) for why the difference matters.

Sanity check: the CPU-only run measures **−0.1 W attributable on the GPU**,
which is what a correct subtraction should look like.

## Head-to-head — identical 300-item corpus

| Metric | CPU rules (VADER) | GPU+ML (DistilBERT) | GPU+LLM (llama3.2:3b) |
|---|---|---|---|
| Accuracy | 88.0% | 92.7% | **97.0%** |
| Throughput | **28,605 items/s** | 3,159 items/s | 2.23 items/s |
| Latency / item | 0.035 ms | 0.317 ms | 448 ms |

A 300-item run is far too short to sample power (DistilBERT finishes in 95 ms
and yields one sample), so energy comes from the long runs below.

## Full results — energy

Each method at the largest run that gives a trustworthy power average.

| Approach | n | Throughput | GPU power | CPU power | Total | Energy/item | Per 1M | Accuracy |
|---|---|---|---|---|---|---|---|---|
| CPU rules (VADER, 1 core) | 2,000,000 | 25,156 items/s | −0.1 W | **9.5 W** | 9.4 W | 0.374 mJ | 0.104 Wh | 90.3% |
| GPU+ML (DistilBERT fp16, batch 128) | 200,000 | 3,555 items/s | 27.0 W | **11.9 W** | 39.0 W | 10.96 mJ | 3.04 Wh | 94.8% |
| GPU+LLM (llama3.2:3b, sequential) | 300 | 2.23 items/s | 8.1 W | **22.0 W** | 30.1 W | 13.460 J | 3.739 kWh | 97.0% |
| GPU+LLM (llama3.2:3b, concurrency 4) | 300 | 6.65 items/s | 19.7 W | **43.4 W** | 63.1 W | 9.486 J | 2.635 kWh | 97.0% |
| GPU+LLM (llama3.1:8b, sequential) | 300 | 0.84 items/s | 2.9 W | **28.5 W** | 31.4 W | 37.521 J | 10.422 kWh | **100.0%** |
| GPU+LLM (llama3.1:8b, concurrency 4) | 300 | 1.11 items/s | 1.8 W | **41.2 W** | 43.0 W | 38.691 J | 10.747 kWh | **100.0%** |

All figures attributable (idle-subtracted). Sample counts: CPU run 78 CPU /
353 GPU · DistilBERT 55 CPU / 275 GPU · 3b seq 132/661 · 3b conc-4 44/221 ·
8b seq 355/1755 · 8b conc-4 267/1323.

### Ratios

| Comparison | Throughput | Energy/item |
|---|---|---|
| CPU vs GPU+ML | 7.1× faster | 29× cheaper |
| GPU+ML vs llama3.2:3b (seq) | 1,594× faster | 1,228× cheaper |
| CPU vs llama3.2:3b (seq) | 11,281× faster | ~36,000× cheaper |
| CPU vs llama3.2:3b (conc. 4) | 3,783× faster | ~25,000× cheaper |
| CPU vs llama3.1:8b (seq) | 30,069× faster | **~100,000× cheaper** |
| llama3.2:3b vs llama3.1:8b (seq) | 2.7× faster | **2.8× cheaper** |

## Does a bigger general model cost more? Yes — 2.8×

The hypothesis was that a more general-purpose model would cost more electricity
for the same classification. It does, and it also gets the task perfectly right.

| Model | Params | Accuracy @300 | Energy/item | vs the 3B |
|---|---|---|---|---|
| DistilBERT (specialized) | 66M | 92.7% | 10.96 mJ | 0.0008× |
| llama3.2:3b (general) | 3.2B | 97.0% | 13.460 J | 1× |
| llama3.1:8b (general) | 8.0B | **100.0%** | **37.521 J** | **2.8×** |

2.5× the parameters cost 2.8× the energy per review and bought the last 3
accuracy points. Against the specialized model the 8B is **3,424× more
expensive** for +7.3 points on this corpus.

### The important caveat: size is confounded with offload

On a 4 GB card, "bigger model" and "more CPU-resident" are the same thing here.
`ollama ps` during each run:

```
llama3.2:3b   2.9 GB   20%/80% CPU/GPU
llama3.1:8b   5.6 GB   58%/42% CPU/GPU
```

The 8B does not fit — 58% of it runs on the CPU. Look at where the power went:
its **GPU draw fell to 2.9 W** (from the 3B's 8.1 W) while its **CPU draw rose
to 28.5 W**. This is barely a GPU workload at all. On a card with enough VRAM
to hold the 8B outright, expect its energy per item to drop substantially — the
2.8× is a result about *this* hardware, not a clean parameter-count scaling law.

### Batching stops working when the model doesn't fit

This was the surprise. Concurrency 4 helped the 3B a lot and the 8B not at all:

| Model | Throughput gain | Energy change |
|---|---|---|
| llama3.2:3b | 2.98× | **−30%** (13.460 → 9.486 J) |
| llama3.1:8b | 1.33× | **+3%** (37.521 → 38.691 J) |

Batching pays when the GPU is idling between requests — the 3B's GPU dropped to
3.7 W in the gaps, and filling them cut energy per item. The 8B has no such
gaps: it is CPU-bound, the CPU is already saturated, and adding concurrency
just raises CPU draw (28.5 → 41.2 W) roughly in step with throughput. Net
energy per item got marginally *worse*.

The practical read: batching is not a general-purpose efficiency lever. It
recovers wasted GPU idle time, and if you are not wasting any, it does nothing.

## Counting the CPU changed the answer

The GPU rows were previously reported on GPU board power alone. That undercounts
every one of them, because something has to tokenize text, drive the driver,
and — for the LLM — run HTTP clients plus the server's scheduling and sampling
loops.

| Row | CPU share of total power | Energy/item, GPU-only | Energy/item, both | Change |
|---|---|---|---|---|
| GPU+ML (DistilBERT) | 31% | 10.03 mJ | 10.96 mJ | +9% |
| GPU+LLM (sequential) | **73%** | 5.348 J | 13.460 J | **+152%** |
| GPU+LLM (concurrency 4) | **69%** | 3.786 J | 9.486 J | **+151%** |

**The LLM row was the one being flattered**, and badly. Its CPU draw (22.0 W)
is nearly three times its GPU draw (8.1 W).

### Why: the model does not fit on the card

`ollama ps` reports the split directly:

```
llama3.2:3b   2.9 GB   20%/80% CPU/GPU   4096 context
```

llama3.2:3b at Q4_K_M needs ~2.9 GB and the RTX 2050 has 4 GB, which is not
enough headroom, so Ollama keeps a fifth of the layers on the CPU. **This row
is not a clean GPU measurement** — it is a partially CPU-resident model on a
VRAM-starved card. On a GPU that holds the model outright, expect the CPU share
to fall sharply and energy per item with it. Anyone reproducing this on a larger
card should check `ollama ps` before comparing.

## The accounting choice matters

Subtracting idle is a choice. The alternative — raw package-plus-board draw
with idle included — is closer to what a wall meter sees:

| Approach | Attributable | Total draw (idle included) |
|---|---|---|
| CPU rules (VADER) | 0.374 mJ | 1.285 mJ |
| GPU+ML (DistilBERT) | 10.96 mJ | 17.83 mJ |
| GPU+LLM (sequential) | 13.460 J | 22.737 J |
| CPU→LLM ratio | **35,941×** | **17,694×** |

A 2× swing from accounting alone. Attributable is the fairer comparison between
workloads; total draw is the better predictor of an electricity bill. Neither
includes PSU losses, RAM, storage, or display.

## Concurrency sweep (n=300)

| Model | Concurrency | Throughput | Latency/item | GPU + CPU | Energy/item |
|---|---|---|---|---|---|
| llama3.2:3b | 1 | 2.23 items/s | 448 ms | 8.1 + 22.0 W | 13.460 J |
| llama3.2:3b | 4 | **6.65 items/s** | 150 ms | 19.7 + 43.4 W | **9.486 J** |
| llama3.2:3b | 8 | 6.38 items/s | 157 ms | (GPU-only run) | — |
| llama3.1:8b | 1 | 0.84 items/s | 1,195 ms | 2.9 + 28.5 W | **37.521 J** |
| llama3.1:8b | 4 | 1.11 items/s | 900 ms | 1.8 + 41.2 W | 38.691 J |

For the 3B, concurrency 4 gives **2.98× throughput and 30% less energy per
item**, then flattens at 8. For the 8B it gives 1.33× and **3% more** energy.

The mechanism is GPU idle time, not parallelism. **Ollama was not serving
requests in parallel at all** — the server config reports
`OLLAMA_NUM_PARALLEL:1` and the model loads with `srv load_model: n_slots = 1`.
What client-side concurrency does is keep that single slot continuously fed. The
3B's GPU fell to 3.7 W in the gaps between sequential requests, so filling them
paid. The 8B is CPU-bound with no gaps to fill, so concurrency only pushed CPU
draw up (28.5 → 41.2 W) roughly in step with throughput, and energy per item
went slightly the wrong way.

Batching is therefore not a general efficiency lever — it reclaims wasted idle
time, and does nothing when there is none.

## Bugs found and fixed while getting these numbers

1. **`gpu_llm_sentiment.py` crashed before doing any work on Python 3.13.**
   `PowerSampler` assigned `self._handle`, a name `threading.Thread` uses
   internally on 3.13+; `.start()` raised
   `TypeError: 'handle' must be a _ThreadHandle`.
2. **`gpu_ml_sentiment.py` measured power with a single instantaneous NVML
   reading taken after the loop**, then printed it labelled "assumed power".
3. **A 1-sample "average" was off by 3×.** The n=300 DistilBERT run reported
   12.2 W from one sample; properly sampled it is 35.6 W. `report_system()`
   now prints an UNRELIABLE warning below `MIN_POWER_SAMPLES` (25).
4. **The CPU row's power was never measured** — `--watts 6.0` was an argparse
   default justified as "one busy core of a modern server CPU" on a mobile i5.
   RAPL turned out to be readable without any driver; measured is 9.5 W.
5. **GPU rows ignored CPU power entirely**, understating the LLM by 152%.
6. `PowerSampler` was duplicated across scripts; hoisted into `common.py`, and
   `report()` was replaced by `report_system()` which accounts for both
   processors on both bases.

## Reproducing

```bash
pip install vaderSentiment nvidia-ml-py transformers
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
python cpu_sentiment.py --n 2000000
python gpu_ml_sentiment.py --n 200000 --batch 128
python gpu_llm_sentiment.py --n 300 --concurrency 4
```

The model-size comparison runs as a sweep — it pulls, warms, benchmarks and
unloads each model in turn, and logs the `ollama ps` offload split for each:

```bash
powershell -ExecutionPolicy Bypass -File setup_and_benchmark.ps1 -Models llama3.2:3b,llama3.1:8b -Concurrency 1,4
```

Three gotchas: set `HF_HUB_DISABLE_XET=1` or the DistilBERT download 404s from
the Xet backend; unload the Ollama model (`ollama stop llama3.2:3b`) before the
DistilBERT run, since it holds 2.9 GB of the RTX 2050's 4 GB; and keep `--n`
large on the CPU and ML runs because `typeperf` samples at only 1 Hz — a run
under ~25 s cannot produce a meaningful CPU average.

## How to read these numbers

- **The LLM row is VRAM-limited**, not a clean GPU measurement. See above.
- **The idle baseline is noisy.** Repeated CPU runs measured 10.6, 9.7 and
  9.5 W attributable — a small difference between two large numbers (~28 W
  package against ~18 W idle). Treat the CPU row as ~10 W ± 1.
- **Accuracy varies run to run on the LLM.** Two sequential n=300 runs at
  `temperature 0` gave 98.3% and 97.0%, so treat the LLM's edge over DistilBERT
  as roughly +4 points, not a precise 4.3.
- **Accuracy also varies with n** because the corpus grows: VADER scores 88.0%
  on the first 300 items and 90.3% on 2,000,000. Compare across methods only at
  equal n.
- **The corpus is synthetic and template-generated**, which flatters the
  lexicon method. On real reviews expect VADER nearer 65–75%, widening every
  accuracy gap above.
- **RAPL package power covers 8 cores and uncore** while the VADER benchmark
  uses one. Idle subtraction handles most of this, but it is why the CPU row is
  the noisiest of the four.
- **This is one laptop.** The shape of the result travels; the magnitudes
  do not.
