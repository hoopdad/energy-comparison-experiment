# energy-comparison-experiment

How much energy does one unit of useful work cost on a CPU, on a GPU running a
small learned model, and on a GPU running a prompted LLM?

The task is binary sentiment classification of short product reviews — chosen
because it *looks* unsuited to GPU programming (lexical, branchy, irregular)
yet runs naturally in all three regimes. Same inputs, three implementations,
measured power on both the CPU and the GPU.

| Document | What's in it |
|---|---|
| [RESULTS.md](RESULTS.md) | All measured data, ratios, method, bugs found |
| [REPORT.md](REPORT.md) | Narrative write-up and caveats |

## Results at a glance

| Approach | Throughput | GPU + CPU power | Energy/item | Accuracy @300 |
|---|---|---|---|---|
| CPU rules (VADER, 1 core) | 25,156 items/s | 0 + 9.5 W | 0.374 mJ | 88.0% |
| GPU+ML (DistilBERT fp16) | 3,555 items/s | 27.0 + 11.9 W | 10.96 mJ | 92.7% |
| GPU+LLM (llama3.2:3b, seq) | 2.23 items/s | 8.1 + 22.0 W | 13.460 J | 97.0% |
| GPU+LLM (llama3.2:3b, conc. 4) | 6.65 items/s | 19.7 + 43.4 W | 9.486 J | 97.0% |
| GPU+LLM (llama3.1:8b, seq) | 0.84 items/s | 2.9 + 28.5 W | 37.521 J | 100.0% |
| GPU+LLM (llama3.1:8b, conc. 4) | 1.11 items/s | 1.8 + 41.2 W | 38.691 J | 100.0% |

Every power figure is measured, not assumed, and **both processors are sampled
during every run** — the GPU rows carry their CPU cost, which for the LLM is
73% of the total. Read
[how to read these numbers](RESULTS.md#how-to-read-these-numbers) before
quoting any ratio: the LLM row is VRAM-limited (Ollama offloads 20% of the
model to CPU on a 4 GB card), and the idle-subtraction choice moves the
headline by 2×.

## Files

| File | Role |
|---|---|
| `common.py` | Seeded corpus generator, `PowerSampler` (NVML), `CpuPowerSampler` (RAPL), shared `report_system()` |
| `cpu_sentiment.py` | Approach 1 — VADER lexicon rules, single core |
| `gpu_ml_sentiment.py` | Approach 2 — DistilBERT SST-2, fp16, batched |
| `gpu_llm_sentiment.py` | Approach 3 — prompted LLM over any OpenAI-compatible endpoint |
| `setup_and_benchmark.ps1` | Installs/starts Ollama and runs the LLM benchmark end to end |

## Install

```bash
pip install vaderSentiment nvidia-ml-py transformers
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Needs an NVIDIA GPU for approaches 2 and 3, and a running
[Ollama](https://ollama.com/download) for approach 3.

## Run

```bash
python cpu_sentiment.py --n 2000000
```

```bash
python gpu_ml_sentiment.py --n 200000 --batch 128
```

```bash
python gpu_llm_sentiment.py --n 300 --concurrency 4
```

To compare a small general model against a larger one — the test of whether
"more general" costs more energy for the same classification — run the sweep,
which pulls, warms, benchmarks and unloads each model in turn:

```bash
powershell -ExecutionPolicy Bypass -File setup_and_benchmark.ps1 -Models llama3.2:3b,llama3.1:8b
```

Keep `--n` large on the first two: power sampling is 1 Hz on the CPU side, and
a run that finishes in under ~25 seconds cannot produce a meaningful average.
The scripts print an explicit `UNRELIABLE` warning when this happens, and
refuse to report energy at all when power could not be measured and no
`--watts` fallback was given.

### Gotchas

- Set `HF_HUB_DISABLE_XET=1` or the DistilBERT download fails with a 404 from
  the Xet backend.
- Run `ollama stop llama3.2:3b` before the DistilBERT benchmark — it holds
  2.7 GB of a 4 GB card and leaves too little for torch.

## How power is measured

| Regime | Source | Covers |
|---|---|---|
| CPU | Intel RAPL via `typeperf` on the `Energy Meter` PDH counter set, 1 Hz | Whole package (8 cores + uncore) |
| GPU | NVML via `pynvml`, 5 Hz | Whole board |

No kernel driver, admin rights, or vendor tool is needed for either.

Every benchmark samples **both** counters, because a GPU workload still burns
CPU — tokenizing, driving the driver, and for the LLM running HTTP clients and
the server's scheduling loops. Each run measures an idle baseline first and
subtracts it from both sides, so the machine's resting draw is not billed to
the workload. The raw total (package + board, idle included) is printed
alongside as the closer analogue to a wall reading.

The CPU-only run measures −0.1 W attributable on the GPU, which is the check
that idle subtraction is doing what it claims.
