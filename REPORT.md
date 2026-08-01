# Energy Cost of One Task, Three Ways: Sentiment Classification

## Why this task

Sentiment classification of short product reviews *looks* impossible for traditional GPU programming: it's lexical, branchy, and full of irregular special cases (negation, sarcasm, intensifiers) — nothing like the dense regular arithmetic CUDA kernels want. Yet it runs happily in all three regimes: as a hand-written CPU rule engine (VADER), as a small learned model on GPU (DistilBERT), and as a prompted LLM. That makes it a clean lens for comparing what each paradigm *costs* in energy for the same unit of work.

## Method

Energy per item = power (W) ÷ throughput (items/s). CPU throughput was **measured** in this session (single-threaded VADER on an i5-13420H, 50,000 synthetic reviews, ~20 words each). GPU figures are **modeled** from published throughput and board power, since this machine has no GPU — the included scripts measure real NVML power when you run them on GPU hardware.

Assumptions: one busy server-CPU core ≈ 6 W. T4 = 70 W TDP at ~1,581 BERT-class inferences/s (seq len 128). A100 SXM = 400 W at ~11,963 inferences/s. LLM: ~62 tokens per classification (60 prompt + 2 output) at a published mid-range ~1.8 J/token for self-hosted inference; frontier API queries measured at ~0.3–1 Wh each.

## Results

| Approach | Throughput | Power | Energy/item | Per 1M items | vs CPU |
|---|---|---|---|---|---|
| CPU rules (VADER, 1 core) — measured | 25,239 items/s | 6 W | 0.24 mJ | 0.066 Wh | 1× |
| GPU+ML (DistilBERT, T4) | ~1,581 items/s | 70 W | 44 mJ | 12.3 Wh | ~186× |
| GPU+ML (DistilBERT, A100) | ~11,963 items/s | 400 W | 33 mJ | 9.3 Wh | ~141× |
| GPU+LLM (self-hosted ~8B, batched) | — | — | ~112 J | ~31 kWh | ~470,000× |
| GPU+LLM (frontier API query) | — | — | 1,080–3,600 J | 300–1,000 kWh | ~4.5M–15M× |

Measured accuracy on the synthetic corpus: VADER 90.4% (DistilBERT typically ~95%+ on this kind of data; LLMs ~97%+ on real review benchmarks).

## Reading

Each step up buys generality, not efficiency. The rule engine is ~5 orders of magnitude cheaper than an LLM per item but is frozen at whatever its lexicon covers. The small ML model costs ~150–190× the rules and buys learned robustness to phrasing it was trained on. The LLM costs another ~3,000× beyond that and buys zero-shot flexibility — it can classify sentiment *and* explain itself *and* switch tasks on a prompt change. If the task is fixed and high-volume, the energy argument for distilling down (LLM → small model → rules where possible) is overwhelming: at 1M items/day, the frontier-LLM route consumes as much electricity as a US household uses in a month; the VADER route consumes less than a phone charge.

Caveats: GPU numbers assume full utilization at large batch; low utilization inflates J/item badly. LLM per-token energy varies ~20× across published measurements depending on model size, batching, and hardware; the SST-2-style synthetic corpus is easier than real-world text, flattering VADER's accuracy.

## Files

`cpu_sentiment.py` (measured here), `gpu_ml_sentiment.py` and `gpu_llm_sentiment.py` (runnable on your GPU hardware; use real NVML power when available), `common.py` (corpus + energy math).

## Sources

- [How Hungry is AI? Benchmarking Energy, Water, and Carbon Footprint of LLM Inference (arXiv 2505.09598)](https://arxiv.org/pdf/2505.09598) — per-query 0.3–1 Wh
- [Energy use of AI inference, efficiency pathways, and test-time scaling (Joule)](https://www.cell.com/joule/fulltext/S2542-4351(26)00114-5) — 0.0001–0.002 Wh/output token, mid ≈1.8 J/token
- [Tesla T4 vs A100 inference throughput (DeployBase)](https://deploybase.ai/articles/tesla-t4-vs-a100) — BERT-class 1,581 (T4) and 11,963 (A100) inf/s @ seq 128
- [NVIDIA T4 in 2026 (GPUAdvisor)](https://gpuadvisor.com/blog/nvidia-t4-gpu-guide-2026) — 1,000+ seq/s BERT-class on T4
