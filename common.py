"""Shared helpers: synthetic review corpus + energy math.

Task: sentiment classification of short product reviews.
This is the "too fuzzy for CUDA" task: it's branchy, lexical, and
irregular -- nobody hand-writes a CUDA kernel for sarcasm -- yet it runs
fine as (1) a CPU rule engine, (2) a small ML model on GPU, and
(3) an LLM prompt on GPU.
"""

import random
import shutil
import statistics
import subprocess
import threading
import time


class PowerSampler(threading.Thread):
    """Sample GPU board power for the duration of a benchmark.

    A single instantaneous reading is not good enough: it lands wherever the
    clock happens to be and misses the idle gaps between requests. This polls
    for the whole run and averages.
    """

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self.source = None
        self._nvml = None
        # NOT self._handle: threading.Thread uses that name internally on
        # Python 3.13+ and shadowing it breaks Thread.start().
        self._nvml_handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.source = "pynvml"
        except Exception:
            if shutil.which("nvidia-smi"):
                self.source = "nvidia-smi"

    def _read(self):
        if self.source == "pynvml":
            return self._nvml.nvmlDeviceGetPowerUsage(
                self._nvml_handle) / 1000.0
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        return float(out.stdout.strip().splitlines()[0])

    def run(self):
        if not self.source:
            return
        while not self._stop.is_set():
            try:
                self.samples.append(self._read())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join(timeout=5)

    @property
    def stats(self):
        if not self.samples:
            return None
        return {"avg": statistics.fmean(self.samples),
                "peak": max(self.samples),
                "min": min(self.samples),
                "n": len(self.samples),
                "source": self.source}

# Below this many power samples the "average" is really a snapshot.
MIN_POWER_SAMPLES = 25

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


class CpuPowerSampler(threading.Thread):
    """Sample Intel RAPL package power on Windows.

    Windows exposes RAPL through the "Energy Meter" PDH counter set, so this
    needs no kernel driver, admin rights, or vendor tool -- just typeperf,
    which ships with the OS. Values come back in milliwatts.

    Caveat that matters for attribution: this is WHOLE-PACKAGE power, all 8
    cores plus uncore, while the benchmark uses one core. Subtract an idle
    baseline to get the power actually attributable to the workload; see
    `baseline_watts`.

    typeperf's minimum sample interval is 1 second, so a run must last tens of
    seconds before the average means anything.
    """

    COUNTER = r"\Energy Meter(RAPL_Package0_PKG)\Power"

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self.source = None
        self._proc = None
        if shutil.which("typeperf"):
            self.source = "RAPL via typeperf"

    def run(self):
        if not self.source:
            return
        try:
            self._proc = subprocess.Popen(
                ["typeperf", self.COUNTER, "-si", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1)
        except Exception:
            self.source = None
            return
        for line in self._proc.stdout:
            line = line.strip()
            # Header line names the counter; sample lines are
            # "timestamp","milliwatts"
            if not line or "PDH-CSV" in line:
                continue
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) < 2:
                continue
            try:
                self.samples.append(float(parts[1]) / 1000.0)
            except ValueError:
                continue

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self.join(timeout=5)

    @property
    def stats(self):
        if not self.samples:
            return None
        return {"avg": statistics.fmean(self.samples),
                "peak": max(self.samples),
                "min": min(self.samples),
                "n": len(self.samples),
                "source": self.source}


def measure_idle_watts(seconds=6):
    """Average RAPL package power with the benchmark not running.

    Subtracting this from the during-run average is what turns whole-package
    power into something attributable to a single-core workload.
    """
    s = CpuPowerSampler()
    if not s.source:
        return None
    s.start()
    time.sleep(seconds)
    s.stop()
    st = s.stats
    return st["avg"] if st else None


def measure_idle_baselines(seconds=8):
    """Average CPU package and GPU board power with the benchmark not running.

    Returns (cpu_idle_watts, gpu_idle_watts); either may be None if that
    counter is unavailable. Subtracting these is what makes a CPU-only run and
    a GPU run comparable: otherwise the GPU rows carry the machine's idle draw
    and the CPU row does not.
    """
    cpu, gpu = CpuPowerSampler(), PowerSampler()
    if cpu.source:
        cpu.start()
    if gpu.source:
        gpu.start()
    time.sleep(seconds)
    if cpu.source:
        cpu.stop()
    if gpu.source:
        gpu.stop()
    cs, gs = cpu.stats, gpu.stats
    return (cs["avg"] if cs else None, gs["avg"] if gs else None)


def joules_per_item(watts, items_per_sec):
    return watts / items_per_sec


def _delta(stats, idle):
    """Power attributable to the workload, or None if not measurable."""
    if not stats:
        return None
    return stats["avg"] - idle if idle is not None else stats["avg"]


def report_system(name, n, seconds, correct=None, cpu_stats=None,
                  cpu_idle=None, gpu_stats=None, gpu_idle=None):
    """Print one benchmark row accounting for BOTH processors.

    A GPU benchmark still burns CPU -- tokenizing, driving the driver, and in
    the LLM case running an HTTP client and the server's sampling loop. Ignoring
    that undercounts every GPU row and flatters exactly the comparison this
    experiment exists to make. So both counters are sampled during every run.

    Two bases are printed. "Attributable" subtracts an idle baseline from each
    side and is the honest like-for-like number. "Total" is the raw sum of
    package and board draw, idle included, and is the closest thing here to
    what a wall meter would see (minus PSU losses, screen, and everything else
    in the chassis).
    """
    ips = n / seconds
    # Throughput spans 2 items/s to 25,000 items/s here, so scale the format.
    ips_fmt = f"{ips:,.2f}" if ips < 100 else f"{ips:,.0f}"
    print(f"\n=== {name} ===")
    print(f"items:            {n:,}")
    print(f"wall time:        {seconds:.3f} s")
    print(f"throughput:       {ips_fmt} items/s      [MEASURED]")
    print(f"latency/item:     {seconds/n*1000:.3f} ms")
    if correct is not None:
        print(f"accuracy:         {correct/n:.3f}           [MEASURED]")

    cpu_w, gpu_w = _delta(cpu_stats, cpu_idle), _delta(gpu_stats, gpu_idle)
    if cpu_w is None and gpu_w is None:
        print("\npower:            UNAVAILABLE - no counter could be read."
              "\n                  Energy per item NOT reported.")
        return None

    attributable = (cpu_w or 0.0) + (gpu_w or 0.0)
    print("\npower attributable to the run:")
    if gpu_w is not None:
        print(f"  GPU board       {gpu_w:6.1f} W   "
              f"({gpu_stats['avg']:.1f} W during"
              + (f" - {gpu_idle:.1f} W idle)" if gpu_idle is not None
                 else ", no idle baseline)"))
    else:
        print("  GPU board          n/a")
    if cpu_w is not None:
        print(f"  CPU package     {cpu_w:6.1f} W   "
              f"({cpu_stats['avg']:.1f} W during"
              + (f" - {cpu_idle:.1f} W idle)" if cpu_idle is not None
                 else ", no idle baseline)"))
    else:
        print("  CPU package        n/a")
    print(f"  total           {attributable:6.1f} W")

    jpi = joules_per_item(attributable, ips)
    print(f"\nenergy:           {_fmt_energy(jpi)}")
    print(f"per 1M items:     {_fmt_per_million(jpi)}")

    # Raw sum, idle included -- nearest thing to a wall reading.
    raw = ((gpu_stats["avg"] if gpu_stats else 0.0)
           + (cpu_stats["avg"] if cpu_stats else 0.0))
    raw_jpi = joules_per_item(raw, ips)
    print(f"\ntotal draw (idle included): {raw:.1f} W -> "
          f"{_fmt_energy(raw_jpi)}, {_fmt_per_million(raw_jpi)} per 1M")

    for label, st in (("GPU", gpu_stats), ("CPU", cpu_stats)):
        if st:
            print(f"  {label} samples: {st['n']} "
                  f"(peak {st['peak']:.1f} W, min {st['min']:.1f} W)"
                  + ("  *** UNRELIABLE: too few, raise --n ***"
                     if st["n"] < MIN_POWER_SAMPLES else ""))
    print("\nNOTE: excludes PSU losses, RAM, display and storage, so it still "
          "understates\n      whole-system energy per item.")
    return jpi


def _fmt_energy(jpi):
    """Energy per item spans microjoules to tens of joules; scale the unit."""
    if jpi >= 1.0:
        return f"{jpi:,.3f} J/item"
    if jpi >= 1e-3:
        return f"{jpi*1e3:,.3f} mJ/item"
    return f"{jpi*1e6:,.1f} uJ/item"


def _fmt_per_million(jpi):
    wh = jpi * 1e6 / 3600
    return f"{wh/1000:,.3f} kWh" if wh >= 1000 else f"{wh:,.3f} Wh"
