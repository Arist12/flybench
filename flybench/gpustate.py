"""The GPU's clocks, power and temperatures during timing, read-only from sysfs (D8, D9).

Clocks are not locked for an official run: on MI355X a locked 2100 MHz runs about 4% slower than serving clocks and
widened the pair spread. Instead the receipt logs what the GPU ran at (`checks.gpu_state`): a sampler reads the GPU's
sysfs node while the timing pairs run and keeps, per reading, its minimum, median and maximum, over every sample and
over the samples where the GPU was busy. Nothing here writes to the device; a reading the host does not expose is
left out, and a GPU it cannot find is said so.
"""

from __future__ import annotations

import os
import statistics
import threading
import time
from pathlib import Path
from typing import Callable

PCI_DEVICES = Path("/sys/bus/pci/devices")
#: DPM tables (current level starred) read as clocks in MHz.
DPM_TABLES = {"sclk_mhz": "pp_dpm_sclk", "mclk_mhz": "pp_dpm_mclk", "fclk_mhz": "pp_dpm_fclk",
              "socclk_mhz": "pp_dpm_socclk"}
#: A sample counts as busy at this GPU utilisation (percent) or above.
BUSY_PERCENT = 50.0
PERIOD_S = 0.2


def _current_level(text: str) -> float | None:
    for line in text.splitlines():
        if line.rstrip().endswith("*") and ":" in line:
            value = line.split(":", 1)[1].replace("*", "").strip().lower()
            for unit in ("mhz", "hz"):
                value = value.replace(unit, "")
            return float(value)
    return None


def _number(path: Path) -> float | None:
    try:
        return float(path.read_text().strip())
    except (OSError, ValueError):
        return None


def read(address: str, devices: Path = PCI_DEVICES) -> dict:
    """One reading of the GPU at PCI `address`: current DPM clocks (MHz), utilisation, the forced performance level,
    and from its hwmon node power (W), temperatures (C, by label) and clock sensors (MHz)."""
    base = devices / address
    out: dict = {}
    for key, name in DPM_TABLES.items():
        try:
            value = _current_level((base / name).read_text())
        except (OSError, ValueError):
            value = None
        if value is not None:
            out[key] = value
    busy = _number(base / "gpu_busy_percent")
    if busy is not None:
        out["busy_percent"] = busy
    try:
        out["perf_level"] = (base / "power_dpm_force_performance_level").read_text().strip()
    except OSError:
        pass
    for hwmon in sorted((base / "hwmon").glob("hwmon*")):
        for name in ("power1_average", "power1_input"):
            value = _number(hwmon / name)
            if value is not None:
                out.setdefault("power_w", round(value / 1e6, 1))
        for sensor in sorted(hwmon.glob("temp*_input")):
            value = _number(sensor)
            if value is None:
                continue
            try:
                label = (hwmon / sensor.name.replace("_input", "_label")).read_text().strip().lower()
            except OSError:
                label = sensor.name[: -len("_input")]
            out[f"temp_{label}_c"] = round(value / 1000, 1)
        for sensor in sorted(hwmon.glob("freq*_input")):
            value = _number(sensor)
            if value is None:
                continue
            try:
                label = (hwmon / sensor.name.replace("_input", "_label")).read_text().strip().lower()
            except OSError:
                label = sensor.name[: -len("_input")]
            out[f"{label}_sensor_mhz"] = round(value / 1e6)
    return out


def summary(samples: list[dict]) -> dict:
    """Per numeric reading: min, median and max over every sample, and the median over the busy ones; the
    performance levels seen."""
    out: dict = {"samples": len(samples)}
    busy = [item for item in samples if item.get("busy_percent", 0.0) >= BUSY_PERCENT]
    out["busy_samples"] = len(busy)
    keys = sorted({key for item in samples for key, value in item.items() if isinstance(value, (int, float))})
    for key in keys:
        values = [item[key] for item in samples if isinstance(item.get(key), (int, float))]
        hot = [item[key] for item in busy if isinstance(item.get(key), (int, float))]
        out[key] = {"min": min(values), "median": statistics.median(values), "max": max(values),
                    **({"busy_median": statistics.median(hot)} if hot else {})}
    levels = sorted({item["perf_level"] for item in samples if item.get("perf_level")})
    if levels:
        out["perf_level"] = levels
    return out


class Monitor:
    """Samples `read(address)` every `period_s` on a thread between `start` and `stop`; `stop` returns the summary
    (or why there is none)."""

    def __init__(self, address: str | None, *, period_s: float = PERIOD_S,
                 reader: Callable[[str], dict] = read):
        self.address, self.period_s, self.reader = address, period_s, reader
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.address or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="flybench-gpustate", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                found = self.reader(self.address)
            except Exception:  # noqa: BLE001 - a reading the host refuses is left out
                found = {}
            if found:
                found["t_s"] = round(time.monotonic(), 3)
                self.samples.append(found)
            self._stop.wait(self.period_s)

    def stop(self) -> dict:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        if not self.address:
            return {"gpu": None, "why": "the GPU's PCI address is unknown: no clocks, power or temperatures logged"}
        samples = [{key: value for key, value in item.items() if key != "t_s"} for item in self.samples]
        if not samples:
            return {"gpu": self.address, "why": f"sysfs exposes no clocks, power or temperatures for {self.address}"}
        return {"gpu": self.address, "read_only": True, **summary(samples)}


#: The amdgpu module's cap on the processes its hardware scheduler (HWS) runs at once on one GPU.
HWS_MAX_CONC_PROC = Path("/sys/module/amdgpu/parameters/hws_max_conc_proc")
#: Its default (-1): the VMIDs the driver gives compute (KFD), 8 on gfx9 parts (MI300X, MI355X).
KFD_VMIDS = 8


def worker_limit(parameter: Path = HWS_MAX_CONC_PROC, *, reserved: int = 1, margin: int = 2) -> dict:
    """How many evaluator workers may hold one GPU at once (`max_alive`), read from the machine, with how.

    The hardware scheduler maps the queues of at most `hws_max_conc_proc` processes at a time (-1, the default: the
    compute VMIDs, also its ceiling; 0: one process at a time) and time-slices the rest. The correctness pass keeps its
    workers within that, the oracle (`reserved`) and a `margin` for anything else that opens the GPU counted against
    it; at least 1. (A pass that kept 13 workers and the oracle on one MI355X hung, its cause not isolated: idle
    processes alone, up to 20, do not stall a 21st.) `FLYBENCH_MAX_WORKERS` overrides it."""
    forced = os.environ.get("FLYBENCH_MAX_WORKERS", "").strip()
    if forced.isdigit() and int(forced) > 0:   # an operator's override (diagnosis, a shared GPU): said so
        return {"max_alive": int(forced), "forced": "FLYBENCH_MAX_WORKERS"}
    raw = None
    try:
        raw = int(parameter.read_text().strip())
    except (OSError, ValueError):
        pass
    concurrent = KFD_VMIDS if raw is None or raw < 0 else max(1, min(raw, KFD_VMIDS))   # the driver caps it there
    return {"max_alive": max(1, concurrent - reserved - margin), "hws_max_conc_proc": raw, "concurrent": concurrent,
            "reserved": reserved, "margin": margin}
