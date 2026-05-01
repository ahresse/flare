"""Intel GPU utilisation monitor using sysfs RC6 residency and RPS frequency."""

from __future__ import annotations

import glob
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# Intel GPU utilisation monitor using sysfs RC6 residency and RPS frequency.
#
# RC6 (Render C6) is the GPU's deepest idle power state.  When the GPU is
# actively encoding, it stays awake and rc6_residency_ms does not increase.
# Polling the delta gives a reliable busy-percentage without root or perf:
#
#     busy_pct = (1 - Δrc6_ms / Δwall_ms) × 100


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GpuStats:
    """Snapshot of GPU activity collected during a measurement window."""
    available: bool
    busy_pct_avg: float | None = None
    busy_pct_peak: float | None = None
    freq_mhz_avg: float | None = None
    freq_mhz_peak: float | None = None
    samples: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _detect_paths() -> tuple[Path | None, Path | None]:
    """Return (rc6_path, freq_path) auto-detected from sysfs."""
    rc6_candidates = (
        glob.glob("/sys/class/drm/card*/gt/gt0/rc6_residency_ms")
        + glob.glob("/sys/class/drm/card*/power/rc6_residency_ms")
    )
    freq_candidates = (
        glob.glob("/sys/class/drm/card*/gt/gt0/rps_act_freq_mhz")
        + glob.glob("/sys/class/drm/card*/gt_act_freq_mhz")
    )
    rc6 = Path(rc6_candidates[0]) if rc6_candidates else None
    freq = Path(freq_candidates[0]) if freq_candidates else None
    return rc6, freq


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------


_AUTO = object()  # sentinel: auto-detect from sysfs


class GpuMonitor:
    """Context manager that polls GPU utilisation in a background thread."""

    POLL_INTERVAL = 0.25  # seconds

    def __init__(
        self,
        rc6_path: Path | None | object = _AUTO,
        freq_path: Path | None | object = _AUTO,
    ) -> None:
        if rc6_path is _AUTO:
            # Auto-detect from sysfs
            self._rc6_path, self._freq_path = _detect_paths()
        else:
            # Explicit override (None = disabled, Path = use that file)
            self._rc6_path = rc6_path  # type: ignore[assignment]
            # freq_path not supplied separately → leave as None
            self._freq_path = (
                freq_path if freq_path is not _AUTO else None  # type: ignore[assignment]
            )

        self.available: bool = self._rc6_path is not None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy_samples: list[float] = []
        self._freq_samples: list[float] = []

    def __enter__(self) -> GpuMonitor:
        if not self.available:
            return self
        self._stop_event.clear()
        self._busy_samples.clear()
        self._freq_samples.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _poll_loop(self) -> None:
        assert self._rc6_path is not None
        prev_rc6 = _read_int(self._rc6_path)
        prev_ts = time.monotonic()
        while not self._stop_event.wait(self.POLL_INTERVAL):
            now = time.monotonic()
            rc6 = _read_int(self._rc6_path)
            if rc6 is not None and prev_rc6 is not None:
                wall_ms = (now - prev_ts) * 1000
                delta_rc6 = max(0, rc6 - prev_rc6)
                if wall_ms > 0:
                    busy = max(0.0, min(100.0, (1.0 - delta_rc6 / wall_ms) * 100.0))
                    self._busy_samples.append(busy)
            prev_rc6 = rc6
            prev_ts = now
            if self._freq_path:
                freq = _read_int(self._freq_path)
                if freq is not None:
                    self._freq_samples.append(float(freq))

    def stats(self) -> GpuStats:
        """Return aggregate statistics collected since the monitor was started."""
        if not self.available or not self._busy_samples:
            return GpuStats(available=self.available)
        busy_avg = sum(self._busy_samples) / len(self._busy_samples)
        busy_peak = max(self._busy_samples)
        freq_avg = (
            sum(self._freq_samples) / len(self._freq_samples)
            if self._freq_samples
            else None
        )
        freq_peak = max(self._freq_samples) if self._freq_samples else None
        return GpuStats(
            available=True,
            busy_pct_avg=round(busy_avg, 1),
            busy_pct_peak=round(busy_peak, 1),
            freq_mhz_avg=round(freq_avg) if freq_avg is not None else None,
            freq_mhz_peak=round(freq_peak) if freq_peak is not None else None,
            samples=len(self._busy_samples),
        )

    @classmethod
    def measure(cls, duration: float, **kwargs: object) -> GpuStats:
        """Block for *duration* seconds, polling GPU activity, then return stats."""
        instance = cls(**kwargs)  # type: ignore[arg-type]
        with instance:
            time.sleep(duration)
        return instance.stats()
