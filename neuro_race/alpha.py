"""Alpha power from Capsule spectra and a two-threshold drive decision."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

ALPHA_LOW = 8.0
ALPHA_HIGH = 13.0


def alpha_power(frequencies, spectra):
    """Mean of each channel's PSD integral from 8 through 13 Hz (V²)."""
    f = np.asarray(frequencies, dtype=float)
    p = np.asarray(spectra, dtype=float)
    if (f.ndim != 1 or f.size < 2 or p.ndim != 2 or p.shape[1] != f.size
            or p.shape[0] == 0 or not np.isfinite(f).all() or not np.all(np.diff(f) > 0)
            or f[0] > ALPHA_LOW or f[-1] < ALPHA_HIGH):
        return None
    lo = f.searchsorted(ALPHA_LOW, side="right") - 1
    hi = f.searchsorted(ALPHA_HIGH, side="left") + 1
    f, p = f[lo:hi], p[:, lo:hi]
    if not np.isfinite(p).all() or np.any(p < 0):
        return None
    inside = (f > ALPHA_LOW) & (f < ALPHA_HIGH)
    band = np.r_[ALPHA_LOW, f[inside], ALPHA_HIGH]
    with np.errstate(over="ignore", invalid="ignore"):
        power = float(np.mean([np.trapezoid(np.interp(band, f, row), band) for row in p]))
    return power if isfinite(power) else None


@dataclass(frozen=True)
class Thresholds:
    off: float
    on: float


def calibrate(rest, active):
    """Require the middle ranges to be separated before allowing movement."""
    rest, active = [[v for v in group if v is not None and isfinite(v) and v > 0]
                    for group in (rest, active)]
    if min(len(rest), len(active)) < 4:
        raise ValueError("Слишком мало пригодных PSD-пакетов. Проверьте контакт и повторите.")
    low = float(np.quantile(rest, 0.75))
    high = float(np.quantile(active, 0.25))
    if high <= 1.10 * low:
        raise ValueError("Альфа плохо различает команды. Проверьте электроды и повторите калибровку.")
    gap = high - low
    return Thresholds(off=low + gap / 3, on=low + 2 * gap / 3)


@dataclass(frozen=True)
class Frame:
    at: float
    power: float | None


class AlphaGate:
    def __init__(self, thresholds, stale):
        self.thresholds = thresholds
        self.stale = stale
        self.last = float("-inf")
        self.moving = False
        self.high_count = 0

    def _stop(self):
        self.moving = False
        self.high_count = 0

    def update(self, frame, now):
        if now - self.last >= self.stale:
            self._stop()
        if frame is None or frame.at <= self.last or not 0 <= now - frame.at < self.stale:
            return self.moving
        self.last = frame.at
        power = frame.power
        if power is None or not isfinite(power) or power <= self.thresholds.off:
            self._stop()
        elif not self.moving:
            self.high_count = self.high_count + 1 if power >= self.thresholds.on else 0
            self.moving = self.high_count >= 2
        return self.moving
