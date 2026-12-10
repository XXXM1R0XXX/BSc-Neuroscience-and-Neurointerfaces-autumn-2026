"""Alpha power from Capsule spectra."""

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
class Frame:
    at: float
    power: float | None
