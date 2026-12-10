"""Pilot-specific threshold proposal from two guided EEG windows."""

from math import ceil, isfinite

import numpy as np


class Calibration:
    def __init__(self, start, *, settle=3, record=10):
        self.start = start
        self.settle_seconds = settle
        self.phase_seconds = settle + record
        self.samples = ([], [])

    def phase(self, at):
        elapsed = at - self.start
        return int(elapsed // self.phase_seconds) if 0 <= elapsed < 2 * self.phase_seconds else None

    def record(self, at, power):
        phase = self.phase(at)
        if (phase is not None and power is not None and isfinite(power) and power > 0
                and at - self.start - phase * self.phase_seconds >= self.settle_seconds):
            self.samples[phase].append(power)

    def status(self, now):
        phase = self.phase(now)
        if phase is None:
            return "Замер завершён."
        elapsed = now - self.start - phase * self.phase_seconds
        position = "Глаза открыты: смотрите в одну точку." if phase == 0 else "Глаза закрыты: сидите спокойно."
        settling = elapsed < self.settle_seconds
        end = self.settle_seconds if settling else self.phase_seconds
        remaining = max(1, ceil(end - elapsed))
        activity = "Подготовка" if settling else "Запись"
        return f"Шаг {phase + 1}/2. {position} {activity}: {remaining} с."

    def suggest(self):
        low, high = self.samples
        if min(len(low), len(high)) < 4:
            raise ValueError("Мало пригодных пакетов ЭЭГ. Проверьте прилегание и повторите замер.")
        lower = float(np.quantile(low, .75))
        upper = float(np.quantile(high, .25))
        if upper <= lower * 1.10:
            raise ValueError("Открытые и закрытые глаза плохо разделяются по альфе. Поправьте HeadBand или подберите пороги вручную.")
        gap = upper - lower
        return lower + gap / 3, lower + 2 * gap / 3, float(np.median(low)), float(np.median(high))
