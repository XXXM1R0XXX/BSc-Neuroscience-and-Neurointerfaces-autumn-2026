"""Shuttle decisions from fresh alpha packets, independent of hardware and UI."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

REVERSAL_DWELL = 0.35


class Direction(StrEnum):
    STOP = "S"
    FORWARD = "F"
    REVERSE = "B"

    def command(self, speed):
        return "S" if self is Direction.STOP else f"{self.value},{speed}"


@dataclass(frozen=True)
class Settings:
    reverse_below: float  # µV²
    forward_above: float  # µV²
    speed: int

    def __post_init__(self):
        low, high, speed = self.reverse_below, self.forward_above, self.speed
        if (low is None or high is None or not isfinite(low) or not isfinite(high)
                or not 0 < low < high):
            raise ValueError("Укажите пороги: 0 < «Назад» < «Вперёд».")
        if speed is None or not isfinite(speed) or not 1 <= speed <= 100 or speed != int(speed):
            raise ValueError("Скорость — целое число от 1 до 100.")
        object.__setattr__(self, "speed", int(speed))

    def choose(self, power):
        if power is None or not isfinite(power) or power <= 0:
            return Direction.STOP
        if power < self.reverse_below:
            return Direction.REVERSE
        if power > self.forward_above:
            return Direction.FORWARD
        return Direction.STOP


class RaceGate:
    def __init__(self, settings):
        self.settings = settings
        self.direction = Direction.STOP
        self.candidate = Direction.STOP
        self.count = 0
        self.resume_at = float("-inf")
        self.last = float("-inf")

    def acknowledge_stop(self, at):
        self.resume_at = max(self.resume_at, at + REVERSAL_DWELL)

    def update(self, power, at):
        if at <= self.last:
            return self.direction
        self.last = at
        want = self.settings.choose(power)
        if want == self.direction and want is not Direction.STOP:
            return self.direction
        if self.direction is not Direction.STOP:
            self.acknowledge_stop(at)
            self.direction = Direction.STOP
            self.candidate, self.count = Direction.STOP, 0
        if want is Direction.STOP:
            self.candidate, self.count = Direction.STOP, 0
        else:
            self.count = self.count + 1 if want == self.candidate else 1
            self.candidate = want
            if self.count >= 2 and at >= self.resume_at:
                self.direction = want
        return self.direction
