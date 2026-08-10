"""Exploration / entropy schedules for value-based and policy-based algos."""

from __future__ import annotations

import math
from typing import Callable

from omegaconf import DictConfig

ScheduleFn = Callable[[float], float]


def linear_schedule(initial_eps: float, final_eps: float, fraction: float) -> ScheduleFn:
    """Linear decay from ``initial_eps`` to ``final_eps`` over the first ``fraction`` of training."""

    def fn(progress_remaining: float) -> float:
        progress = 1.0 - progress_remaining
        if progress >= fraction:
            return final_eps
        return initial_eps + progress / fraction * (final_eps - initial_eps)

    return fn


def exponential_schedule(
    initial_eps: float, final_eps: float, decay_rate: float
) -> ScheduleFn:
    """Exponential decay from ``initial_eps`` toward ``final_eps``."""

    def fn(progress_remaining: float) -> float:
        progress = 1.0 - progress_remaining
        return final_eps + (initial_eps - final_eps) * math.exp(-decay_rate * progress)

    return fn


def constant_schedule(eps: float) -> ScheduleFn:
    return lambda progress_remaining: eps


def build_schedule(cfg: DictConfig) -> ScheduleFn:
    """Construct a schedule callable from an exploration config group."""
    schedule_type = str(cfg.type)
    if schedule_type == "linear":
        return linear_schedule(
            initial_eps=float(cfg.initial),
            final_eps=float(cfg.final),
            fraction=float(cfg.fraction),
        )
    if schedule_type == "exponential":
        return exponential_schedule(
            initial_eps=float(cfg.initial),
            final_eps=float(cfg.final),
            decay_rate=float(cfg.decay_rate),
        )
    if schedule_type == "constant":
        return constant_schedule(eps=float(cfg.value))
    raise ValueError(f"Unknown exploration schedule type: {schedule_type!r}")
