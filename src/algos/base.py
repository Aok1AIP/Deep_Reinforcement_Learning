"""Abstract algorithm adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Literal

from omegaconf import DictConfig
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

ScheduleFn = Callable[[float], float]
ExplorationMode = Literal["epsilon", "entropy"]


class BaseAlgoAdapter(ABC):
    """Thin adapter between Hydra config and an SB3 algorithm."""

    #: How exploration schedules are applied / logged for this algorithm family.
    exploration_mode: ExplorationMode = "epsilon"

    @abstractmethod
    def build_model(self, env: VecEnv, cfg: DictConfig, policy: str) -> BaseAlgorithm:
        ...

    @abstractmethod
    def apply_exploration_schedule(self, model: BaseAlgorithm, schedule_fn: ScheduleFn) -> None:
        """Inject the schedule.

        value-based: assign ``model.exploration_schedule``
        policy-based: seed ``model.ent_coef`` (live updates happen in LoggingCallback)
        """
