"""DQN adapter (value-based, ε-greedy schedule)."""

from __future__ import annotations

from typing import Callable

from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import DQN
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from src.algos.base import BaseAlgoAdapter
from src.algos.registry import register_algo

ScheduleFn = Callable[[float], float]


@register_algo("dqn")
class DQNAdapter(BaseAlgoAdapter):
    exploration_mode = "epsilon"

    def build_model(self, env: VecEnv, cfg: DictConfig, policy: str) -> BaseAlgorithm:
        hparams = OmegaConf.to_container(cfg.algorithm.hparams, resolve=True)
        return DQN(
            policy=policy,
            env=env,
            device=cfg.training.device,
            tensorboard_log=None,
            **hparams,
        )

    def apply_exploration_schedule(self, model: BaseAlgorithm, schedule_fn: ScheduleFn) -> None:
        model.exploration_schedule = schedule_fn
