"""PPO adapter (policy-based, ent_coef schedule)."""

from __future__ import annotations

from typing import Callable

from omegaconf import DictConfig, OmegaConf
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

from src.algos.base import BaseAlgoAdapter
from src.algos.registry import register_algo

ScheduleFn = Callable[[float], float]


@register_algo("ppo")
class PPOAdapter(BaseAlgoAdapter):
    exploration_mode = "entropy"

    def build_model(self, env: VecEnv, cfg: DictConfig, policy: str) -> BaseAlgorithm:
        hparams = OmegaConf.to_container(cfg.algorithm.hparams, resolve=True)
        return PPO(
            policy=policy,
            env=env,
            device=cfg.training.device,
            tensorboard_log=None,
            **hparams,
        )

    def apply_exploration_schedule(self, model: BaseAlgorithm, schedule_fn: ScheduleFn) -> None:
        # Seed initial value; LoggingCallback refreshes ent_coef each interval.
        progress = float(getattr(model, "_current_progress_remaining", 1.0))
        model.ent_coef = schedule_fn(progress)
