"""Callbacks for exploration-parameter logging and ent_coef scheduling."""

from __future__ import annotations

from typing import Callable, Literal

import wandb
from stable_baselines3.common.callbacks import BaseCallback

ScheduleFn = Callable[[float], float]


class LoggingCallback(BaseCallback):
    """Log the live exploration parameter and optionally update ``ent_coef``.

    Parameters
    ----------
    schedule_fn
        ``progress_remaining`` (1→0) → exploration value.
    mode
        ``epsilon`` for value-based (DQN schedule is already on the model);
        ``entropy`` for policy-based (updates ``model.ent_coef`` each interval).
    log_interval
        Log / update every N environment steps (via ``n_calls``).
    """

    def __init__(
        self,
        schedule_fn: ScheduleFn,
        mode: Literal["epsilon", "entropy"] = "epsilon",
        log_interval: int = 1000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.schedule_fn = schedule_fn
        self.mode = mode
        self.log_interval = log_interval

    def _on_step(self) -> bool:
        if self.n_calls % self.log_interval != 0:
            return True

        progress = float(self.model._current_progress_remaining)
        scheduled = float(self.schedule_fn(progress))

        if self.mode == "entropy":
            self.model.ent_coef = scheduled
            current_value = scheduled
            key = "exploration/ent_coef"
        else:
            # DQN keeps exploration_rate in sync with exploration_schedule
            current_value = float(getattr(self.model, "exploration_rate", scheduled))
            key = "exploration/eps"

        payload = {
            key: current_value,
            "exploration/scheduled": scheduled,
            "exploration/progress_remaining": progress,
            "global_step": self.num_timesteps,
        }
        if wandb.run is not None:
            wandb.log(payload, step=self.num_timesteps)
        return True
