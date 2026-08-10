"""Hydra entry point for deep RL training.

Usage
-----
Single run::

    python src/train.py
    python src/train.py algorithm=ppo exploration=exponential seed=1

Hydra multirun::

    python src/train.py -m algorithm=dqn,ppo exploration=linear,exponential seed=1,2,3

Disable wandb for a local smoke test::

    python src/train.py wandb.mode=disabled training.total_timesteps=2048
"""

from __future__ import annotations

import logging
from pathlib import Path

# Must run before Hydra builds its argparse parser (Py3.14 incompat).
from src.utils.compat import patch_hydra_for_python314

patch_hydra_for_python314()

import hydra
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from wandb.integration.sb3 import WandbCallback

# Ensure adapter modules register themselves
import src.algos  # noqa: F401
from src.algos.registry import get_algo
from src.callbacks.logging_callback import LoggingCallback
from src.envs.factory import make_eval_env, make_vec_env
from src.exploration.schedules import build_schedule
from src.utils.seeding import make_run_name, save_run_metadata, set_seed_everything

log = logging.getLogger(__name__)


def _resolve_wandb_group(cfg: DictConfig) -> str:
    if cfg.wandb.group is not None:
        return str(cfg.wandb.group)
    if HydraConfig.initialized():
        hcfg = HydraConfig.get()
        mode = getattr(hcfg, "mode", None)
        if mode is not None and "MULTIRUN" in str(mode):
            return str(hcfg.job.name)
    return make_run_name(cfg)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    set_seed_everything(cfg)
    save_run_metadata(output_dir)

    run_name = make_run_name(cfg)
    group = _resolve_wandb_group(cfg)
    tags = list(cfg.wandb.tags) if cfg.wandb.tags else []
    tags = list(
        {*tags, str(cfg.algorithm.name), str(cfg.env.obs_type), str(cfg.exploration.type)}
    )

    wandb_init_kwargs: dict = dict(
        project=cfg.wandb.project,
        config=OmegaConf.to_container(cfg, resolve=True),
        group=group,
        tags=tags,
        name=run_name,
        dir=str(output_dir),
        sync_tensorboard=True,
        mode=str(cfg.wandb.mode),
    )
    if cfg.wandb.entity is not None:
        wandb_init_kwargs["entity"] = str(cfg.wandb.entity)

    run = wandb.init(**wandb_init_kwargs)
    log.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))
    log.info("Run name=%s output_dir=%s", run_name, output_dir)

    vec_env, policy = make_vec_env(cfg)
    eval_env = make_eval_env(cfg)

    adapter = get_algo(str(cfg.algorithm.name))
    model = adapter.build_model(vec_env, cfg, policy=policy)

    schedule_fn = build_schedule(cfg.exploration)
    adapter.apply_exploration_schedule(model, schedule_fn)

    callbacks: list = [
        LoggingCallback(
            schedule_fn=schedule_fn,
            mode=adapter.exploration_mode,
            log_interval=int(cfg.training.log_interval),
        ),
        EvalCallback(
            eval_env,
            best_model_save_path=str(output_dir / "best_model"),
            log_path=str(output_dir / "eval"),
            eval_freq=max(int(cfg.training.eval_freq) // int(cfg.training.n_envs), 1),
            n_eval_episodes=int(cfg.training.n_eval_episodes),
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=max(int(cfg.training.save_freq) // int(cfg.training.n_envs), 1),
            save_path=str(output_dir / "checkpoints"),
            name_prefix=run_name,
        ),
    ]
    if str(cfg.wandb.mode) != "disabled":
        callbacks.append(
            WandbCallback(
                model_save_path=str(output_dir / "wandb_models"),
                verbose=2,
            )
        )

    model.learn(
        total_timesteps=int(cfg.training.total_timesteps),
        callback=CallbackList(callbacks),
        progress_bar=True,
    )

    final_path = output_dir / "final_model"
    model.save(str(final_path))
    log.info("Saved final model to %s", final_path)

    vec_env.close()
    eval_env.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
