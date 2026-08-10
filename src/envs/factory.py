"""Environment factory: obs_type → wrapper + policy selection."""

from __future__ import annotations

import sys
from typing import Callable

import gymnasium as gym
import minigrid  # noqa: F401  # register MiniGrid envs
from omegaconf import DictConfig, OmegaConf
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecTransposeImage

from src.envs.wrappers import apply_obs_wrapper

POLICY_BY_OBS_TYPE = {
    "state": "MlpPolicy",
    "image": "CnnPolicy",
}


def _make_thunk(cfg: DictConfig, rank: int) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = gym.make(cfg.env.id)
        env = apply_obs_wrapper(env, cfg.env.obs_type)
        env = Monitor(env)
        seed = int(cfg.seed) + rank
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env

    return _init


# obs_type（観測タイプ）から対応するSB3のpolicy名（例: "MlpPolicy", "CnnPolicy"）を決定して返す関数
# 未知のobs_typeが指定された場合は例外を投げる
def resolve_policy(obs_type: str) -> str:
    if obs_type not in POLICY_BY_OBS_TYPE:
        raise ValueError(f"Unknown obs_type: {obs_type!r}")
    return POLICY_BY_OBS_TYPE[obs_type]


def _maybe_transpose_image(vec_env: VecEnv, obs_type: str) -> VecEnv:
    """Align eval env with SB3's automatic CHW transpose on image training envs."""
    if obs_type == "image":
        return VecTransposeImage(vec_env)
    return vec_env


def make_vec_env(cfg: DictConfig) -> tuple[VecEnv, str]:
    """Build a vectorized env and the matching SB3 policy class name.

    Returns
    -------
    vec_env, policy
        ``policy`` is derived solely from ``cfg.env.obs_type`` so that
        image/state mismatches cannot slip through config alone.
    """
    n_envs = int(cfg.training.n_envs)
    obs_type = str(cfg.env.obs_type)
    policy = resolve_policy(obs_type)

    thunks = [_make_thunk(cfg, rank=i) for i in range(n_envs)]
    if n_envs == 1:
        vec_env: VecEnv = DummyVecEnv(thunks) # 1つの環境を作成するためのヘルパー関数
    else:
        # macOS: spawn; Linux: forkserver for faster start
        start_method = "spawn" if sys.platform == "darwin" else "forkserver"
        vec_env = SubprocVecEnv(thunks, start_method=start_method) # 複数の環境を作成するためのヘルパー関数

    # resolve_policyで決定したポリシー（例: "MlpPolicy", "CnnPolicy"）をcfg.algorithm.policyに反映する
    # これにより学習時の環境仕様とSB3ポリシーのズレを防止する
    OmegaConf.set_struct(cfg.algorithm, False)  # OmegaConfのstruct（属性固定）を一旦解除
    cfg.algorithm.policy = policy               # ポリシーを設定

    return vec_env, policy


def make_eval_env(cfg: DictConfig) -> VecEnv:
    """Vectorized eval env (image obs get VecTransposeImage to match training)."""
    # Dedicated rank offset so eval seeding stays deterministic and distinct
    thunk = _make_thunk(cfg, rank=10_000)
    vec_env: VecEnv = DummyVecEnv([thunk])
    return _maybe_transpose_image(vec_env, str(cfg.env.obs_type))
