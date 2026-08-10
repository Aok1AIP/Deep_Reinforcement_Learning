"""Environment wrappers for MiniGrid observation handling."""

from __future__ import annotations

import gymnasium as gym
from gymnasium.wrappers import ResizeObservation
from minigrid.wrappers import FlatObsWrapper, ImgObsWrapper

__all__ = ["FlatObsWrapper", "ImgObsWrapper", "apply_obs_wrapper"]

# NatureCNN (SB3 CnnPolicy) expects Atari-scale inputs; MiniGrid tiles are 7×7.
IMAGE_RESIZE_SHAPE = (84, 84)


def apply_obs_wrapper(env: gym.Env, obs_type: str) -> gym.Env:
    """Apply the observation wrapper corresponding to ``obs_type``."""
    if obs_type == "image":
        env = ImgObsWrapper(env)
        # Upsample so NatureCNN kernels (8×8, …) fit the observation.
        return ResizeObservation(env, IMAGE_RESIZE_SHAPE)
    if obs_type == "state":
        return FlatObsWrapper(env)
    raise ValueError(f"Unknown obs_type: {obs_type!r}. Expected 'state' or 'image'.")
