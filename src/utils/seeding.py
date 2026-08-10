"""Reproducibility helpers: seeding and run metadata."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from omegaconf import DictConfig
from stable_baselines3.common.utils import set_random_seed


TRACKED_PACKAGES = [
    "stable-baselines3",
    "sb3-contrib",
    "gymnasium",
    "minigrid",
    "hydra-core",
    "wandb",
    "torch",
    "numpy",
]


def set_seed_everything(cfg: DictConfig) -> None:
    """Seed Python / NumPy / Torch and optionally enable deterministic algorithms."""
    seed = int(cfg.seed)
    set_random_seed(seed, using_cuda=torch.cuda.is_available())
    if bool(cfg.training.deterministic_torch):
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def save_run_metadata(output_dir: Path) -> None:
    """Persist git hash + dependency versions next to Hydra's resolved config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "git_commit": get_git_commit_hash(),
        "packages": get_package_versions(),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def make_run_name(cfg: DictConfig) -> str:
    """``{algorithm}_{env}_{obs_type}_{exploration}_{seed}``."""
    env_id = str(cfg.env.id).replace("/", "-")
    return (
        f"{cfg.algorithm.name}_{env_id}_{cfg.env.obs_type}_"
        f"{cfg.exploration.type}_{cfg.seed}"
    )
