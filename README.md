# Deep Reinforcement Learning — MiniGrid experiment framework
#
# SB3 + Hydra + wandb. See design.md for architecture details.
#
# Quick start (wandb off):
#   uv sync
#   uv run python src/train.py wandb.mode=disabled
#
# Examples:
#   uv run python src/train.py algorithm=ppo exploration=exponential
#   uv run python src/train.py env=minigrid_image
#   uv run python src/train.py -m algorithm=dqn,ppo exploration=linear,constant seed=1,2,3
