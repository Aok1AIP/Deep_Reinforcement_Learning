"""Import adapters so ``@register_algo`` side effects populate the registry."""

from src.algos import a2c_adapter as a2c_adapter  # noqa: F401
from src.algos import dqn_adapter as dqn_adapter  # noqa: F401
from src.algos import ppo_adapter as ppo_adapter  # noqa: F401
from src.algos.registry import ALGO_REGISTRY, get_algo, register_algo

__all__ = ["ALGO_REGISTRY", "get_algo", "register_algo"]
