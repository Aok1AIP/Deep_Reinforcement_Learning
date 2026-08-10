"""Algorithm registry: register adapters with ``@register_algo(name)``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from src.algos.base import BaseAlgoAdapter

ALGO_REGISTRY: dict[str, Type["BaseAlgoAdapter"]] = {}


def register_algo(name: str):
    """Decorator that registers an algorithm adapter under ``name``."""

    def wrapper(cls: Type["BaseAlgoAdapter"]) -> Type["BaseAlgoAdapter"]:
        if name in ALGO_REGISTRY:
            raise ValueError(f"Algorithm {name!r} is already registered")
        ALGO_REGISTRY[name] = cls
        return cls

    return wrapper


def get_algo(name: str) -> "BaseAlgoAdapter":
    if name not in ALGO_REGISTRY:
        known = ", ".join(sorted(ALGO_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown algorithm {name!r}. Registered: {known}")
    return ALGO_REGISTRY[name]()
