"""Lightweight registry for plug-in control algorithms.

Algorithms register themselves via the ``@register_algorithm("name")`` decorator;
the framework looks them up by name when running experiments and CIP analysis.
"""
from __future__ import annotations

from typing import Callable, Dict, Type

_REGISTRY: Dict[str, Type] = {}


def register_algorithm(name: str) -> Callable[[Type], Type]:
    """Decorator that registers a class under ``name``.

    >>> @register_algorithm("bba")
    ... class BBA:
    ...     pass
    """

    def _wrap(cls: Type) -> Type:
        key = name.lower()
        if key in _REGISTRY and _REGISTRY[key] is not cls:
            raise ValueError(f"Algorithm '{key}' already registered to {_REGISTRY[key]!r}")
        _REGISTRY[key] = cls
        cls._chronos_name = key  # type: ignore[attr-defined]
        return cls

    return _wrap


def get_algorithm(name: str) -> Type:
    """Retrieve a registered algorithm class by name."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(
            f"Algorithm '{name}' is not registered. "
            f"Known algorithms: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key]


def list_algorithms() -> Dict[str, Type]:
    """Return a copy of the registry mapping name -> class."""
    return dict(_REGISTRY)
