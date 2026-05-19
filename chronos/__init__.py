"""Chronos: causal-inference framework for control algorithm improvement.

Top-level public API. Most users only need:

>>> from chronos import Chronos, register_algorithm

For finer-grained access, import from the submodules directly.
"""
from chronos.framework import Chronos
from chronos.utils.registry import register_algorithm, get_algorithm

__version__ = "0.1.0"

__all__ = [
    "Chronos",
    "register_algorithm",
    "get_algorithm",
    "__version__",
]
