"""
Game module for FootsiesGym.
"""

import importlib

from . import constants

__all__ = ["constants", "footsies_game"]


def __getattr__(name):
    # ``footsies_game`` is the gRPC client of the Unity backend. It loads on
    # first use, so the C backend works where gRPC is not installed (a browser).
    if name == "footsies_game":
        return importlib.import_module(".footsies_game", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
