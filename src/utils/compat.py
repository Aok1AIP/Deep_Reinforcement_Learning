"""Workarounds for third-party libs on newer Python versions."""

from __future__ import annotations

import argparse
import sys


def patch_hydra_for_python314() -> None:
    """Hydra 1.3 ``LazyCompletionHelp`` breaks Python 3.14 argparse validation.

    Upstream fix lives on hydra ``main`` (facebookresearch/hydra#3121) but is not
    in the PyPI 1.3.x release yet. Safe to remove once a compatible release ships.
    """
    if sys.version_info < (3, 14):
        return
    # Disable the new help-string membership check for the process lifetime.
    argparse.ArgumentParser._check_help = lambda self, action: None  # type: ignore[method-assign]
