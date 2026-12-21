"""Warnings that point at the code calling pandasgraph"""

from __future__ import annotations

import os
import sys
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _in_package(frame) -> bool:
    return os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE_DIR)


def warn(message: str, category: type[Warning] = UserWarning) -> None:
    """warnings.warn, at the first caller outside pandasgraph: a fixed
    stacklevel points inside pandasgraph when the call goes through more
    functions, such as a decorator or another method"""
    level = 1
    frame = sys._getframe(0)
    while frame is not None and _in_package(frame):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
