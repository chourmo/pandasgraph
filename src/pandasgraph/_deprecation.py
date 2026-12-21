"""Deprecations of the 0.x API, removed in 1.0"""

from __future__ import annotations

import functools
import os
import sys
import warnings

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


class PandasGraphDeprecationWarning(DeprecationWarning):
    """A pandasgraph name or argument removed in 1.0"""


def deprecated(message: str) -> None:
    """Warn that something is deprecated, pointing at the first caller
    outside pandasgraph"""
    level = 2
    frame = sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _PACKAGE_DIR
    ):
        frame = frame.f_back
        level += 1
    warnings.warn(
        f"{message}: the old form is removed in pandasgraph 1.0",
        PandasGraphDeprecationWarning,
        stacklevel=level,
    )


def keyword_only(positional: int, *names: str):
    """Accept, with a deprecation warning, the arguments of names given by
    position after the first positional ones (self or cls included), as in
    the 0.x signature"""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            extra = args[positional:]
            if extra:
                if len(extra) > len(names):
                    raise TypeError(
                        f"{func.__name__}() takes at most "
                        f"{positional + len(names)} positional arguments"
                    )
                given = names[: len(extra)]
                for name in given:
                    if name in kwargs:
                        raise TypeError(
                            f"{func.__name__}() got multiple values for {name!r}"
                        )
                deprecated(f"{func.__qualname__}: give {', '.join(given)} by keyword")
                kwargs.update(zip(given, extra, strict=True))
            return func(*args[:positional], **kwargs)

        return wrapper

    return decorator


def direction_of(direction: str, reverse: bool | None) -> str:
    """direction, or the one of the deprecated reverse"""
    if reverse is not None:
        deprecated("reverse is replaced by direction: reverse=True is direction='from'")
        return "from" if reverse else "to"
    if direction not in ("to", "from"):
        raise ValueError(f"direction must be 'to' or 'from', not {direction!r}")
    return direction
