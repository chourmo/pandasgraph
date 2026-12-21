"""Deprecation warnings of pandasgraph"""

from __future__ import annotations

from pandasgraph._warnings import warn


class PandasGraphDeprecationWarning(DeprecationWarning):
    """Warning for a pandasgraph name or argument that is deprecated, and
    removed in a later major version."""


def deprecated(message: str, removed_in: str = "2.0") -> None:
    """Warn that something is deprecated, pointing at the first caller
    outside pandasgraph"""
    warn(
        f"{message}: the old form is removed in pandasgraph {removed_in}",
        PandasGraphDeprecationWarning,
    )
