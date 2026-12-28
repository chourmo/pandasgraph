"""Types of the public signatures."""

from typing import Any, Protocol


class ArrayLike(Protocol):
    """One-dimensional values taken by position: a list, a tuple or an array"""

    def __len__(self) -> int: ...

    def __getitem__(self, key: Any, /) -> Any: ...
