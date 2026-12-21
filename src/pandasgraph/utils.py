import numpy as np
import scipy.sparse as ss


def csr_to_source_target(csr: ss.csr_array) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct (source, target) index arrays from a CSR sparse structure.

    Returns
    -------
    source : np.ndarray
        Row indices repeated for each non-zero value.
    target : np.ndarray
        Column indices of non-zero values.
    """
    if not hasattr(csr, "indptr") or not hasattr(csr, "indices"):
        raise TypeError("Input must be a scipy CSR array/matrix.")

    source = np.repeat(np.arange(csr.shape[0], dtype=np.int64), np.diff(csr.indptr))
    target = csr.indices.astype(np.int64, copy=False)
    return source, target


def check_direction(direction: str) -> str:
    """direction, if it is "to" or "from" """
    if direction not in ("to", "from"):
        raise ValueError(f"direction must be 'to' or 'from', not {direction!r}")
    return direction
