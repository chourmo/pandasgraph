import numpy as np
import pandas as pd
import scipy.sparse as ss




def missing_values(
    arr: np.ndarray, start: int, stop: int, step: int = 1, assume_unique: bool = False
) -> np.ndarray:
    """
    Return the values present in the range(start, stop, step) but missing from arr.
    """
    arr = np.asarray(arr)
    expected = np.arange(start, stop, step)
    return np.setdiff1d(expected, arr, assume_unique=assume_unique)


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
