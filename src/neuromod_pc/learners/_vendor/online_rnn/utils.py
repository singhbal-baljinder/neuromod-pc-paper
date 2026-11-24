"""The three helpers of vanilla-rtrl's utils.py that the learning algorithms use (copied verbatim)."""

import numpy as np


def norm(z):
    """Computes the L2 norm of a numpy array."""

    return np.sqrt(np.sum(np.square(z)))


def clip_norm(z, max_norm=1.0):
    """Clips the norm of an array"""

    if norm(z) > max_norm:
        z = z * (max_norm / norm(z))

    return z


def split_weight_matrix(A, sizes, axis=1):
    """Splits a weight matrix along the specified axis (0 for row, 1 for
    column) into a list of sub arrays of size specified by 'sizes'."""

    idx = [0] + np.cumsum(sizes).tolist()
    if axis == 1:
        ret = [np.squeeze(A[:, idx[i]:idx[i + 1]]) for i in range(len(idx) - 1)]
    elif axis == 0:
        ret = [np.squeeze(A[idx[i]:idx[i + 1], :]) for i in range(len(idx) - 1)]
    return ret
