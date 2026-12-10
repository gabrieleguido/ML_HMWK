import numpy as np
from numpy.typing import NDArray

ArrayF64 = NDArray[np.float64]

def sigmoid(z):
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )

def ReLU(z):
    return np.maximum(0.0, z)

def BCE(z,y):
        """Given a score and a label, it returns the binary cross entropy+reg"""
        return -(y*np.log(sigmoid(z))+(1-y)*np.log(1-sigmoid(z)))


def phi_xor(X: ArrayF64) -> ArrayF64:
    """Applies the XOR feature map phi_xor(x) = (x1, x2, x1 * x2)^T to raw coordinates X of shape (n, 2)."""
    assert X.ndim == 2 and X.shape[1] == 2, f"Expected X of shape (n, 2), got {X.shape}"
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.column_stack((x1, x2, x1 * x2)).astype(np.float64)


def phi_circles(X: ArrayF64) -> ArrayF64:
    """Applies the circles feature map phi_circles(x) = (x1, x2, x1^2 + x2^2)^T to raw coordinates X of shape (n, 2)."""
    assert X.ndim == 2 and X.shape[1] == 2, f"Expected X of shape (n, 2), got {X.shape}"
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.column_stack((x1, x2, x1**2 + x2**2)).astype(np.float64)