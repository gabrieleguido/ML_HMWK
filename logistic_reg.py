import numpy as np
from numpy.typing import NDArray
from aux import sigmoid

ArrayF64 = NDArray[np.float64]


class LogReg:
    def __init__(self, d: int, l: float, step: float, updates: int = 1000):
        self.theta: ArrayF64 = np.zeros((d,), dtype=np.float64)
        self.b: float = 0.0
        self.l = l
        self.step = step
        self.updates = updates

        # Gradients
        self.gt: ArrayF64 = np.zeros((d,), dtype=np.float64)
        self.gb: float = 0.0

    def predict_proba(self, X: ArrayF64) -> ArrayF64:
        """Given samples (n, d), returns predicted probabilities of shape (n,)."""
        z = X @ self.theta + self.b
        return sigmoid(z)

    def predict(self, X: ArrayF64) -> NDArray[np.int64]:
        """Given samples (n, d), returns binary predictions in {0, 1} of shape (n,)."""
        probs = self.predict_proba(X)
        return (probs >= 0.5).astype(np.int64)

    def GD(self) -> None:
        self.theta = self.theta - self.step * self.gt
        self.b = self.b - self.step * self.gb

    def train(self, X: ArrayF64, Y: ArrayF64) -> None:
        n = X.shape[0]
        for u in range(self.updates):
            error = self.predict_proba(X) - Y  # shape: (n,)

            self.gt = (X.T @ error) / n + 2.0 * self.l * self.theta
            self.gb = float(np.mean(error))

            if not (np.isfinite(self.gt).all() and np.isfinite(self.gb)):
                break

            self.GD()