import numpy as np
from numpy.typing import NDArray
from aux import ReLU, sigmoid

ArrayF64 = NDArray[np.float64]


class MyFFNN:
    """FFNN with one hidden layer of h nodes, d as input
    dimension, ReLU as activation function and sigmoid output"""

    def __init__(self, h: int, d: int, seed: int, step: float, l: float, updates: int = 1000, DEBUG: int = 0):
        self.h = h
        self.d = d
        self.seed = seed
        self.step = step
        self.updates = updates
        self.l = l
        self.DEBUG = DEBUG

        rng = np.random.default_rng(seed)

        self.w1: ArrayF64 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
        self.b1: ArrayF64 = np.zeros((h, 1), dtype=float)

        self.w2: ArrayF64 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
        self.b2: ArrayF64 = np.zeros((1, 1), dtype=float)

    def forward(self, X_col: ArrayF64) -> tuple[ArrayF64, ArrayF64]:
        """Given the samples matrix (d, n), returns the logits of the nodes
        (no sigmoid applied yet) as z1, z2"""
        assert X_col.ndim == 2 and X_col.shape[0] == self.d, f"Invalid X_col shape: {X_col.shape}"
        n = X_col.shape[1]

        z1 = (self.w1 @ X_col) + self.b1
        z2 = (self.w2 @ ReLU(z1)) + self.b2

        assert z1.shape == (self.h, n), f"Invalid z1 shape: {z1.shape}"
        assert z2.shape == (1, n), f"Invalid z2 shape: {z2.shape}"
        return z1, z2

    def backprop(self, X_col: ArrayF64, z1: ArrayF64, z2: ArrayF64, Y_row: ArrayF64) -> dict[str, ArrayF64]:
        """Given the inputs (d, n), logits, and labels (1, n), calculates the
        mean gradients of w1, b1, w2, b2"""
        n = X_col.shape[1]
        assert Y_row.shape == (1, n), f"Invalid Y_row shape: {Y_row.shape}"

        delta_2 = sigmoid(z2) - Y_row
        assert delta_2.shape == (1, n), f"Invalid delta_2 shape: {delta_2.shape}"

        delta_1 = (self.w2.T @ delta_2) * np.where(z1 > 0, 1.0, 0.0)
        assert delta_1.shape == (self.h, n), f"Invalid delta_1 shape: {delta_1.shape}"

        gw1 = (delta_1 @ X_col.T) / n + 2.0 * self.l * self.w1
        gb1 = np.mean(delta_1, axis=1, keepdims=True)
        gw2 = (delta_2 @ ReLU(z1).T) / n + 2.0 * self.l * self.w2
        gb2 = np.mean(delta_2, axis=1, keepdims=True)

        assert gw1.shape == self.w1.shape, f"gw1 shape {gw1.shape} != w1 {self.w1.shape}"
        assert gb1.shape == self.b1.shape, f"gb1 shape {gb1.shape} != b1 {self.b1.shape}"
        assert gw2.shape == self.w2.shape, f"gw2 shape {gw2.shape} != w2 {self.w2.shape}"
        assert gb2.shape == self.b2.shape, f"gb2 shape {gb2.shape} != b2 {self.b2.shape}"

        return {
            "gw1": gw1,
            "gb1": gb1,
            "gw2": gw2,
            "gb2": gb2,
        }

    def GD(self, gw1: ArrayF64, gb1: ArrayF64, gw2: ArrayF64, gb2: ArrayF64) -> None:
        """Updates the parameters with GD"""
        self.w1 = self.w1 - self.step * gw1
        self.w2 = self.w2 - self.step * gw2
        self.b1 = self.b1 - self.step * gb1
        self.b2 = self.b2 - self.step * gb2

    def train(self, X: ArrayF64, Y: ArrayF64) -> None:
        """Given the samples (n, d) and labels (n,), executes forward+backprop
        and updates the parameters using full-batch GD"""
        X_col = np.array(X, copy=True).T                # shape: (d, n)
        Y_row = np.array(Y, copy=True).reshape(1, -1)   # shape: (1, n)

        for u in range(self.updates):
            z1, z2 = self.forward(X_col)
            grads = self.backprop(X_col, z1, z2, Y_row)

            # Stop training if non-finite gradients are encountered (Section 5)
            if not all(np.isfinite(g).all() for g in grads.values()):
                break

            self.GD(grads["gw1"], grads["gb1"], grads["gw2"], grads["gb2"])

            if u == 0 or (u + 1) % 10 == 0:
                # RECORD LOSS
                if self.DEBUG:
                    self._print_params(step_label=f"Update {u + 1}")

    def predict_proba(self, X: ArrayF64) -> ArrayF64:
        """Given samples (n, d), returns predicted probabilities of shape (n,)"""
        assert X.ndim == 2 and X.shape[1] == self.d, f"Invalid X shape: {X.shape}"
        _, z2 = self.forward(X.T)
        probs = sigmoid(z2).ravel()
        assert probs.shape == (X.shape[0],), f"Invalid probs shape: {probs.shape}"
        return probs

    def predict(self, X: ArrayF64) -> NDArray[np.int64]:
        """Given samples (n, d), returns binary class predictions in {0, 1} of shape (n,)"""
        probs = self.predict_proba(X)
        preds = (probs >= 0.5).astype(np.int64)
        assert preds.shape == (X.shape[0],), f"Invalid preds shape: {preds.shape}"
        return preds