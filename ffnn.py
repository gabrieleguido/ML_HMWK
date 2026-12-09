import numpy as np
from numpy.typing import NDArray
from aux import ReLU, sigmoid, BCE

ArrayF64 = NDArray[np.float64]


class MyFFNN:
    """FFNN with one hidden layer of h nodes, d as input
    dimension, ReLU as activation function and sigmoid output"""

    def __init__(
        self,
        h: int,
        d: int,
        seed: int,
        l: float,
        step: float = 0.05,
        updates: int = 1000,
        DEBUG: int = 0,
    ):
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

    def compute_loss(self, z2: ArrayF64, Y_row: ArrayF64) -> float:
        """Computes regularized binary cross-entropy loss from output logits z2 (1, n)."""
        bce = float(np.mean(BCE(z2, Y_row)))
        reg = self.l * float(np.sum(self.w1 ** 2) + np.sum(self.w2 ** 2))
        return bce + reg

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

    def train(self, X: ArrayF64, Y: ArrayF64) -> ArrayF64:
        """Given the samples (n, d) and labels (n,), executes forward+backprop
        and updates the parameters using full-batch GD, returning recorded losses
        at initialization (step 0) and every 10 updates."""
        X_col = np.array(X, copy=True).T                # shape: (d, n)
        Y_row = np.array(Y, copy=True).reshape(1, -1)   # shape: (1, n)
        loss_history: list[float] = []

        # Record loss at initialization (before any updates)
        _, z2_init = self.forward(X_col)
        init_loss = self.compute_loss(z2_init, Y_row)
        if not np.isfinite(init_loss):
            raise FloatingPointError(f"Non-finite initial loss ({init_loss}).")
        loss_history.append(init_loss)

        # Training loop and loss recording every 10 updates
        for u in range(self.updates):
            z1, z2 = self.forward(X_col)
            grads = self.backprop(X_col, z1, z2, Y_row)

            # Raise an error if non-finite gradients are encountered
            if not all(np.isfinite(g).all() for g in grads.values()):
                raise FloatingPointError(f"Non-finite gradients encountered at update {u + 1}.")

            self.GD(grads["gw1"], grads["gb1"], grads["gw2"], grads["gb2"])

            if (u + 1) % 10 == 0:
                _, z2_post = self.forward(X_col)
                current_loss = self.compute_loss(z2_post, Y_row)

                # Raise an error if non-finite loss is encountered
                if not np.isfinite(current_loss):
                    raise FloatingPointError(f"Non-finite loss ({current_loss}) encountered at update {u + 1}.")

                loss_history.append(current_loss)
                if self.DEBUG:
                    self._print_params(step_label=f"Update {u + 1}")

        return np.array(loss_history, dtype=np.float64)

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