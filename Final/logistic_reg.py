import numpy as np
from numpy.typing import NDArray
from aux import sigmoid, BCE

ArrayF64 = NDArray[np.float64]


class LogReg:
    def __init__(self, d: int, l: float, step: float = 0.1, updates: int = 1000):
        self.theta: ArrayF64 = np.zeros((d,), dtype=np.float64)
        self.b: float = 0.0
        self.l = l
        self.step = step
        self.updates = updates

        # Gradients
        self.gt: ArrayF64 = np.zeros((d,), dtype=np.float64)
        self.gb: float = 0.0

    def forward(self, X: ArrayF64) -> ArrayF64:
        """Returns raw logits z = X @ theta + b of shape (n,)."""
        return X @ self.theta + self.b

    def compute_loss(self, z: ArrayF64, Y: ArrayF64) -> float:
        """Computes regularized binary cross-entropy loss from logits z (n,)."""
        bce = float(np.mean(BCE(z, Y)))
        reg = self.l * float(np.sum(self.theta ** 2))
        return bce + reg

    def predict_proba(self, X: ArrayF64) -> ArrayF64:
        """Given samples (n, d), returns predicted probabilities of shape (n,)."""
        return sigmoid(self.forward(X))

    def predict(self, X: ArrayF64) -> NDArray[np.int64]:
        """Given samples (n, d), returns binary predictions in {0, 1} of shape (n,)."""
        probs = self.predict_proba(X)
        return (probs >= 0.5).astype(np.int64)

    def GD(self) -> None:
        self.theta = self.theta - self.step * self.gt
        self.b = self.b - self.step * self.gb

    def train(self, X: ArrayF64, Y: ArrayF64) -> ArrayF64:
        """Executes full-batch GD for `self.updates` steps, recording regularized loss
        at initialization and every 10 updates."""
        n = X.shape[0]
        loss_history: list[float] = []

        init_loss = self.compute_loss(self.forward(X), Y)
        if not np.isfinite(init_loss):
            raise FloatingPointError(f"Non-finite initial loss ({init_loss}) in LogReg.")
        loss_history.append(init_loss)

        for u in range(self.updates):
            z = self.forward(X)
            error = sigmoid(z) - Y  # shape: (n,)

            self.gt = (X.T @ error) / n + 2.0 * self.l * self.theta
            self.gb = float(np.mean(error))

            if not (np.isfinite(self.gt).all() and np.isfinite(self.gb)):
                raise FloatingPointError(f"Non-finite gradients in LogReg at update {u + 1}.")

            self.GD()

            if (u + 1) % 10 == 0:
                current_loss = self.compute_loss(self.forward(X), Y)
                if not np.isfinite(current_loss):
                    raise FloatingPointError(f"Non-finite loss ({current_loss}) in LogReg at update {u + 1}.")
                loss_history.append(current_loss)

        return np.array(loss_history, dtype=np.float64)