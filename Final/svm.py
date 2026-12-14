import numpy as np
from numpy.typing import NDArray
from sklearn.svm import SVC

ArrayF64 = NDArray[np.float64]


class MySVM:
    """Linear Soft-Margin SVM binary classifier wrapping sklearn.svm.SVC(kernel='linear')."""

    def __init__(self, d: int, C: float = 1.0, random_state: int | None = None):
        self.d = d
        self.C = C
        self.random_state = random_state
        self.model = SVC(kernel="linear", C=C, random_state=random_state)

        self.w: ArrayF64 = np.zeros((d,), dtype=np.float64)
        self.b: float = 0.0
        self.n_support_vectors: int = 0

    def train(self, X: ArrayF64, Y: ArrayF64) -> None:
        """Fits the linear SVM on training samples X of shape (n, d) and labels Y of shape (n,)."""
        self.model.fit(X, Y.astype(np.int64))

        self.w = np.asarray(self.model.coef_[0], dtype=np.float64)
        self.b = float(self.model.intercept_[0])
        self.n_support_vectors = int(np.sum(self.model.n_support_))

    def decision_function(self, X: ArrayF64) -> ArrayF64:
        """Returns signed distances w^T x + b from the separating hyperplane of shape (n,)."""
        return np.asarray(self.model.decision_function(X), dtype=np.float64)

    def predict(self, X: ArrayF64) -> NDArray[np.int64]:
        """Returns binary class predictions in {0, 1} of shape (n,)."""
        return np.asarray(self.model.predict(X), dtype=np.int64)