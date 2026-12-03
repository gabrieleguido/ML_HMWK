import numpy as np
from aux import ReLU, sigmoid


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

        self.w1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(h, d))
        self.sumgw1 = np.zeros((h, d), dtype=float)

        self.b1 = np.zeros((h, 1), dtype=float)
        self.sumgb1 = np.zeros((h, 1), dtype=float)

        self.w2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(1, h))
        self.sumgw2 = np.zeros((1, h), dtype=float)

        self.b2 = np.zeros((1, 1), dtype=float)
        self.sumgb2 = np.zeros((1, 1), dtype=float)

        if self.DEBUG:
            self._print_params(step_label="Init (step 0)")

    def _print_params(self, step_label: str):
        print(f"\n--- [DEBUG] {step_label} ---")
        print(f"w1:\n{self.w1}")
        print(f"b1:\n{self.b1}")
        print(f"w2:\n{self.w2}")
        print(f"b2:\n{self.b2}")
        print("-" * 30)

    def forward(self, xi):
        """Given the sample, it returns the logits of the nodes (no sigmoid
        applied yet) as z1,z2"""
        z1 = (self.w1 @ xi) + self.b1
        z2 = (self.w2 @ ReLU(z1)) + self.b2
        return z1, z2

    def backprop(self, xi, z1, z2, yi):
        """Given the input and the logits of the network it calculates the gradients, on a single 
         sample, of w1,b1,w2,b2"""
        delta_2 = sigmoid(z2) - yi
        delta_1 = (np.transpose(self.w2) @ delta_2) * (np.where(z1 > 0, 1, 0))
        return {
            "gw1": delta_1 @ np.transpose(xi) + 2 * self.l * self.w1,
            "gb1": delta_1,
            "gw2": delta_2 @ np.transpose(ReLU(z1)) + 2 * self.l * self.w2,
            "gb2": delta_2
        }

    def GD(self, gw1, gb1, gw2, gb2):
        """Updates the parameters with GD"""
        self.w1 = self.w1 - self.step * gw1
        self.w2 = self.w2 - self.step * gw2
        self.b1 = self.b1 - self.step * gb1
        self.b2 = self.b2 - self.step * gb2

    def train(self, X, Y):
        """Given the samples and labels, it executes the forward+backprop in the network
        and updates the parameters using GD"""
        X_samples = np.array(X, copy=True)
        Y_labels = np.array(Y, copy=True)
        n, d = X_samples.shape

        for u in range(self.updates):
            self.sumgw1.fill(0.0)
            self.sumgb1.fill(0.0)
            self.sumgw2.fill(0.0)
            self.sumgb2.fill(0.0)
            for i in range(n):
                xi = X_samples[i].reshape(d, 1)
                yi = np.array(Y_labels[i])
                zi1, zi2 = self.forward(xi)
                gi = self.backprop(xi, zi1, zi2, yi)
                self.sumgw1 += gi["gw1"]
                self.sumgb1 += gi["gb1"]
                self.sumgw2 += gi["gw2"]
                self.sumgb2 += gi["gb2"]
            self.GD(self.sumgw1 / n, self.sumgb1 / n, self.sumgw2 / n, self.sumgb2 / n)

            if u == 0 or (u + 1) % 10 == 0:
                # RECORD LOSS
                if self.DEBUG:
                    self._print_params(step_label=f"Update {u + 1}")