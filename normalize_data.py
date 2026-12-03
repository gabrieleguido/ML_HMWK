from pathlib import Path
from ffnn import MyFFNN
import numpy as np
from numpy.typing import NDArray

ArrayF64 = NDArray[np.float64]

DEBUG = 1


def preprocess_dataset(filepath: Path) -> dict[str, np.ndarray]:
    """Loads an .npz dataset and performs training-only preprocessing."""
    with np.load(filepath, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]

    mu = np.mean(X_train, axis=0)
    s = np.std(X_train, axis=0, ddof=0)
    s = np.where(s == 0, 1.0, s)

    X_train_norm = (X_train - mu) / s
    X_val_norm = (X_val - mu) / s
    X_test_norm = (X_test - mu) / s

    return {
        "X_train": X_train_norm,
        "y_train": y_train,
        "X_val": X_val_norm,
        "y_val": y_val,
        "X_test": X_test_norm,
        "y_test": y_test,
        "mu": mu,
        "s": s,
    }


def sanity_check(datasets: dict[str, dict[str, np.ndarray]]) -> None:
    """Verifies split shapes, finite values, labels in {0, 1}, and training set standardization."""
    print("\n--- [START] Running dataset & preprocessing sanity checks (Section 4.1) ---")
    expected_sizes = {"train": 6000, "val": 2000, "test": 1000}

    for name, splits in datasets.items():
        for split_name, n_expected in expected_sizes.items():
            X = splits[f"X_{split_name}"]
            y = splits[f"y_{split_name}"]

            # 1. Check split shapes
            assert X.shape == (n_expected, 2), f"[{name}] Invalid {split_name} X shape: {X.shape}"
            assert y.shape == (n_expected,), f"[{name}] Invalid {split_name} y shape: {y.shape}"

            # 2. Check finite values (no NaNs or infs)
            assert np.isfinite(X).all(), f"[{name}] {split_name} X contains non-finite values"
            assert np.isfinite(y).all(), f"[{name}] {split_name} y contains non-finite values"

            # 3. Check labels strictly in {0, 1}
            unique_labels = set(np.unique(y))
            assert unique_labels.issubset({0, 1}), f"[{name}] Invalid {split_name} labels: {unique_labels}"

        # 4. Check mean ~ 0 and std ~ 1 on the preprocessed training set
        X_train = splits["X_train"]
        train_mean = X_train.mean(axis=0)
        train_std = X_train.std(axis=0, ddof=0)

        assert np.allclose(train_mean, 0.0, atol=1e-12), f"[{name}] Non-zero training mean: {train_mean}"
        assert np.allclose(train_std, 1.0, atol=1e-12), f"[{name}] Non-unit training std: {train_std}"

        print(
            f"[{name.upper()}] Checks passed | "
            f"Train mean: {train_mean}, Train std: {train_std}"
        )


def check_ffnn_implementation(
    X_sample: ArrayF64,
    y_sample: ArrayF64,
    h: int,
    seed: int,
    step: float,
    n_check: int = 5,
    debug: bool = True,
) -> dict[str, float | dict[str, tuple[int, ...]]]:
    """
    Verifies Section 4.2 requirements using a local MyFFNN instance:
    1. Compares vectorized predictions on a mini-batch against
       individual single-sample predictions collected into a NumPy array.
    2. Runs backprop (which internally asserts gradient shapes) and returns
       the verified shapes for reporting.
    """
    print(f"\n--- [START] Running FFNN implementation check (Section 4.2 | n={n_check}, h={h}, seed={seed}) ---")
    d = X_sample.shape[1]
    model = MyFFNN(h=h, d=d, seed=seed, step=step, l=1e-3)

    X_sub = X_sample[:n_check]  # shape: (n_check, d)
    y_sub = y_sample[:n_check]  # shape: (n_check,)

    # 1. Vectorized predictions on the entire mini-batch
    probs_batch = model.predict_proba(X_sub)
    preds_batch = model.predict(X_sub)

    # 2. Individual predictions one example at a time, collected into arrays
    probs_single = np.array(
        [model.predict_proba(X_sub[i : i + 1])[0] for i in range(n_check)],
        dtype=np.float64,
    )
    preds_single = np.array(
        [model.predict(X_sub[i : i + 1])[0] for i in range(n_check)],
        dtype=np.int64,
    )

    # Direct array-to-array comparison
    max_prob_diff = float(np.max(np.abs(probs_batch - probs_single)))

    assert np.allclose(probs_batch, probs_single, atol=1e-12), (
        f"Probability mismatch between batch and single evaluation: {max_prob_diff}"
    )
    assert np.array_equal(preds_batch, preds_single), (
        f"Class prediction mismatch: {preds_batch} != {preds_single}"
    )

    # 3. Trigger backprop to run its internal shape assertions and collect shapes
    X_batch_col = X_sub.T
    Y_batch_row = y_sub.reshape(1, -1)
    z1_batch, z2_batch = model.forward(X_batch_col)
    grads = model.backprop(X_batch_col, z1_batch, z2_batch, Y_batch_row)

    grad_shapes = {name: grad.shape for name, grad in grads.items()}

    if debug:
        print(f"  Probs batch : {probs_batch}")
        print(f"  Probs single: {probs_single}")
        print(f"  Preds batch : {preds_batch}")
        print(f"  Preds single: {preds_single}")

    print(f"[FFNN CHECK] Gradient shapes verified: {grad_shapes}")
    print(f"[FFNN CHECK] Passed | Max prob diff (batch vs single): {max_prob_diff:.2e}")

    return {
        "max_prob_diff": max_prob_diff,
        "grad_shapes": grad_shapes,
    }


def load_all_preprocessed() -> dict[str, dict[str, np.ndarray]]:
    """Returns a dictionary containing all preprocessed datasets."""
    data_dir = Path(__file__).resolve().parent / "data"
    datasets = {}

    for name in ("linear", "xor", "circles"):
        datasets[name] = preprocess_dataset(data_dir / f"{name}.npz")

    sanity_check(datasets)
    return datasets