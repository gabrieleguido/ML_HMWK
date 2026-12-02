from pathlib import Path
import numpy as np


def preprocess_dataset(filepath: Path) -> dict[str, np.ndarray]:
    """Carica un dataset .npz ed esegue il training-only preprocessing."""
    with np.load(filepath, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]
        X_test = data["X_test"]
        y_test = data["y_test"]

    # Calcolo di media e deviazione standard solo sul training set (ddof=0)
    mu = np.mean(X_train, axis=0)
    s = np.std(X_train, axis=0, ddof=0)
    s = np.where(s == 0, 1.0, s)

    # Trasformazione dei tre split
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


def load_all_preprocessed() -> dict[str, dict[str, np.ndarray]]:
    """Restituisce un dizionario con tutti i dataset già preprocessati."""
    data_dir = Path(__file__).resolve().parent / "data"
    datasets = {}

    for name in ("linear", "xor", "circles"):
        datasets[name] = preprocess_dataset(data_dir / f"{name}.npz")

    return datasets

