import numpy as np
from normalize_data import load_all_preprocessed
from ffnn import MyFFNN
from aux import sigmoid, BCE

# --- CONFIGURAZIONE DEBUG ---
DEBUG = 0  # Imposta a 1 per stampare pesi e bias, 0 per disattivare


def evaluate(model: MyFFNN, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Calcola loss media (BCE + L2) e accuracy su uno split."""
    n, d = X.shape
    total_bce = 0.0
    correct = 0

    for i in range(n):
        xi = X[i].reshape(d, 1)
        yi = y[i]
        _, z2 = model.forward(xi)

        # Calcolo BCE evitando log(0)
        z2_clipped = np.clip(z2[0, 0], -50.0, 50.0)
        total_bce += float(BCE(z2_clipped, yi))

        pred = 1 if sigmoid(z2[0, 0]) >= 0.5 else 0
        if pred == yi:
            correct += 1

    reg = model.l * (np.sum(model.w1 ** 2) + np.sum(model.w2 ** 2))
    mean_loss = (total_bce / n) + reg
    accuracy = correct / n
    return mean_loss, accuracy


if __name__ == "__main__":
    # 1. Caricamento dati preprocessati
    datasets = load_all_preprocessed()
    data = datasets["linear"]

    # Usiamo solo i primi 300 esempi di training per avere un riscontro istantaneo
    X_sub = data["X_train"][:300]
    y_sub = data["y_train"][:300]
    X_val = data["X_val"]
    y_val = data["y_val"]

    # 2. Inizializzazione rete passando il flag globale DEBUG
    nn = MyFFNN(h=8, d=2, seed=42, step=0.1, l=1e-4, updates=100, DEBUG=DEBUG)

    # 3. Metriche PRIMA del training
    loss_before, acc_before = evaluate(nn, X_val, y_val)
    print(f"\n[PRIMA] Val Loss: {loss_before:.4f} | Val Accuracy: {acc_before * 100:.2f}%")

    # 4. Addestramento rapido (100 update)
    nn.train(X_sub, y_sub)

    # 5. Metriche DOPO il training
    loss_after, acc_after = evaluate(nn, X_val, y_val)
    print(f"\n[DOPO]  Val Loss: {loss_after:.4f} | Val Accuracy: {acc_after * 100:.2f}%")