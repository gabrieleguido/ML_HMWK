# From Linear Classifiers to Learned Representations

**Author:** Gabriele Guido  
**Course:** Machine Learning Homework  

This repository contains the modular Python/NumPy implementation, experimental pipeline, visualization script, and final report (`report.pdf`) comparing **$L_2$-regularized Logistic Regression**, a **one-hidden-layer ReLU Feed-Forward Neural Network (FFNN)**, and a **Linear Soft-Margin Support Vector Machine (SVM)** across three 2D binary classification tasks (`linear`, `xor`, and `circles`).

---

## Environment, Package Versions & Machine Information

### Software Environment & Package Versions
The experiments were executed inside a dedicated Miniconda environment (`your_env`) using **Python 3.12.3**. The core dependencies and exact versions (full list available in `requirements.txt`) are:

| Package | Version | Role |
| :--- | :--- | :--- |
| `python` | `3.12.3` | Runtime interpreter |
| `numpy` | `2.4.4` | Array operations, preprocessing, and from-scratch `LogReg` / `FFNN` |
| `scikit-learn` | `1.9.1` | Reference linear soft-margin `SVC` baseline |
| `scipy` | `1.18.1` | Backend numerical routines for `scikit-learn` |
| `matplotlib` | `3.11.2` | Decision boundary and training dynamics plots |

To recreate the environment using `conda` and `pip`:
```bash
conda create -n your_env python=3.12.3 -y
conda activate your_env
pip install -r requirements.txt
```

### Machine Information
* **OS & Architecture:** Ubuntu Linux (`Linux 7.0.0-44-generic x86_64`)
* **CPU:** Intel Core i5-7200U @ 2.50GHz (4 logical cores)
* **Memory:** 7.6 GiB RAM

---

## Repository Structure

```text
Final/
├── aux.py                             # Losses, metrics, activations, and feature maps (phi_xor, phi_circles)
├── data
│   ├── circles.npz                    # Noisy concentric circles dataset (4,000 / 2,000 / 2,000)
│   ├── DATASET.md                     # Dataset specification
│   ├── linear.npz                     # Linearly separable dataset (4,000 / 2,000 / 2,000)
│   ├── manifest.json                  # Dataset generation metadata
│   └── xor.npz                        # Noisy XOR dataset (4,000 / 2,000 / 2,000)
├── ffnn.py                            # From-scratch 1-hidden-layer ReLU FFNN (full-batch GD)
├── fig_decision_boundaries.pdf        # Vector figure: 2D decision regions & boundaries (Section 6.2)
├── fig_decision_boundaries.png        # High-DPI preview of decision boundaries
├── fig_training_curves_circles.pdf    # Vector figure: training curves on 'circles' (Sections 5.3 & 6.3)
├── fig_training_curves_circles.png    # High-DPI preview of training curves
├── generate_data.py                   # Script to regenerate the .npz datasets
├── load_data.py                       # Helper to load train/val/test splits
├── logistic_reg.py                    # From-scratch L2-regularized Logistic Regression (full-batch GD)
├── normalize_data.py                  # Training-only feature standardization (zero leakage)
├── plots.py                           # Generates both report figures from results.json
├── README.md                          # Project documentation and reproduction guide
├── report.pdf                         # Final report (models, verification, tables, figures, discussion)
├── requirements.txt                   # Exact Python package versions
├── svm.py                             # Linear Soft-Margin SVM wrapper (scikit-learn SVC)
└── test.py                            # Verification checks, hyperparameter sweeps, and experiment runner
```

---

## Reproducing All Experiments and Figures

Run all commands from inside the `Final/` directory with the `your_env` environment active (timings measured on the reference Intel Core i5-7200U CPU):

1. **Run sanity checks, hyperparameter sweeps, and held-out evaluations** *(total wall-clock runtime: `1m 10.5s` / `~70.5 s`)*:
   ```bash
   python test.py
   ```
   Verifies split shapes, training-only standardization moments, batch vs. single-sample forward equivalence, and finite-difference gradients before executing all grid searches and writing `results.json`. Per-model training times for the selected configurations range from `0.04 s`–`0.98 s` (`Linear SVM`), `0.47 s`–`0.60 s` (`LogReg` / `Mapped LogReg`), to `0.77 s`–`2.04 s` per seed (`ReLU FFNN`, 1,000 updates including diagnostics every 10 steps).

2. **Generate the figures included in `report.pdf`:**
   ```bash
   python plots.py
   ```
   Reads `results.json` and exports `fig_decision_boundaries.pdf`/`.png` (Section 6.2) and `fig_training_curves_circles.pdf`/`.png` (Sections 5.3 & 6.3).

---

## Experimental Protocol & Reproducibility Notes

* **Zero Data Leakage:** Feature means $\mu_{\text{train}}$ and standard deviations $s_{\text{train}}$ (`ddof=0`) are computed exclusively on the training split ($n = 4{,}000$) and applied unchanged to validation ($n = 2{,}000$) and test ($n = 2{,}000$) splits.
* **Fixed Optimization Budgets:** `LogReg` ($\eta = 0.1$, zero initialization) and `ReLU FFNN` ($\eta = 0.05$, scaled normal initialization) are trained for `1,000` full-batch gradient updates with unregularized intercept/bias parameters.
* **Random Seeds:** All neural network runs use fixed seeds `{0, 1, 2}` and are reported as $\text{mean} \pm \text{sample std}$ (`ddof=1`). Decision boundary plots display seed `0` as specified in Section 6.2.
* **Model Selection:** Hyperparameters ($\lambda \in \{0, 10^{-4}, 10^{-3}, 10^{-2}\}$, $C \in \{0.1, 1, 10\}$, $h \in \{2, 4, 16\}$) are chosen strictly via validation classification error (using validation BCE as tie-breaker and simpler model preference on exact ties), evaluating the test split only once after freezing all model choices.