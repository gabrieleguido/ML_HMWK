import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from aux import phi_xor, phi_circles
from normalize_data import load_all_preprocessed
from logistic_reg import LogReg
from ffnn import MyFFNN
from svm import MySVM


def plot_training_curves_5_3(
    results_json: Path | str = "results.json",
    output_prefix: str = "fig_training_curves",
    show_individual_seeds: bool = True,
) -> None:
    """
    Generates the multi-panel training curves figure required by Sections 5.3 and 6.3
    for the pre-selected noisy dataset ('circles' or 'xor' saved in results.json).
    """
    with Path(results_json).open("r", encoding="utf-8") as f:
        data = json.load(f)

    curves = data["experiment_5_3"]["training_curves"]
    ds_name = curves["chosen_noisy_dataset"]
    lr = curves["logreg"]
    nn = curves["ffnn"]

    steps_lr = np.array(lr["step"])
    steps_nn = np.array(nn["step"])
    seeds = [str(s) for s in nn["seeds"]]

    # Styling
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    c_lr = "#d95f02"   # Dark orange for Logistic Regression
    c_nn = "#1b9e77"   # Teal/green for ReLU FFNN
    seed_styles = [
        {"ls": "--", "alpha": 0.45, "lw": 1.0},
        {"ls": "-.", "alpha": 0.45, "lw": 1.0},
        {"ls": ":",  "alpha": 0.55, "lw": 1.1},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True)

    panels = [
        (
            axes[0, 0],
            "train_reg_obj",
            "Regularized Training Objective",
            "Objective value (BCE + L2 penalty)",
            False,
        ),
        (
            axes[0, 1],
            "val_bce",
            "Unregularized Validation Cross-Entropy",
            "Validation BCE (no weight penalty)",
            False,
        ),
        (
            axes[1, 0],
            "train_err",
            "Training Classification Error",
            "Training Error (%)",
            True,
        ),
        (
            axes[1, 1],
            "val_err",
            "Validation Classification Error",
            "Validation Error (%)",
            True,
        ),
    ]

    for ax, metric_key, title, ylabel, is_percent in panels:
        scale = 100.0 if is_percent else 1.0

        # 1. Logistic Regression curve
        y_lr = np.array(lr[metric_key]) * scale
        ax.plot(
            steps_lr,
            y_lr,
            color=c_lr,
            lw=2.0,
            label=rf"LogReg ($\lambda={lr['lambda']:g}$)",
            zorder=3,
        )

        # 2. ReLU FFNN individual seeds (optional, thin lines)
        if show_individual_seeds:
            for idx, s in enumerate(seeds):
                y_s = np.array(nn["per_seed"][s][metric_key]) * scale
                st = seed_styles[idx % len(seed_styles)]
                ax.plot(
                    steps_nn,
                    y_s,
                    color=c_nn,
                    linestyle=st["ls"],
                    alpha=st["alpha"],
                    linewidth=st["lw"],
                    label=f"FFNN seed {s}" if ax is axes[0, 0] else None,
                    zorder=2,
                )

        # 3. ReLU FFNN mean +/- 1 sample std (ddof=1)
        y_nn_mean = np.array(nn["summary"][f"{metric_key}_mean"]) * scale
        y_nn_std = np.array(nn["summary"][f"{metric_key}_std_ddof1"]) * scale

        ax.plot(
            steps_nn,
            y_nn_mean,
            color=c_nn,
            lw=2.2,
            label=rf"FFNN ($h={nn['h']}, \lambda={nn['lambda']:g}$) mean $\pm$ 1 std",
            zorder=4,
        )
        ax.fill_between(
            steps_nn,
            np.maximum(0.0, y_nn_mean - y_nn_std),
            y_nn_mean + y_nn_std,
            color=c_nn,
            alpha=0.18,
            zorder=1,
        )

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlim(0, int(steps_nn[-1]))

        if is_percent:
            ax.set_ylim(0, 56)

    axes[1, 0].set_xlabel("Full-batch gradient updates")
    axes[1, 1].set_xlabel("Full-batch gradient updates")

    # Single shared legend at the top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=5,
        frameon=True,
        framealpha=0.95,
    )

    fig.suptitle(
        f"Training Dynamics on '{ds_name}' (Selected Models, 1,000 Full-Gradient Updates)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout(rect=(0, 0, 1, 0.91))

    pdf_path = Path(f"{output_prefix}_{ds_name}.pdf")
    png_path = Path(f"{output_prefix}_{ds_name}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved training curves to:\n  - {pdf_path.resolve()}\n  - {png_path.resolve()}")




def load_mapped_single(ds_name: str, data_dir: Path | str = "data") -> dict[str, np.ndarray]:
    """Loads raw dataset, applies phi_xor / phi_circles, and fits training-only standardizer."""
    phi_map = {"xor": phi_xor, "circles": phi_circles}[ds_name]
    with np.load(Path(data_dir) / f"{ds_name}.npz", allow_pickle=False) as data:
        X_tr_raw, y_tr = data["X_train"], data["y_train"]

    X_tr_phi = phi_map(X_tr_raw)
    mu = np.mean(X_tr_phi, axis=0)
    s = np.std(X_tr_phi, axis=0, ddof=0)
    s = np.where(s == 0, 1.0, s)

    return {
        "X_train_raw": X_tr_raw,
        "X_train": (X_tr_phi - mu) / s,
        "y_train": y_tr,
        "mu": mu,
        "s": s,
        "phi_fn": phi_map,
    }


def generate_decision_boundaries_6_2(
    results_json: Path | str = "results.json",
    output_prefix: str = "fig_decision_boundaries",
    grid_res: int = 300,
    max_scatter_points: int = 1200,
) -> None:
    """
    Generates the multi-panel 2D decision regions & boundaries plot required by Section 6.2.
    - Plots only training observations.
    - Uses shared axis limits within each dataset and a consistent color convention.
    - Uses seed 0 for the selected ReLU FFNN configuration.
    """
    with Path(results_json).open("r", encoding="utf-8") as f:
        res = json.load(f)

    eval_5_3 = res["experiment_5_3"]["held_out_evaluation"]
    datasets_raw_norm = load_all_preprocessed()

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    # Consistent color convention across all panels:
    # Class 0 = muted steel blue, Class 1 = warm coral/orange
    region_cmap = ListedColormap(["#d6e6f4", "#fde0c8"])
    c0_pt = "#1f78b4"
    c1_pt = "#e66101"

    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6))

    dataset_order = ["linear", "xor", "circles"]
    col_specs = [
        ("logreg", "Logistic Regression"),
        ("svm", "Linear Soft-Margin SVM"),
        ("ffnn", "ReLU FFNN (seed 0)"),
        ("mapped_logreg", "Mapped LogReg"),
    ]

    for row_idx, ds_name in enumerate(dataset_order):
        splits = datasets_raw_norm[ds_name]
        X_tr = splits["X_train"]
        y_tr = splits["y_train"]
        d = X_tr.shape[1]

        # Shared axis limits per dataset (in standardized original coordinates)
        pad = 0.25
        x1_min, x1_max = float(X_tr[:, 0].min() - pad), float(X_tr[:, 0].max() + pad)
        x2_min, x2_max = float(X_tr[:, 1].min() - pad), float(X_tr[:, 1].max() + pad)

        xx1, xx2 = np.meshgrid(
            np.linspace(x1_min, x1_max, grid_res),
            np.linspace(x2_min, x2_max, grid_res),
        )
        grid_std = np.column_stack([xx1.ravel(), xx2.ravel()])

        # Subsample training points deterministically for visual clarity (keeps full structure)
        rng_vis = np.random.default_rng(42)
        n_tr = X_tr.shape[0]
        vis_idx = rng_vis.choice(n_tr, size=min(max_scatter_points, n_tr), replace=False)
        X_vis = X_tr[vis_idx]
        y_vis = y_tr[vis_idx]

        # Train the frozen selected models on the training split
        ds_selected = eval_5_3[ds_name]

        # 1. LogReg
        lr_l = ds_selected["logreg"]["hyperparameters"]["lambda"]
        lr_model = LogReg(d=d, l=lr_l, step=0.1, updates=1000)
        lr_model.train(X_tr, y_tr)

        # 2. Linear SVM
        svm_c = ds_selected["svm"]["hyperparameters"]["C"]
        svm_model = MySVM(d=d, C=svm_c)
        svm_model.train(X_tr, y_tr)

        # 3. ReLU FFNN (explicitly seed 0 as required by Section 6.2)
        nn_hp = ds_selected["ffnn"]["hyperparameters"]
        nn_model = MyFFNN(h=nn_hp["h"], d=d, seed=0, l=nn_hp["lambda"], step=0.05, updates=1000)
        nn_model.train(X_tr, y_tr)

        # 4. Mapped LogReg (for xor and circles only; plotted in the same 2D plane)
        mapped_model = None
        grid_mapped_std = None
        mapped_l = None
        if ds_name in ("xor", "circles"):
            mapped_l = ds_selected["mapped_logreg"]["hyperparameters"]["lambda"]
            mapped_data = load_mapped_single(ds_name)
            mapped_model = LogReg(d=3, l=mapped_l, step=0.1, updates=1000)
            mapped_model.train(mapped_data["X_train"], mapped_data["y_train"])

            # Map grid points back through raw coordinates -> phi -> fitted mapped standardizer
            grid_raw = grid_std * splits["s"] + splits["mu"]
            grid_phi = mapped_data["phi_fn"](grid_raw)
            grid_mapped_std = (grid_phi - mapped_data["mu"]) / mapped_data["s"]

        for col_idx, (model_key, col_title) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]

            if model_key == "mapped_logreg" and ds_name == "linear":
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    "Not applicable\n(Section 5.2 applies to\nnonlinear tasks only)",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#555555",
                    style="italic",
                    transform=ax.transAxes,
                )
                continue

            if model_key == "logreg":
                Z_pred = lr_model.predict(grid_std).reshape(xx1.shape)
                Z_score = lr_model.predict_proba(grid_std).reshape(xx1.shape) - 0.5
                subtitle = rf"$\lambda={lr_l:g}$"
            elif model_key == "svm":
                Z_pred = svm_model.predict(grid_std).reshape(xx1.shape)
                Z_score = svm_model.decision_function(grid_std).reshape(xx1.shape)
                subtitle = rf"$C={svm_c:g}$"
            elif model_key == "ffnn":
                Z_pred = nn_model.predict(grid_std).reshape(xx1.shape)
                Z_score = nn_model.predict_proba(grid_std).reshape(xx1.shape) - 0.5
                subtitle = rf"$h={nn_hp['h']},\, \lambda={nn_hp['lambda']:g}$ (seed 0)"
            elif model_key == "mapped_logreg":
                assert mapped_model is not None and grid_mapped_std is not None
                Z_pred = mapped_model.predict(grid_mapped_std).reshape(xx1.shape)
                Z_score = mapped_model.predict_proba(grid_mapped_std).reshape(xx1.shape) - 0.5
                map_label = r"\phi_{\mathrm{xor}}" if ds_name == "xor" else r"\phi_{\mathrm{circles}}"
                subtitle = rf"${map_label},\, \lambda={mapped_l:g}$"

            # Decision regions
            ax.contourf(xx1, xx2, Z_pred, levels=[-0.5, 0.5, 1.5], cmap=region_cmap, alpha=0.85)

            # Decision boundary curve (only if 0 lies strictly inside score range)
            if float(Z_score.min()) < 0.0 < float(Z_score.max()):
                ax.contour(xx1, xx2, Z_score, levels=[0.0], colors=["#111111"], linewidths=1.8)
            else:
                ax.text(
                    0.5,
                    0.06,
                    "Constant classifier (no boundary in view)",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", alpha=0.85),
                    transform=ax.transAxes,
                )

            # Training observations
            mask0 = y_vis == 0
            mask1 = y_vis == 1
            ax.scatter(X_vis[mask0, 0], X_vis[mask0, 1], c=c0_pt, s=10, alpha=0.65, edgecolors="none")
            ax.scatter(X_vis[mask1, 0], X_vis[mask1, 1], c=c1_pt, s=10, alpha=0.65, edgecolors="none")

            ax.set_xlim(x1_min, x1_max)
            ax.set_ylim(x2_min, x2_max)
            ax.set_title(f"{col_title}\n({subtitle})", fontsize=9.5, fontweight="bold")

            if col_idx == 0:
                ax.set_ylabel(f"[{ds_name.upper()}]\nStandardized $x_2$", fontweight="bold")
            if row_idx == 2 or (row_idx == 1 and col_idx == 3):
                ax.set_xlabel("Standardized $x_1$")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="Train class 0", markerfacecolor=c0_pt, markersize=6),
        Line2D([0], [0], marker="o", color="w", label="Train class 1", markerfacecolor=c1_pt, markersize=6),
        Patch(facecolor="#d6e6f4", edgecolor="#888888", label="Predicted region 0"),
        Patch(facecolor="#fde0c8", edgecolor="#888888", label="Predicted region 1"),
        Line2D([0], [0], color="#111111", lw=1.8, label="Decision boundary"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=5,
        frameon=True,
        framealpha=0.95,
    )

    fig.suptitle(
        "Decision Regions and Boundaries in the Standardized Input Plane (Training Observations)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )

    plt.tight_layout(rect=(0, 0, 1, 0.925))

    pdf_path = Path(f"{output_prefix}.pdf")
    png_path = Path(f"{output_prefix}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved decision boundary figure to:\n  - {pdf_path.resolve()}\n  - {png_path.resolve()}")


if __name__ == "__main__":
    plot_training_curves_5_3(results_json="results.json")
    generate_decision_boundaries_6_2(results_json="results.json")
