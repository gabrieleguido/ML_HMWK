import json
from pathlib import Path
import time
import numpy as np
from numpy.typing import NDArray

from aux import BCE, phi_xor, phi_circles
from normalize_data import load_all_preprocessed, check_ffnn_implementation
from logistic_reg import LogReg
from ffnn import MyFFNN
from svm import MySVM


ArrayF64 = NDArray[np.float64]


def classification_error(y_pred: NDArray[np.int64], y_true: ArrayF64) -> float:
    return float(np.mean(y_pred != y_true.astype(np.int64)))


def eval_logreg_metrics(
    model: LogReg, X_tr: ArrayF64, y_tr: ArrayF64, X_val: ArrayF64, y_val: ArrayF64
) -> dict[str, float]:
    """Computes train/val error, unregularized BCE, and regularized training objective for LogReg."""
    z_tr = model.forward(X_tr)
    z_val = model.forward(X_val)

    tr_bce = float(np.mean(BCE(z_tr, y_tr)))
    val_bce = float(np.mean(BCE(z_val, y_val)))
    tr_reg_obj = model.compute_loss(z_tr, y_tr)

    tr_err = classification_error(model.predict(X_tr), y_tr)
    val_err = classification_error(model.predict(X_val), y_val)

    return {
        "train_err": tr_err,
        "val_err": val_err,
        "train_bce": tr_bce,
        "val_bce": val_bce,
        "train_reg_obj": tr_reg_obj,
    }


def eval_ffnn_metrics(
    model: MyFFNN, X_tr: ArrayF64, y_tr: ArrayF64, X_val: ArrayF64, y_val: ArrayF64
) -> dict[str, float]:
    """Computes train/val error, unregularized BCE, and regularized training objective for MyFFNN."""
    _, z2_tr = model.forward(X_tr.T)
    _, z2_val = model.forward(X_val.T)

    y_tr_row = y_tr.reshape(1, -1)
    y_val_row = y_val.reshape(1, -1)

    tr_bce = float(np.mean(BCE(z2_tr, y_tr_row)))
    val_bce = float(np.mean(BCE(z2_val, y_val_row)))
    tr_reg_obj = model.compute_loss(z2_tr, y_tr_row)

    tr_err = classification_error(model.predict(X_tr), y_tr)
    val_err = classification_error(model.predict(X_val), y_val)

    return {
        "train_err": tr_err,
        "val_err": val_err,
        "train_bce": tr_bce,
        "val_bce": val_bce,
        "train_reg_obj": tr_reg_obj,
    }


def run_iterative_training(
    model: LogReg | MyFFNN,
    eval_fn,
    X_tr: ArrayF64,
    y_tr: ArrayF64,
    X_val: ArrayF64,
    y_val: ArrayF64,
    total_updates: int = 1000,
    chunk_size: int = 10,
) -> dict:
    """Trains a handwritten model in chunks of `chunk_size` updates, recording diagnostics at init and every 10 updates."""
    assert total_updates % chunk_size == 0
    n_chunks = total_updates // chunk_size
    model.updates = chunk_size

    history = {
        "step": [],
        "train_err": [],
        "val_err": [],
        "train_bce": [],
        "val_bce": [],
        "train_reg_obj": [],
    }
    finished = False
    error_msg = None

    t0 = time.perf_counter()
    try:
        # Step 0: evaluation at initialization (before any gradient update)
        m0 = eval_fn(model, X_tr, y_tr, X_val, y_val)
        if not all(np.isfinite(v) for v in m0.values()):
            raise FloatingPointError("Non-finite metrics at initialization (step 0).")

        history["step"].append(0)
        for k in ("train_err", "val_err", "train_bce", "val_bce", "train_reg_obj"):
            history[k].append(m0[k])

        # 100 chunks of 10 updates = 1000 updates
        for c in range(1, n_chunks + 1):
            current_step = c * chunk_size
            model.train(X_tr, y_tr)

            mc = eval_fn(model, X_tr, y_tr, X_val, y_val)
            if not all(np.isfinite(v) for v in mc.values()):
                raise FloatingPointError(f"Non-finite diagnostics at update {current_step}.")

            history["step"].append(current_step)
            for k in ("train_err", "val_err", "train_bce", "val_bce", "train_reg_obj"):
                history[k].append(mc[k])

        finished = True

    except FloatingPointError as exc:
        error_msg = str(exc)

    elapsed = time.perf_counter() - t0
    return {
        "model": model,
        "finished": finished,
        "error_msg": error_msg,
        "time_sec": elapsed,
        "history": history,
    }


def serialize_validation_results(all_experiments: dict) -> dict:
    """Builds a compact JSON-serializable summary of validation results for Section 5.1."""
    serialized = {"experiment_5_1": {}}

    for ds_name, ds_data in all_experiments.items():
        if ds_name.startswith("_"):
            continue
        # 1. Logistic Regression
        lr_candidates = {}
        for l_val, res in ds_data["logreg"]["results"].items():
            h = res["history"]
            lr_candidates[str(l_val)] = {
                "lambda": float(l_val),
                "finished": res["finished"],
                "error_msg": res["error_msg"],
                "last_valid_step": h["step"][-1] if h["step"] else None,
                "time_sec": round(res["time_sec"], 4),
                "final_val_err": h["val_err"][-1] if h["val_err"] else None,
                "final_val_bce": h["val_bce"][-1] if h["val_bce"] else None,
                "final_train_err": h["train_err"][-1] if h["train_err"] else None,
                "final_train_bce": h["train_bce"][-1] if h["train_bce"] else None,
                "final_train_reg_obj": h["train_reg_obj"][-1] if h["train_reg_obj"] else None,
            }

        # 2. ReLU Neural Network
        nn_candidates = {}
        for (h_val, l_val), runs in ds_data["ffnn"]["results"].items():
            cfg_key = f"h={h_val}_lambda={l_val}"
            all_finished = all(r["finished"] for r in runs.values())
            val_errs = [runs[s]["history"]["val_err"][-1] for s in runs if runs[s]["finished"]]

            seeds_data = {}
            for seed, res in runs.items():
                hist = res["history"]
                seeds_data[str(seed)] = {
                    "seed": int(seed),
                    "finished": res["finished"],
                    "error_msg": res["error_msg"],
                    "last_valid_step": hist["step"][-1] if hist["step"] else None,
                    "time_sec": round(res["time_sec"], 4),
                    "final_val_err": hist["val_err"][-1] if hist["val_err"] else None,
                    "final_val_bce": hist["val_bce"][-1] if hist["val_bce"] else None,
                    "final_train_err": hist["train_err"][-1] if hist["train_err"] else None,
                    "final_train_bce": hist["train_bce"][-1] if hist["train_bce"] else None,
                    "final_train_reg_obj": hist["train_reg_obj"][-1] if hist["train_reg_obj"] else None,
                }

            nn_candidates[cfg_key] = {
                "h": int(h_val),
                "lambda": float(l_val),
                "eligible": all_finished,
                "mean_final_val_err": float(np.mean(val_errs)) if all_finished else None,
                "std_final_val_err_ddof1": float(np.std(val_errs, ddof=1)) if all_finished else None,
                "seeds": seeds_data,
            }

        # 3. Linear SVM
        svm_candidates = {}
        for c_val, res in ds_data["svm"]["results"].items():
            svm_candidates[str(c_val)] = {
                "C": float(c_val),
                "time_sec": round(res["time_sec"], 4),
                "n_support_vectors": res["n_sv"],
                "train_err": res["train_err"],
                "val_err": res["val_err"],
            }

        best_nn = ds_data["ffnn"]["selected"]
        serialized["experiment_5_1"][ds_name] = {
            "logreg": {
                "selected_lambda": ds_data["logreg"]["selected"],
                "candidates": lr_candidates,
            },
            "ffnn": {
                "selected_config": {"h": best_nn[0], "lambda": best_nn[1]} if best_nn else None,
                "candidates": nn_candidates,
            },
            "svm": {
                "selected_C": ds_data["svm"]["selected"],
                "candidates": svm_candidates,
            },
        }

    return serialized

def run_experiment_5_1(output_json: Path | str = "results.json") -> dict:
    # Load & verify datasets via normalize_data.py (Section 4.1)
    datasets = load_all_preprocessed()

    # Section 4.2 check before running experiments
    check_ffnn_implementation(
        datasets["linear"]["X_train"],
        datasets["linear"]["y_train"],
        h=4,
        seed=0,
        step=0.05,
        debug=False,
    )

    logreg_lambdas = [0.0, 1e-3, 1e-2]
    ffnn_hs = [2, 16]
    ffnn_lambdas = [0.0, 1e-3]
    ffnn_seeds = [0, 1, 2]
    svm_Cs = [0.1, 1.0, 10.0]

    all_experiments = {}

    for ds_name in ("linear", "xor", "circles"):
        splits = datasets[ds_name]
        X_tr, y_tr = splits["X_train"], splits["y_train"]
        X_val, y_val = splits["X_val"], splits["y_val"]
        d = X_tr.shape[1]

        # 1. LOGISTIC REGRESSION (lr = 0.1, 1000 updates)
        logreg_results = {}
        for l_val in logreg_lambdas:
            lr_model = LogReg(d=d, l=l_val, step=0.1, updates=10)
            logreg_results[l_val] = run_iterative_training(
                lr_model, eval_logreg_metrics, X_tr, y_tr, X_val, y_val
            )

        eligible_lr = [l_val for l_val, r in logreg_results.items() if r["finished"]]
        best_lr_l = (
            min(eligible_lr, key=lambda l_val: (logreg_results[l_val]["history"]["val_err"][-1], -l_val))
            if eligible_lr
            else None
        )

        # 2. RELU FEED-FORWARD NEURAL NETWORK (lr = 0.05, 1000 updates, seeds 0,1,2)
        ffnn_results = {}
        for h_val in ffnn_hs:
            for l_val in ffnn_lambdas:
                cfg = (h_val, l_val)
                ffnn_results[cfg] = {}
                for seed in ffnn_seeds:
                    nn_model = MyFFNN(h=h_val, d=d, seed=seed, l=l_val, step=0.05, updates=10)
                    ffnn_results[cfg][seed] = run_iterative_training(
                        nn_model, eval_ffnn_metrics, X_tr, y_tr, X_val, y_val
                    )

        eligible_nn = [cfg for cfg, runs in ffnn_results.items() if all(runs[s]["finished"] for s in ffnn_seeds)]
        best_nn_cfg = (
            min(
                eligible_nn,
                key=lambda cfg: (
                    float(np.mean([ffnn_results[cfg][s]["history"]["val_err"][-1] for s in ffnn_seeds])),
                    cfg[0],
                    -cfg[1],
                ),
            )
            if eligible_nn
            else None
        )

        # 3. LINEAR SOFT-MARGIN SVM
        svm_results = {}
        for c_val in svm_Cs:
            svm_model = MySVM(d=d, C=c_val)
            t0 = time.perf_counter()
            svm_model.train(X_tr, y_tr)
            elapsed = time.perf_counter() - t0

            svm_results[c_val] = {
                "model": svm_model,
                "train_err": classification_error(svm_model.predict(X_tr), y_tr),
                "val_err": classification_error(svm_model.predict(X_val), y_val),
                "time_sec": elapsed,
                "n_sv": svm_model.n_support_vectors,
            }

        best_svm_c = min(svm_Cs, key=lambda c_val: (svm_results[c_val]["val_err"], c_val))

        print(
            f"[{ds_name.upper()}] Selected -> "
            f"LogReg lambda={best_lr_l} | FFNN (h, lambda)={best_nn_cfg} | SVM C={best_svm_c}"
        )

        all_experiments[ds_name] = {
            "logreg": {"results": logreg_results, "selected": best_lr_l},
            "ffnn": {"results": ffnn_results, "selected": best_nn_cfg},
            "svm": {"results": svm_results, "selected": best_svm_c},
        }

    out_path = Path(output_json)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(serialize_validation_results(all_experiments), f, indent=2)

    print(f"Validation results saved to {out_path.resolve()}")
    all_experiments["_datasets"] = datasets
    return all_experiments


def load_mapped_datasets(data_dir: Path | str = "data") -> dict[str, dict[str, np.ndarray]]:
    """Loads raw xor/circles splits, applies phi_xor / phi_circles, and fits a new standardizer on train."""
    base_dir = Path(data_dir)
    feature_maps = {
        "xor": phi_xor,
        "circles": phi_circles,
    }
    mapped: dict[str, dict[str, np.ndarray]] = {}

    for ds_name, phi_fn in feature_maps.items():
        with np.load(base_dir / f"{ds_name}.npz", allow_pickle=False) as data:
            X_tr_raw, y_tr = data["X_train"], data["y_train"]
            X_val_raw, y_val = data["X_val"], data["y_val"]
            X_te_raw, y_te = data["X_test"], data["y_test"]

        X_tr_phi = phi_fn(X_tr_raw)
        X_val_phi = phi_fn(X_val_raw)
        X_te_phi = phi_fn(X_te_raw)

        mu = np.mean(X_tr_phi, axis=0)
        s = np.std(X_tr_phi, axis=0, ddof=0)
        s = np.where(s == 0, 1.0, s)

        mapped[ds_name] = {
            "X_train": (X_tr_phi - mu) / s,
            "y_train": y_tr,
            "X_val": (X_val_phi - mu) / s,
            "y_val": y_val,
            "X_test": (X_te_phi - mu) / s,
            "y_test": y_te,
            "mu": mu,
            "s": s,
        }

    return mapped


def serialize_experiment_5_2(exp_5_2: dict) -> dict:
    """Builds a compact JSON-serializable summary of validation results for Section 5.2."""
    serialized = {}

    for ds_name, ds_data in exp_5_2.items():
        lr_candidates = {}
        for l_val, res in ds_data["logreg"]["results"].items():
            h = res["history"]
            lr_candidates[str(l_val)] = {
                "lambda": float(l_val),
                "finished": res["finished"],
                "error_msg": res["error_msg"],
                "last_valid_step": h["step"][-1] if h["step"] else None,
                "time_sec": round(res["time_sec"], 4),
                "final_val_err": h["val_err"][-1] if h["val_err"] else None,
                "final_val_bce": h["val_bce"][-1] if h["val_bce"] else None,
                "final_train_err": h["train_err"][-1] if h["train_err"] else None,
                "final_train_bce": h["train_bce"][-1] if h["train_bce"] else None,
                "final_train_reg_obj": h["train_reg_obj"][-1] if h["train_reg_obj"] else None,
            }

        serialized[ds_name] = {
            "logreg": {
                "selected_lambda": ds_data["logreg"]["selected"],
                "candidates": lr_candidates,
            }
        }

    return serialized


def run_experiment_5_2(output_json: Path | str = "results.json") -> dict:
    """Runs Section 5.2: Logistic Regression on mapped 3D features for xor and circles."""
    mapped_datasets = load_mapped_datasets()
    logreg_lambdas = [0.0, 1e-3, 1e-2]
    exp_5_2 = {}

    for ds_name in ("xor", "circles"):
        splits = mapped_datasets[ds_name]
        X_tr, y_tr = splits["X_train"], splits["y_train"]
        X_val, y_val = splits["X_val"], splits["y_val"]
        d_phi = X_tr.shape[1]  # 3

        logreg_results = {}
        for l_val in logreg_lambdas:
            lr_model = LogReg(d=d_phi, l=l_val, step=0.1, updates=10)
            res = run_iterative_training(
                lr_model, eval_logreg_metrics, X_tr, y_tr, X_val, y_val
            )
            logreg_results[l_val] = res
            if not res["finished"]:
                last_step = res["history"]["step"][-1] if res["history"]["step"] else None
                print(
                    f"[{ds_name.upper()} - 5.2] LogReg lambda={l_val} FAILED "
                    f"(last_valid_step={last_step}): {res['error_msg']}"
                )

        eligible_lr = [l_val for l_val, r in logreg_results.items() if r["finished"]]
        best_lr_l = (
            min(eligible_lr, key=lambda l_val: (logreg_results[l_val]["history"]["val_err"][-1], -l_val))
            if eligible_lr
            else None
        )

        print(f"[{ds_name.upper()} - 5.2] Selected Mapped LogReg -> lambda={best_lr_l}")

        exp_5_2[ds_name] = {
            "logreg": {"results": logreg_results, "selected": best_lr_l},
            "splits": splits,
        }

    out_path = Path(output_json)
    existing_data = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            existing_data = json.load(f)

    existing_data["experiment_5_2"] = serialize_experiment_5_2(exp_5_2)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2)

    print(f"Section 5.2 validation results saved to {out_path.resolve()}")
    return exp_5_2

def eval_split_metrics(
    model: LogReg | MyFFNN | MySVM,
    X: ArrayF64,
    y: ArrayF64,
) -> dict[str, float | None]:
    """Computes classification error and (for probabilistic models) unregularized mean BCE on a split."""
    err = classification_error(model.predict(X), y)

    if isinstance(model, LogReg):
        z = model.forward(X)
        bce = float(np.mean(BCE(z, y)))
    elif isinstance(model, MyFFNN):
        _, z2 = model.forward(X.T)
        bce = float(np.mean(BCE(z2, y.reshape(1, -1))))
    elif isinstance(model, MySVM):
        bce = None
    else:
        raise TypeError(f"Unsupported model type: {type(model)}")

    return {
        "err": err,
        "bce": bce,
    }


def serialize_experiment_5_3(
    exp_5_1: dict,
    exp_5_2: dict,
    noisy_dataset_for_curves: str = "circles",
) -> dict:
    """
    Evaluates frozen selected models from 5.1 and 5.2 on train, val, and test splits,
    and packages the training curves for the chosen noisy dataset (`xor` or `circles`).
    """
    assert noisy_dataset_for_curves in ("xor", "circles"), (
        "noisy_dataset_for_curves must be chosen between 'xor' and 'circles'."
    )

    datasets_5_1 = exp_5_1["_datasets"]
    evaluation_summary = {}

    for ds_name in ("linear", "xor", "circles"):
        splits = datasets_5_1[ds_name]
        ds_exp = exp_5_1[ds_name]
        ds_summary = {}

        # 1. Selected Logistic Regression (original standardized features)
        best_lr_l = ds_exp["logreg"]["selected"]
        if best_lr_l is not None:
            lr_entry = ds_exp["logreg"]["results"][best_lr_l]
            lr_model = lr_entry["model"]
            ds_summary["logreg"] = {
                "hyperparameters": {"lambda": float(best_lr_l)},
                "train_time_sec": round(lr_entry["time_sec"], 4),
                "diagnostics_included_in_time": True,
                "splits": {
                    split: eval_split_metrics(lr_model, splits[f"X_{split}"], splits[f"y_{split}"])
                    for split in ("train", "val", "test")
                },
            }
        else:
            ds_summary["logreg"] = None

        # 2. Selected ReLU FFNN (all 3 seeds, reported per-seed + mean & sample std ddof=1)
        best_nn_cfg = ds_exp["ffnn"]["selected"]
        if best_nn_cfg is not None:
            h_val, l_val = best_nn_cfg
            nn_runs = ds_exp["ffnn"]["results"][best_nn_cfg]
            seeds = sorted(nn_runs.keys())

            per_seed_eval = {}
            for s in seeds:
                run_s = nn_runs[s]
                per_seed_eval[str(s)] = {
                    "seed": int(s),
                    "train_time_sec": round(run_s["time_sec"], 4),
                    "splits": {
                        split: eval_split_metrics(run_s["model"], splits[f"X_{split}"], splits[f"y_{split}"])
                        for split in ("train", "val", "test")
                    },
                }

            times = [nn_runs[s]["time_sec"] for s in seeds]
            splits_agg = {}
            for split in ("train", "val", "test"):
                errs = [per_seed_eval[str(s)]["splits"][split]["err"] for s in seeds]
                bces = [per_seed_eval[str(s)]["splits"][split]["bce"] for s in seeds]
                splits_agg[split] = {
                    "err_mean": float(np.mean(errs)),
                    "err_std_ddof1": float(np.std(errs, ddof=1)),
                    "bce_mean": float(np.mean(bces)),
                    "bce_std_ddof1": float(np.std(bces, ddof=1)),
                }

            ds_summary["ffnn"] = {
                "hyperparameters": {"h": int(h_val), "lambda": float(l_val)},
                "seeds": seeds,
                "train_time_sec_mean": round(float(np.mean(times)), 4),
                "train_time_sec_std_ddof1": round(float(np.std(times, ddof=1)), 4),
                "diagnostics_included_in_time": True,
                "splits_summary": splits_agg,
                "per_seed": per_seed_eval,
            }
        else:
            ds_summary["ffnn"] = None

        # 3. Selected Linear SVM (BCE fields intentionally left None)
        best_svm_c = ds_exp["svm"]["selected"]
        svm_entry = ds_exp["svm"]["results"][best_svm_c]
        svm_model = svm_entry["model"]
        ds_summary["svm"] = {
            "hyperparameters": {"C": float(best_svm_c)},
            "n_support_vectors": int(svm_entry["n_sv"]),
            "train_time_sec": round(svm_entry["time_sec"], 4),
            "diagnostics_included_in_time": False,
            "splits": {
                split: eval_split_metrics(svm_model, splits[f"X_{split}"], splits[f"y_{split}"])
                for split in ("train", "val", "test")
            },
        }

        # 4. Selected Mapped-Feature Logistic Regression (Section 5.2, for xor and circles)
        if ds_name in exp_5_2:
            mapped_splits = exp_5_2[ds_name]["splits"]
            best_mapped_l = exp_5_2[ds_name]["logreg"]["selected"]
            if best_mapped_l is not None:
                mapped_entry = exp_5_2[ds_name]["logreg"]["results"][best_mapped_l]
                mapped_model = mapped_entry["model"]
                ds_summary["mapped_logreg"] = {
                    "hyperparameters": {"lambda": float(best_mapped_l)},
                    "train_time_sec": round(mapped_entry["time_sec"], 4),
                    "diagnostics_included_in_time": True,
                    "splits": {
                        split: eval_split_metrics(
                            mapped_model, mapped_splits[f"X_{split}"], mapped_splits[f"y_{split}"]
                        )
                        for split in ("train", "val", "test")
                    },
                }
            else:
                ds_summary["mapped_logreg"] = None

        evaluation_summary[ds_name] = ds_summary

    # Training curves on the pre-selected noisy dataset for Section 5.3 & Section 6.3
    noisy_exp = exp_5_1[noisy_dataset_for_curves]
    best_lr_noisy = noisy_exp["logreg"]["selected"]
    best_nn_noisy = noisy_exp["ffnn"]["selected"]

    lr_curve_data = None
    if best_lr_noisy is not None:
        lr_hist = noisy_exp["logreg"]["results"][best_lr_noisy]["history"]
        lr_curve_data = {
            "lambda": float(best_lr_noisy),
            "step": lr_hist["step"],
            "train_reg_obj": lr_hist["train_reg_obj"],
            "val_bce": lr_hist["val_bce"],
            "train_err": lr_hist["train_err"],
            "val_err": lr_hist["val_err"],
        }

    nn_curve_data = None
    if best_nn_noisy is not None:
        nn_runs = noisy_exp["ffnn"]["results"][best_nn_noisy]
        seeds = sorted(nn_runs.keys())
        steps = nn_runs[seeds[0]]["history"]["step"]

        per_seed_curves = {}
        for s in seeds:
            h_s = nn_runs[s]["history"]
            per_seed_curves[str(s)] = {
                "train_reg_obj": h_s["train_reg_obj"],
                "val_bce": h_s["val_bce"],
                "train_err": h_s["train_err"],
                "val_err": h_s["val_err"],
            }

        agg_curves = {}
        for metric in ("train_reg_obj", "val_bce", "train_err", "val_err"):
            mat = np.array([per_seed_curves[str(s)][metric] for s in seeds], dtype=np.float64)
            agg_curves[f"{metric}_mean"] = np.mean(mat, axis=0).tolist()
            agg_curves[f"{metric}_std_ddof1"] = np.std(mat, axis=0, ddof=1).tolist()

        nn_curve_data = {
            "h": int(best_nn_noisy[0]),
            "lambda": float(best_nn_noisy[1]),
            "seeds": seeds,
            "step": steps,
            "per_seed": per_seed_curves,
            "summary": agg_curves,
        }

    return {
        "timing_note": (
            "Wall-clock training times for handwritten models (LogReg, MyFFNN) include "
            "diagnostic evaluations every 10 gradient updates; MySVM time measures SVC.fit only."
        ),
        "held_out_evaluation": evaluation_summary,
        "training_curves": {
            "chosen_noisy_dataset": noisy_dataset_for_curves,
            "logreg": lr_curve_data,
            "ffnn": nn_curve_data,
        },
    }


def run_experiment_5_3(
    exp_5_1: dict,
    exp_5_2: dict,
    noisy_dataset_for_curves: str = "circles",
    output_json: Path | str = "results.json",
) -> dict:
    """Runs Section 5.3: evaluates frozen selected models on train/val/test and saves curves to results.json."""
    exp_5_3_data = serialize_experiment_5_3(
        exp_5_1=exp_5_1,
        exp_5_2=exp_5_2,
        noisy_dataset_for_curves=noisy_dataset_for_curves,
    )

    print(f"\n--- [START] Section 5.3 Held-Out Evaluation (curves dataset: {noisy_dataset_for_curves}) ---")
    for ds_name, models_data in exp_5_3_data["held_out_evaluation"].items():
        print(f"\n[{ds_name.upper()}]")
        for model_key in ("logreg", "mapped_logreg", "svm", "ffnn"):
            entry = models_data.get(model_key)
            if entry is None:
                continue
            if model_key == "ffnn":
                s_sum = entry["splits_summary"]
                print(
                    f"  FFNN {entry['hyperparameters']} | "
                    f"Train err: {s_sum['train']['err_mean']:.4f}±{s_sum['train']['err_std_ddof1']:.4f} | "
                    f"Val err: {s_sum['val']['err_mean']:.4f}±{s_sum['val']['err_std_ddof1']:.4f} | "
                    f"Test err: {s_sum['test']['err_mean']:.4f}±{s_sum['test']['err_std_ddof1']:.4f} | "
                    f"Test BCE: {s_sum['test']['bce_mean']:.4f}±{s_sum['test']['bce_std_ddof1']:.4f} | "
                    f"Time: {entry['train_time_sec_mean']:.4f}s"
                )
            else:
                sp = entry["splits"]
                test_bce_str = f"{sp['test']['bce']:.4f}" if sp["test"]["bce"] is not None else "N/A"
                print(
                    f"  {model_key.upper()} {entry['hyperparameters']} | "
                    f"Train err: {sp['train']['err']:.4f} | "
                    f"Val err: {sp['val']['err']:.4f} | "
                    f"Test err: {sp['test']['err']:.4f} | "
                    f"Test BCE: {test_bce_str} | "
                    f"Time: {entry['train_time_sec']:.4f}s"
                )

    out_path = Path(output_json)
    existing_data = {}
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            existing_data = json.load(f)

    existing_data["experiment_5_3"] = exp_5_3_data
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=2)

    print(f"\nSection 5.3 test results & training curves saved to {out_path.resolve()}")
    return exp_5_3_data

if __name__ == "__main__":
    exp_5_1 = run_experiment_5_1()
    exp_5_2 = run_experiment_5_2()
    exp_5_3 = run_experiment_5_3(exp_5_1, exp_5_2, noisy_dataset_for_curves="circles")