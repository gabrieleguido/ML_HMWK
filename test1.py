import time
import numpy as np
from numpy.typing import NDArray

from aux import BCE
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


def run_experiment_5_1() -> dict:
    # Load & verify datasets via normalize_data.py (Section 4.1)
    datasets = load_all_preprocessed()

    # Optional Section 4.2 check before running experiments
    check_ffnn_implementation(
        datasets["linear"]["X_train"],
        datasets["linear"]["y_train"],
        h=4,
        seed=0,
        step=0.05,
        debug=False,
    )

    print("\n" + "=" * 80)
    print("5.1.1 PRE-TRAINING PREDICTION (AFFINE DECISION BOUNDARIES)")
    print("=" * 80)
    print(
        "- linear: An affine decision rule (LogReg, Linear SVM) can represent the boundary well\n"
        "  because the classes are separated by a hyperplane.\n"
        "- xor & circles: An affine rule cannot represent the true decision boundary (XOR requires\n"
        "  two intersecting half-spaces; circles is radially symmetric), resulting in ~50% error\n"
        "  due to model-class bias rather than optimizer failure.\n"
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

        print("=" * 80)
        print(f"DATASET: {ds_name.upper()}")
        print("=" * 80)

        # ------------------------------------------------------------------
        # 1. LOGISTIC REGRESSION (lr = 0.1, 1000 updates)
        # ------------------------------------------------------------------
        print("\n--- [1] Logistic Regression Candidates (lr=0.1, updates=1000) ---")
        logreg_results = {}
        for l_val in logreg_lambdas:
            lr_model = LogReg(d=d, l=l_val, step=0.1, updates=10)
            res = run_iterative_training(lr_model, eval_logreg_metrics, X_tr, y_tr, X_val, y_val)
            logreg_results[l_val] = res

            if res["finished"]:
                h = res["history"]
                print(
                    f"  lambda={l_val:<7g} | FINISHED | time={res['time_sec']:.3f}s | "
                    f"init_val_err={h['val_err'][0]:.4f} -> final_val_err={h['val_err'][-1]:.4f} | "
                    f"final_tr_err={h['train_err'][-1]:.4f} | "
                    f"final_tr_bce={h['train_bce'][-1]:.4f} | final_val_bce={h['val_bce'][-1]:.4f} | "
                    f"final_reg_obj={h['train_reg_obj'][-1]:.4f}"
                )
            else:
                last_step = res["history"]["step"][-1] if res["history"]["step"] else "None"
                print(
                    f"  lambda={l_val:<7g} | FAILED after step {last_step} ({res['error_msg']}) | "
                    f"retained {len(res['history']['step'])} diagnostic points"
                )

        eligible_lr = [l_val for l_val, r in logreg_results.items() if r["finished"]]
        best_lr_l = None
        if eligible_lr:
            best_lr_l = min(
                eligible_lr,
                key=lambda l_val: (logreg_results[l_val]["history"]["val_err"][-1], -l_val),
            )
            print(
                f"  => SELECTED LogReg: lambda={best_lr_l:g} "
                f"(val_err={logreg_results[best_lr_l]['history']['val_err'][-1]:.4f})"
            )
        else:
            print("  => SELECTED LogReg: NONE (no configuration finished)")

        # ------------------------------------------------------------------
        # 2. RELU FEED-FORWARD NEURAL NETWORK (lr = 0.05, 1000 updates, seeds 0,1,2)
        # ------------------------------------------------------------------
        print("\n--- [2] ReLU Neural Network Candidates (lr=0.05, updates=1000, seeds=0,1,2) ---")
        ffnn_results = {}
        for h_val in ffnn_hs:
            for l_val in ffnn_lambdas:
                cfg = (h_val, l_val)
                ffnn_results[cfg] = {}
                print(f"  Config (h={h_val}, lambda={l_val:g}):")

                for seed in ffnn_seeds:
                    nn_model = MyFFNN(h=h_val, d=d, seed=seed, l=l_val, step=0.05, updates=10)
                    res = run_iterative_training(nn_model, eval_ffnn_metrics, X_tr, y_tr, X_val, y_val)
                    ffnn_results[cfg][seed] = res

                    if res["finished"]:
                        hist = res["history"]
                        print(
                            f"    seed={seed} | FINISHED | time={res['time_sec']:.3f}s | "
                            f"final_val_err={hist['val_err'][-1]:.4f} | final_tr_err={hist['train_err'][-1]:.4f} | "
                            f"final_tr_bce={hist['train_bce'][-1]:.4f} | final_val_bce={hist['val_bce'][-1]:.4f} | "
                            f"final_reg_obj={hist['train_reg_obj'][-1]:.4f}"
                        )
                    else:
                        last_step = res["history"]["step"][-1] if res["history"]["step"] else "None"
                        print(
                            f"    seed={seed} | FAILED after step {last_step} ({res['error_msg']}) | "
                            f"retained {len(res['history']['step'])} diagnostic points"
                        )

                if all(ffnn_results[cfg][s]["finished"] for s in ffnn_seeds):
                    val_errs = [ffnn_results[cfg][s]["history"]["val_err"][-1] for s in ffnn_seeds]
                    print(
                        f"    -> Mean final val_err = {np.mean(val_errs):.4f} "
                        f"(std ddof=1 = {np.std(val_errs, ddof=1):.4f})"
                    )
                else:
                    print("    -> INELIGIBLE (not all seeds finished)")

        eligible_nn = [cfg for cfg, runs in ffnn_results.items() if all(runs[s]["finished"] for s in ffnn_seeds)]
        best_nn_cfg = None
        if eligible_nn:
            best_nn_cfg = min(
                eligible_nn,
                key=lambda cfg: (
                    float(np.mean([ffnn_results[cfg][s]["history"]["val_err"][-1] for s in ffnn_seeds])),
                    cfg[0],    # tie-break: smaller h
                    -cfg[1],   # tie-break: larger lambda
                ),
            )
            best_errs = [ffnn_results[best_nn_cfg][s]["history"]["val_err"][-1] for s in ffnn_seeds]
            print(
                f"  => SELECTED MyFFNN: h={best_nn_cfg[0]}, lambda={best_nn_cfg[1]:g} "
                f"(mean val_err={np.mean(best_errs):.4f}, std={np.std(best_errs, ddof=1):.4f})"
            )
        else:
            print("  => SELECTED MyFFNN: NONE (no configuration finished all seeds)")

        # ------------------------------------------------------------------
        # 3. LINEAR SOFT-MARGIN SVM
        # ------------------------------------------------------------------
        print("\n--- [3] Linear SVM Candidates ---")
        svm_results = {}
        for c_val in svm_Cs:
            svm_model = MySVM(d=d, C=c_val)
            t0 = time.perf_counter()
            svm_model.train(X_tr, y_tr)
            elapsed = time.perf_counter() - t0

            tr_err = classification_error(svm_model.predict(X_tr), y_tr)
            val_err = classification_error(svm_model.predict(X_val), y_val)
            svm_results[c_val] = {
                "model": svm_model,
                "train_err": tr_err,
                "val_err": val_err,
                "time_sec": elapsed,
                "n_sv": svm_model.n_support_vectors,
            }
            print(
                f"  C={c_val:<5g} | time={elapsed:.4f}s | n_sv={svm_model.n_support_vectors:<4d} | "
                f"train_err={tr_err:.4f} | val_err={val_err:.4f}"
            )

        best_svm_c = min(svm_Cs, key=lambda c_val: (svm_results[c_val]["val_err"], c_val))
        print(f"  => SELECTED MySVM: C={best_svm_c:g} (val_err={svm_results[best_svm_c]['val_err']:.4f})\n")

        all_experiments[ds_name] = {
            "logreg": {"results": logreg_results, "selected": best_lr_l},
            "ffnn": {"results": ffnn_results, "selected": best_nn_cfg},
            "svm": {"results": svm_results, "selected": best_svm_c},
        }

    return all_experiments


if __name__ == "__main__":
    run_experiment_5_1()