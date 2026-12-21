#Run inside WSL2 with rapids-SVR

import json
import time
from pathlib import Path

import cupy as cp
import joblib
import numpy as np
import pandas as pd
import optuna
from cuml.ensemble import RandomForestRegressor
from cuml.preprocessing import StandardScaler
from cuml.svm import SVR


# =========================
# CONFIG
# =========================
ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT_DIR / "Dataset" / "PM2.5_Basic.csv"
TEST_PATH = ROOT_DIR / "Dataset" / "PM2.5_Meta.csv"
RESULTS_DIR = ROOT_DIR / "CSV_Results" / "PM2.5_SVR_GPU_Tuning"

FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "PM10(KCl)",
    "PM10(Smoke)",
    "PM2.5(KCl)",
    "PM2.5(Smoke)",
    "PM1(KCl)",
    "PM1(Smoke)",
]
TARGET_COLUMN = "BAM_PM2.5"

CV_FOLDS = 8  # Shared five-fold CV count for SVR and RFR.
MAX_ITER = 200_000  # Maximum solver iterations per SVR fit.
TOLERANCE = 1e-3  # SVR stopping threshold; smaller is stricter.

# SVR kernel-cache limit in MiB of GPU memory (not total GPU VRAM).
CACHE_SIZE_MB = 4024.0

GPU_DTYPE = cp.float32
SEED = 42
# Target total of completed Bayesian trials for each SVR kernel.
TRIALS_PER_KERNEL = 200
STUDY_DB_PATH = RESULTS_DIR / "optuna_studies.db"

KERNELS_TO_TUNE = [ #delete the optuna_studies.db file if you want to change this list
     "linear",
     "rbf",
     "poly",
     "sigmoid",
]

# Set to True to also tune a GPU-based Random Forest using Bayesian search.
TUNE_RFR = True
RFR_TRIALS = 40  # Target completed Bayesian trials for RFR.
RFR_RESULTS_DIR = ROOT_DIR / "CSV_Results" / "PM2.5_RFR_Tuning"
RFR_STUDY_DB_PATH = RFR_RESULTS_DIR / "optuna_studies_gpu.db"
RFR_MODEL_PATH = ROOT_DIR / "Output Models" / "PM2.5_Base_rf_gpu_model.joblib"


# =========================
# DATA LOADING
# =========================
def load_data():
    train_df = pd.read_csv(TRAIN_PATH).dropna()
    test_df = pd.read_csv(TEST_PATH).dropna()

    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    for path, frame in ((TRAIN_PATH, train_df), (TEST_PATH, test_df)):
        missing = [col for col in required if col not in frame.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    if len(X_train) < CV_FOLDS:
        raise ValueError(
            f"Need at least {CV_FOLDS} training rows for CV, found {len(X_train)}."
        )
    if len(X_test) == 0:
        raise ValueError("The test dataset has no non-empty rows.")

    for name, arr in (
        ("training features", X_train),
        ("training target", y_train),
        ("test features", X_test),
        ("test target", y_test),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values.")

    return X_train, y_train, X_test, y_test


# =========================
# GPU / CV HELPERS
# =========================
def gpu_info():
    device_count = cp.cuda.runtime.getDeviceCount()
    if device_count < 1:
        raise RuntimeError("No CUDA GPU detected in this WSL environment.")

    device_id = cp.cuda.Device().id
    props = cp.cuda.runtime.getDeviceProperties(device_id)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.decode("utf-8")
    return name


def make_kfold_indices(n_samples, n_splits, seed):
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1

    folds = []
    start = 0
    for fold_size in fold_sizes:
        stop = start + fold_size
        val_idx = indices[start:stop]
        train_idx = np.concatenate((indices[:start], indices[stop:]))
        folds.append((cp.asarray(train_idx), cp.asarray(val_idx)))
        start = stop

    return folds


def make_model(kernel, params):
    return SVR(
        kernel=kernel,
        cache_size=CACHE_SIZE_MB,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        output_type="cupy",
        **params,
    )


def rmse_gpu(y_true, y_pred):
    return float(cp.sqrt(cp.mean((y_true - y_pred) ** 2)).item())


def metrics_gpu(y_true, y_pred):
    residuals = y_true - y_pred
    rmse = float(cp.sqrt(cp.mean(residuals**2)).item())
    mae = float(cp.mean(cp.abs(residuals)).item())
    ss_res = cp.sum(residuals**2)
    ss_tot = cp.sum((y_true - cp.mean(y_true)) ** 2)
    r2 = float((1 - ss_res / ss_tot).item())
    return {"r2": r2, "rmse": rmse, "mae": mae}


def suggest_rfr_params(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1200, step=100),
        "max_depth": trial.suggest_categorical(
            "max_depth",
            [None, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30],
        ),
        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", 0.5, 0.8, 2, 3, 4, 5, 6, 7, 8],
        ),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
    }


def evaluate_rfr_params(params, X_train, y_train, folds):
    fold_scores = []

    for tr_idx, val_idx in folds:
        model = RandomForestRegressor(
            random_state=SEED,
            **params,
        )
        model.fit(X_train[tr_idx], y_train[tr_idx])
        pred = model.predict(X_train[val_idx])
        fold_rmse = rmse_gpu(y_train[val_idx], cp.asarray(pred).ravel())
        if not np.isfinite(fold_rmse):
            raise FloatingPointError(
                f"RFR produced a non-finite RMSE for {params}."
            )
        fold_scores.append(fold_rmse)

    return float(np.mean(fold_scores))


def evaluate_params(kernel, params, X_train, y_train, folds):
    fold_scores = []

    for tr_idx, val_idx in folds:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train[tr_idx])
        X_val = scaler.transform(X_train[val_idx])

        model = make_model(kernel, params)
        try:
            model.fit(X_tr, y_train[tr_idx])
        except RuntimeError as exc:
            if "SMO error: solver made no progress" not in str(exc):
                raise
            print(
                f"Skipping {kernel} trial because the cuML SMO solver "
                "made no progress."
            )
            raise optuna.TrialPruned(
                "cuML SMO solver made no progress for this parameter set."
            ) from exc
        pred = model.predict(X_val).ravel()

        fold_rmse = rmse_gpu(y_train[val_idx], pred)
        if not np.isfinite(fold_rmse):
            raise FloatingPointError(
                f"{kernel} SVR produced a non-finite RMSE for {params}."
            )
        fold_scores.append(fold_rmse)

        del model, scaler, X_tr, X_val, pred

    return float(np.mean(fold_scores))


def run_rfr_bayesian_search(X_train, y_train, folds):
    RFR_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="pm2.5-rfr-gpu",
        storage=f"sqlite:///{RFR_STUDY_DB_PATH.as_posix()}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )

    def objective(trial):
        params = suggest_rfr_params(trial)
        return evaluate_rfr_params(params, X_train, y_train, folds)

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )
    remaining_trials = max(0, RFR_TRIALS - completed_trials)
    if remaining_trials:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            n_jobs=1,
            show_progress_bar=True,
        )

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )
    print(
        f"RFR complete trials: {completed_trials}/{RFR_TRIALS} requested; "
        f"total stored trials: {len(study.trials)}"
    )
    if completed_trials < RFR_TRIALS:
        raise RuntimeError(
            f"RFR reached only {completed_trials}/{RFR_TRIALS} "
            "completed trials."
        )
    return study


def fit_final_rfr_and_save(study, X_train, y_train, X_test, y_test):
    best_params = dict(study.best_params)
    model = RandomForestRegressor(
        random_state=SEED,
        **best_params,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    test_metrics = metrics_gpu(y_test, cp.asarray(pred).ravel())

    RFR_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, RFR_MODEL_PATH)
    result_path = RFR_RESULTS_DIR / "best_hyperparameters.json"
    result_path.write_text(
        json.dumps(
            {
                "model": "RandomForestRegressor",
                "best_params": best_params,
                "best_5_fold_cv_rmse": float(study.best_value),
                "total_study_trials": len(study.trials),
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best RFR hyperparameters: {best_params}")
    print(
        f"RFR test metrics: R2={test_metrics['r2']:.6f} | "
        f"RMSE={test_metrics['rmse']:.6f} | "
        f"MAE={test_metrics['mae']:.6f}"
    )
    print(f"Saved RFR model: {RFR_MODEL_PATH}")
    print(f"Saved RFR results: {result_path}")


# =========================
# BAYESIAN SEARCH
# =========================
def suggest_params(trial, kernel):
    params = {
        "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 1e-4, 5.0, log=True),
    }

    if kernel in ("rbf", "poly", "sigmoid"):
        gamma_mode = trial.suggest_categorical(
            "gamma_mode",
            ["scale", "auto", "numeric"],
        )
        if gamma_mode == "numeric":
            params["gamma"] = trial.suggest_float(
                "gamma",
                1e-4,
                5.0,
                log=True,
            )
        else:
            params["gamma"] = gamma_mode

    if kernel == "poly":
        params["coef0"] = trial.suggest_float("coef0", 0.0, 5.0)
        params["degree"] = trial.suggest_int("degree", 2, 4)

    if kernel == "sigmoid":
        params["coef0"] = trial.suggest_float("coef0", -5.0, 5.0)

    return params


def model_params_from_trial(kernel, trial_params):
    params = {
        "C": trial_params["C"],
        "epsilon": trial_params["epsilon"],
    }

    if kernel in ("rbf", "poly", "sigmoid"):
        gamma_mode = trial_params["gamma_mode"]
        params["gamma"] = (
            trial_params["gamma"] if gamma_mode == "numeric" else gamma_mode
        )

    if kernel in ("poly", "sigmoid"):
        params["coef0"] = trial_params["coef0"]

    if kernel == "poly":
        params["degree"] = trial_params["degree"]

    return params


def run_bayesian_search(kernel, X_train, y_train, folds):
    sampler = optuna.samplers.TPESampler(seed=SEED)
    storage = f"sqlite:///{STUDY_DB_PATH.as_posix()}"

    study = optuna.create_study(
        study_name=f"pm2.5-svr-{kernel}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
    )

    def objective(trial):
        params = suggest_params(trial, kernel)
        return evaluate_params(kernel, params, X_train, y_train, folds)

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )
    remaining_trials = max(0, TRIALS_PER_KERNEL - completed_trials)
    initial_trial_count = len(study.trials)
    max_new_attempts = remaining_trials * 2
    attempted_trials = 0
    while completed_trials < TRIALS_PER_KERNEL and attempted_trials < max_new_attempts:
        study.optimize(
            objective,
            n_trials=min(
                TRIALS_PER_KERNEL - completed_trials,
                max_new_attempts - attempted_trials,
            ),
            n_jobs=1,
            show_progress_bar=True,
        )
        attempted_trials = len(study.trials) - initial_trial_count
        completed_trials = sum(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.trials
        )

    failed_trials = sum(
        trial.state in {
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        }
        for trial in study.trials[initial_trial_count:]
    )
    print(
        f"{kernel.upper()} complete trials: {completed_trials}/"
        f"{TRIALS_PER_KERNEL} requested; {failed_trials} failed/pruned in this run; "
        f"total stored trials: {len(study.trials)}"
    )
    if completed_trials < TRIALS_PER_KERNEL:
        raise RuntimeError(
            f"{kernel} reached only {completed_trials}/{TRIALS_PER_KERNEL} "
            f"completed trials after {attempted_trials} attempts."
        )
    return study


# =========================
# FINAL FIT / SAVE
# =========================
def fit_final_and_test(kernel, best_params, X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = make_model(kernel, best_params)
    model.fit(X_train_scaled, y_train)
    pred_test = model.predict(X_test_scaled).ravel()

    test_metrics = metrics_gpu(y_test, pred_test)
    return test_metrics


def save_kernel_result(
    kernel,
    best_params,
    cv_rmse,
    test_metrics,
    total_trials,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULTS_DIR / f"{kernel}_best_hyperparameters.json"

    json_path.write_text(
        json.dumps(
            {
                "kernel": kernel,
                "best_params": best_params,
                "best_5_fold_cv_rmse": cv_rmse,
                "total_study_trials": total_trials,
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved: {json_path}")


# =========================
# MAIN
# =========================
def main():
    if not KERNELS_TO_TUNE and not TUNE_RFR:
        raise ValueError(
            "Enable at least one SVR kernel or set TUNE_RFR = True."
        )
    invalid_kernels = [
        kernel
        for kernel in KERNELS_TO_TUNE
        if kernel not in {"linear", "rbf", "poly", "sigmoid"}
    ]
    if invalid_kernels:
        raise ValueError(f"Unknown kernels in KERNELS_TO_TUNE: {invalid_kernels}")
    if KERNELS_TO_TUNE and TRIALS_PER_KERNEL < 1:
        raise ValueError("TRIALS_PER_KERNEL must be at least 1.")
    if TUNE_RFR and RFR_TRIALS < 1:
        raise ValueError("RFR_TRIALS must be at least 1 when TUNE_RFR is enabled.")

    print(f"GPU: {gpu_info()}")
    print(f"Kernels selected for this run: {KERNELS_TO_TUNE}")

    X_train_np, y_train_np, X_test_np, y_test_np = load_data()

    # Move once to GPU.
    X_train = cp.asarray(X_train_np, dtype=GPU_DTYPE)
    y_train = cp.asarray(y_train_np, dtype=GPU_DTYPE).ravel()
    X_test = cp.asarray(X_test_np, dtype=GPU_DTYPE)
    y_test = cp.asarray(y_test_np, dtype=GPU_DTYPE).ravel()

    folds = make_kfold_indices(len(X_train_np), CV_FOLDS, SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}

    for kernel in KERNELS_TO_TUNE:
        print("\n" + "=" * 80)
        print(f"TUNING {kernel.upper()} KERNEL")
        print("=" * 80)

        t0 = time.time()
        study = run_bayesian_search(
            kernel,
            X_train,
            y_train,
            folds,
        )
        best_params = model_params_from_trial(
            kernel,
            study.best_trial.params,
        )
        best_cv_rmse = float(study.best_value)

        print(f"Best 5-fold CV RMSE: {best_cv_rmse:.6f}")
        print("Best hyperparameters:")
        for k, v in best_params.items():
            print(f"  {k:10s} = {v}")

        test_metrics = fit_final_and_test(
            kernel, best_params, X_train, y_train, X_test, y_test
        )

        print(
            f"Test metrics: R2={test_metrics['r2']:.6f} | "
            f"RMSE={test_metrics['rmse']:.6f} | "
            f"MAE={test_metrics['mae']:.6f}"
        )

        save_kernel_result(
            kernel=kernel,
            best_params=best_params,
            cv_rmse=best_cv_rmse,
            test_metrics=test_metrics,
            total_trials=len(study.trials),
        )

        summary[kernel] = {
            "kernel": kernel,
            "best_params": best_params,
            "best_5_fold_cv_rmse": best_cv_rmse,
            "total_study_trials": len(study.trials),
            "test_metrics": test_metrics,
            "seconds": round(time.time() - t0, 2),
        }

    if TUNE_RFR:
        print("\n" + "=" * 80)
        print("TUNING RANDOM FOREST REGRESSOR")
        print("=" * 80)
        rfr_study = run_rfr_bayesian_search(
            X_train,
            y_train,
            folds,
        )
        fit_final_rfr_and_save(
            rfr_study,
            X_train,
            y_train,
            X_test,
            y_test,
        )

    if summary:
        summary_path = RESULTS_DIR / "best_hyperparameters_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()