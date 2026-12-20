import csv
import json
import math
import time
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np
import pandas as pd
from cuml.svm import SVR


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
CV_FOLDS = 5
MAX_ITER = 100_000
TOLERANCE = 1e-3


KERNEL_GRIDS = {
    "linear": {
        "C": [
            0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
            7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0,
        ],
        "epsilon": [
            0.0005, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05,
            0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0,
        ],
    },
    "rbf": {
        "C": [
            0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0,
            20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0,
        ],
        "gamma": [
            "scale", "auto", 0.0005, 0.001, 0.0025, 0.005, 0.0075,
            0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5,
        ],
        "epsilon": [
            0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15,
            0.2, 0.3, 0.5, 0.75, 1.0,
        ],
    },
    "poly": {
        "degree": [2, 3, 4],
        "C": [
            0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0,
            30.0, 50.0,
        ],
        "gamma": [
            "scale", "auto", 0.001, 0.005, 0.01, 0.025, 0.05, 0.075,
            0.1, 0.2,
        ],
        "coef0": [0.0, 0.25, 0.5, 1.0, 1.5, 2.0],
        "epsilon": [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5],
    },
    "sigmoid": {
        "C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0],
        "gamma": [
            "scale", "auto", 0.0005, 0.001, 0.0025, 0.005, 0.01,
            0.025, 0.05,
        ],
        "coef0": [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0],
        "epsilon": [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5],
    },
}


def load_data():
    train_df = pd.read_csv(TRAIN_PATH).dropna()
    test_df = pd.read_csv(TEST_PATH).dropna()
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    for path, frame in ((TRAIN_PATH, train_df), (TEST_PATH, test_df)):
        missing = [column for column in required_columns if column not in frame]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    if len(X_train) < CV_FOLDS:
        raise ValueError(
            f"Need at least {CV_FOLDS} non-empty training rows for "
            f"{CV_FOLDS}-fold cross-validation; found {len(X_train)}."
        )
    if len(X_test) == 0:
        raise ValueError("The test dataset has no non-empty rows.")
    for name, values in (
        ("training features", X_train),
        ("training target", y_train),
        ("test features", X_test),
        ("test target", y_test),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contain non-finite values.")

    return X_train, y_train, X_test, y_test


def scale_features(X_train, X_test):
    train_gpu = cp.asarray(X_train, dtype=cp.float64)
    test_gpu = cp.asarray(X_test, dtype=cp.float64)
    mean = train_gpu.mean(axis=0)
    scale = train_gpu.std(axis=0)
    scale = cp.where(scale == 0, 1.0, scale)
    return (train_gpu - mean) / scale, (test_gpu - mean) / scale


def make_kfold_indices(n_samples, n_splits):
    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    folds = []
    start = 0
    for fold_size in fold_sizes:
        stop = start + fold_size
        validation_indices = indices[start:stop]
        training_indices = np.concatenate((indices[:start], indices[stop:]))
        folds.append(
            (cp.asarray(training_indices), cp.asarray(validation_indices))
        )
        start = stop
    return folds


def make_model(kernel, parameters):
    return SVR(
        kernel=kernel,
        max_iter=MAX_ITER,
        tol=TOLERANCE,
        output_type="cupy",
        **parameters,
    )


def rmse(y_true, y_pred):
    return float(cp.sqrt(cp.mean((y_true - y_pred) ** 2)).item())


def calculate_metrics(y_true, y_pred):
    residuals = y_true - y_pred
    rmse_value = float(cp.sqrt(cp.mean(residuals**2)).item())
    mae_value = float(cp.mean(cp.abs(residuals)).item())
    total_sum_squares = cp.sum((y_true - cp.mean(y_true)) ** 2)
    r2_value = float((1 - cp.sum(residuals**2) / total_sum_squares).item())
    return {"r2": r2_value, "rmse": rmse_value, "mae": mae_value}


def parameter_combinations(grid):
    names = tuple(grid)
    for values in product(*(grid[name] for name in names)):
        yield dict(zip(names, values))


def tune_kernel(kernel, grid, X_train, y_train, folds):
    combinations = list(parameter_combinations(grid))
    result_path = RESULTS_DIR / f"{kernel}_cv_results.csv"
    best_parameters = None
    best_cv_rmse = math.inf
    started_at = time.monotonic()

    with result_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=[
                "kernel",
                "parameters",
                "fold_rmse",
                "mean_cv_rmse",
            ],
        )
        writer.writeheader()

        for candidate_number, parameters in enumerate(combinations, start=1):
            fold_scores = []
            for train_indices, validation_indices in folds:
                model = make_model(kernel, parameters)
                model.fit(
                    X_train[train_indices],
                    y_train[train_indices],
                )
                predictions = model.predict(X_train[validation_indices])
                fold_rmse = rmse(
                    y_train[validation_indices],
                    predictions,
                )
                if not math.isfinite(fold_rmse):
                    raise FloatingPointError(
                        f"{kernel} SVR produced a non-finite validation RMSE "
                        f"for parameters {parameters}."
                    )
                fold_scores.append(fold_rmse)
                del model

            mean_cv_rmse = float(np.mean(fold_scores))
            writer.writerow(
                {
                    "kernel": kernel,
                    "parameters": json.dumps(parameters, sort_keys=True),
                    "fold_rmse": json.dumps(fold_scores),
                    "mean_cv_rmse": mean_cv_rmse,
                }
            )
            result_file.flush()

            if mean_cv_rmse < best_cv_rmse:
                best_cv_rmse = mean_cv_rmse
                best_parameters = parameters

            if (
                candidate_number == 1
                or candidate_number % 100 == 0
                or candidate_number == len(combinations)
            ):
                elapsed = time.monotonic() - started_at
                print(
                    f"\r{kernel.upper():7s}: {candidate_number:,}/"
                    f"{len(combinations):,} combinations | "
                    f"best CV RMSE {best_cv_rmse:.4f} | "
                    f"{elapsed / 60:.1f} min elapsed",
                    end="\n" if candidate_number == len(combinations) else "",
                    flush=True,
                )

    if best_parameters is None:
        raise RuntimeError(f"No parameter combinations were evaluated for {kernel}.")
    return best_parameters, best_cv_rmse, result_path


def main():
    device_count = cp.cuda.runtime.getDeviceCount()
    if device_count < 1:
        raise RuntimeError(
            "No CUDA GPU is available. Run this script in WSL2 with the "
            "NVIDIA GPU driver and RAPIDS cuML installed."
        )

    device_id = cp.cuda.Device().id
    device_name = cp.cuda.runtime.getDeviceProperties(device_id)["name"]
    if isinstance(device_name, bytes):
        device_name = device_name.decode("utf-8")
    print(f"GPU: {device_name}")

    X_train, y_train, X_test, y_test = load_data()
    X_train_gpu, X_test_gpu = scale_features(X_train, X_test)
    y_train_gpu = cp.asarray(y_train, dtype=cp.float64)
    y_test_gpu = cp.asarray(y_test, dtype=cp.float64)
    folds = make_kfold_indices(len(y_train), CV_FOLDS)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    total_combinations = sum(
        math.prod(len(values) for values in grid.values())
        for grid in KERNEL_GRIDS.values()
    )
    print(
        f"Training rows: {len(y_train)} | Test rows: {len(y_test)} | "
        f"Total parameter combinations: {total_combinations:,} "
        f"({CV_FOLDS}-fold CV)"
    )

    best_results = {}
    best_output_path = RESULTS_DIR / "best_hyperparameters.json"
    for kernel, grid in KERNEL_GRIDS.items():
        candidate_count = math.prod(len(values) for values in grid.values())
        print(f"\nTuning {kernel.upper()} SVR ({candidate_count:,} combinations)")
        best_parameters, best_cv_rmse, result_path = tune_kernel(
            kernel,
            grid,
            X_train_gpu,
            y_train_gpu,
            folds,
        )

        final_model = make_model(kernel, best_parameters)
        final_model.fit(X_train_gpu, y_train_gpu)
        test_predictions = final_model.predict(X_test_gpu)
        test_metrics = calculate_metrics(y_test_gpu, test_predictions)

        best_results[kernel] = {
            "kernel": kernel,
            **best_parameters,
            "best_5_fold_cv_rmse": best_cv_rmse,
            "test_metrics": test_metrics,
            "cv_results_csv": str(result_path.relative_to(ROOT_DIR)),
        }
        best_output_path.write_text(
            json.dumps(best_results, indent=2),
            encoding="utf-8",
        )

        print(f"\nBest {kernel.upper()} parameters:")
        print(json.dumps(best_parameters, indent=2))
        print(f"Best 5-fold CV RMSE: {best_cv_rmse:.4f} µg/m³")
        print(
            "Test metrics: "
            f"R² = {test_metrics['r2']:.4f} | "
            f"RMSE = {test_metrics['rmse']:.4f} µg/m³ | "
            f"MAE = {test_metrics['mae']:.4f} µg/m³"
        )
        del final_model

    print(f"\nBest settings saved to: {best_output_path}")
    print(f"Per-combination CV scores saved under: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
