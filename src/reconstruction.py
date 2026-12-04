
from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import ExtraTreesRegressor

from preprocessing import (
    SENSOR_COLUMNS,
    SENSOR_GROUPS
)

from sensor_health import GROUP_INDICES


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

DEVICES = list(SENSOR_GROUPS.keys())

# Historical readings at 50 Hz
LAGS = [0, 5, 25, 50]

RANDOM_STATE = 42

# Training samples selected from each subject
SAMPLES_PER_SUBJECT = 5000

# Evaluate every tenth validation sample
VALIDATION_STRIDE = 10


# --------------------------------------------------
# 2. Identify available and missing channels
# --------------------------------------------------

def get_channels(devices):

    return [
        index
        for device in devices
        for index in GROUP_INDICES[device]
    ]


# --------------------------------------------------
# 3. Construct historical sensor features
# --------------------------------------------------

def make_features(values, rows, available_indices):

    features = []

    for lag in LAGS:

        historical_rows = rows - lag

        if np.any(historical_rows < 0):
            raise ValueError("Insufficient sensor history")

        readings = values[
            np.ix_(
                historical_rows,
                available_indices
            )
        ]

        features.append(readings)

    X = np.concatenate(features, axis=1)

    if not np.isfinite(X).all():
        raise ValueError(
            "Available sensor history contains invalid values"
        )

    return X.astype(np.float32)


# --------------------------------------------------
# 4. Prepare supervised learning examples
# --------------------------------------------------

def prepare_examples(
    df, failed_devices, training=False
):

    available_devices = [
        device
        for device in DEVICES
        if device not in failed_devices
    ]

    available_indices = get_channels(
        available_devices
    )

    target_indices = get_channels(
        failed_devices
    )

    X_parts = []
    y_parts = []

    rng = np.random.default_rng(RANDOM_STATE)

    # Process each subject independently
    for _, subject in df.groupby("subject_id"):

        subject = subject.sort_values("sample_index")

        values = subject[
            SENSOR_COLUMNS
        ].to_numpy(dtype=np.float32)

        # Ensure enough historical measurements
        candidates = np.arange(
            max(LAGS), len(values)
        )

        if training:

            sample_count = min(
                SAMPLES_PER_SUBJECT,
                len(candidates)
            )

            rows = np.sort(
                rng.choice(
                    candidates,
                    size=sample_count,
                    replace=False
                )
            )

        else:

            rows = candidates[::VALIDATION_STRIDE]

        # Preserve the real target measurements
        y = values[
            np.ix_(rows, target_indices)
        ].copy()

        # Simulate unavailable devices
        observed = values.copy()
        observed[:, target_indices] = np.nan

        # Only available devices become model inputs
        X = make_features(
            observed,
            rows,
            available_indices
        )

        X_parts.append(X)
        y_parts.append(y)

    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        available_indices,
        target_indices
    )


# --------------------------------------------------
# 5. Train an individual reconstruction model
# --------------------------------------------------

def train_model(train_df, failed_devices):

    X, y, available, targets = prepare_examples(
        train_df,
        failed_devices,
        training=True
    )

    # Standardize target channels using training data
    target_mean = y.mean(axis=0)

    target_scale = np.maximum(
        y.std(axis=0),
        1e-6
    )

    y_scaled = (
        y - target_mean
    ) / target_scale

    model = ExtraTreesRegressor(
        n_estimators=24,
        max_depth=16,
        max_leaf_nodes=1024,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    print(f"Training examples: {len(X):,}")
    print(f"Input features: {X.shape[1]}")
    print(f"Output channels: {y.shape[1]}")

    model.fit(X, y_scaled)

    return {
        "model": model,
        "failed_devices": failed_devices,
        "available_indices": available,
        "target_indices": targets,
        "target_mean": target_mean,
        "target_scale": target_scale,
        "lags": LAGS.copy()
    }


# --------------------------------------------------
# 6. Predict missing measurements
# --------------------------------------------------

def predict_model(artifact, X):

    scaled_predictions = artifact[
        "model"
    ].predict(X)

    # Convert predictions back to original units
    predictions = (
        scaled_predictions
        * artifact["target_scale"]
        + artifact["target_mean"]
    )

    return predictions


# --------------------------------------------------
# 7. Evaluate reconstruction performance
# --------------------------------------------------

def evaluate_model(
    artifact, validation_df
):

    X, y, _, _ = prepare_examples(
        validation_df,
        artifact["failed_devices"],
        training=False
    )

    predictions = predict_model(
        artifact, X
    )

    scale = artifact["target_scale"]

    # Normalize errors because channels
    # have different measurement units
    errors = (
        predictions - y
    ) / scale

    normalized_mae = np.mean(
        np.abs(errors)
    )

    normalized_rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    # Baseline: predict the training mean
    baseline_errors = (
        artifact["target_mean"] - y
    ) / scale

    baseline_mae = np.mean(
        np.abs(baseline_errors)
    )

    improvement = (
        1 - normalized_mae
        / max(baseline_mae, 1e-8)
    ) * 100

    print(f"Validation examples: {len(X):,}")

    print(
        f"Baseline normalized MAE: "
        f"{baseline_mae:.4f}"
    )

    print(
        f"AI normalized MAE: "
        f"{normalized_mae:.4f}"
    )

    print(
        f"AI normalized RMSE: "
        f"{normalized_rmse:.4f}"
    )

    print(
        f"Improvement over baseline: "
        f"{improvement:.2f}%"
    )

    return {
        "baseline_mae": float(baseline_mae),
        "normalized_mae": float(normalized_mae),
        "normalized_rmse": float(normalized_rmse),
        "improvement_percent": float(improvement)
    }


# --------------------------------------------------
# 8. Train all six failure configurations
# --------------------------------------------------

def main():

    print("SENSEFUSION - MULTIMODAL RECONSTRUCTION")
    print("=" * 60)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df = pd.read_parquet(
        DATA_DIR / "train.parquet"
    )

    validation_df = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    # All single-device and two-device failures
    scenarios = [
        scenario
        for count in [1, 2]
        for scenario in combinations(
            DEVICES, count
        )
    ]

    artifacts = {}
    results = []

    total_start = perf_counter()

    for number, failed_devices in enumerate(
        scenarios, start=1
    ):

        failed_devices = list(failed_devices)

        key = "+".join(failed_devices)

        print(f"\nMODEL {number}/{len(scenarios)}")
        print("-" * 60)

        print("Failed devices:", key)

        print(
            "Available devices:",
            [
                device
                for device in DEVICES
                if device not in failed_devices
            ]
        )

        start = perf_counter()

        artifact = train_model(
            train_df,
            failed_devices
        )

        print("Training completed!")

        metrics = evaluate_model(
            artifact,
            validation_df
        )

        artifacts[key] = artifact

        results.append({
            "failed_devices": key,
            **metrics
        })

        print(
            f"Elapsed time: "
            f"{perf_counter() - start:.2f} seconds"
        )

    # Save trained models and experiment results
    model_path = (
        MODEL_DIR / "reconstruction.joblib"
    )

    joblib.dump(
        artifacts,
        model_path,
        compress=3
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        MODEL_DIR / "reconstruction_validation.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nModels saved:", len(artifacts))

    print(
        f"Model file size: "
        f"{model_path.stat().st_size / 1024**2:.2f} MB"
    )

    print(
        f"Total elapsed time: "
        f"{perf_counter() - total_start:.2f} seconds"
    )

    print("Reconstruction training completed!")


if __name__ == "__main__":
    main()
