
import numpy as np
import pandas as pd
import joblib

from preprocessing import SENSOR_COLUMNS

from reconstruction import (
    DATA_DIR,
    MODEL_DIR,
    prepare_examples
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

TARGET_COVERAGE = 0.90

# Minimum uncertainty in standardized units
SPREAD_FLOOR = 0.10


# --------------------------------------------------
# 2. Obtain predictions from individual trees
# --------------------------------------------------

def ensemble_statistics(artifact, X):

    model = artifact["model"]

    X = np.asarray(X, dtype=np.float32)

    # Obtain predictions from every decision tree
    tree_predictions = np.stack([
        tree.predict(X)
        for tree in model.estimators_
    ], axis=0)

    # Average prediction
    mean_scaled = tree_predictions.mean(axis=0)

    # Measure disagreement between trees
    spread_scaled = tree_predictions.std(axis=0)

    # Prevent unrealistically small uncertainty
    spread_scaled = np.maximum(
        spread_scaled,
        SPREAD_FLOOR
    )

    # Convert predictions to original sensor units
    prediction = (
        mean_scaled * artifact["target_scale"]
        + artifact["target_mean"]
    )

    # Convert uncertainty to original sensor units
    uncertainty_scale = (
        spread_scaled * artifact["target_scale"]
    )

    return prediction, uncertainty_scale


# --------------------------------------------------
# 3. Calibrate prediction intervals
# --------------------------------------------------

def calibrate_model(artifact, calibration_df):

    X, y, _, _ = prepare_examples(
        calibration_df,
        artifact["failed_devices"],
        training=False
    )

    prediction, uncertainty_scale = (
        ensemble_statistics(artifact, X)
    )

    # Calculate actual prediction errors
    absolute_errors = np.abs(y - prediction)

    # Normalize errors by estimated uncertainty
    scores = (
        absolute_errors / uncertainty_scale
    )

    # Finite-sample conformal quantile rank
    n = len(scores)

    rank = int(
        np.ceil((n + 1) * TARGET_COVERAGE)
    )

    if rank > n:
        raise ValueError(
            "Insufficient calibration samples"
        )

    # Calculate a separate factor for each channel
    factors = np.partition(
        scores,
        rank - 1,
        axis=0
    )[rank - 1]

    return {
        "factors": factors,
        "target_coverage": TARGET_COVERAGE,
        "spread_floor": SPREAD_FLOOR,
        "calibration_samples": n,
        "calibration_subject": 7
    }


# --------------------------------------------------
# 4. Generate predictions with uncertainty
# --------------------------------------------------

def predict_with_uncertainty(
    artifact, calibration, X
):

    prediction, uncertainty_scale = (
        ensemble_statistics(artifact, X)
    )

    # Calibrated interval half-width
    half_width = (
        calibration["factors"]
        * uncertainty_scale
    )

    lower_bound = prediction - half_width
    upper_bound = prediction + half_width

    return (
        prediction,
        lower_bound,
        upper_bound
    )


# --------------------------------------------------
# 5. Evaluate prediction intervals
# --------------------------------------------------

def evaluate_uncertainty(
    artifact, calibration, evaluation_df
):

    X, y, _, _ = prepare_examples(
        evaluation_df,
        artifact["failed_devices"],
        training=False
    )

    prediction, lower, upper = (
        predict_with_uncertainty(
            artifact,
            calibration,
            X
        )
    )

    # Check whether actual values fall
    # inside the predicted intervals
    covered = (
        (y >= lower) & (y <= upper)
    )

    # Overall empirical coverage
    coverage = covered.mean()

    # Width of each prediction interval
    widths = upper - lower

    # Normalize widths across sensor units
    normalized_widths = (
        widths / artifact["target_scale"]
    )

    mean_width = normalized_widths.mean()

    coverage_per_channel = covered.mean(
        axis=0
    )

    width_per_channel = normalized_widths.mean(
        axis=0
    )

    metrics = {
        "evaluation_samples": len(X),

        "coverage_percent": float(
            coverage * 100
        ),

        "mean_normalized_width": float(
            mean_width
        ),

        "minimum_channel_coverage": float(
            coverage_per_channel.min() * 100
        ),

        "maximum_channel_coverage": float(
            coverage_per_channel.max() * 100
        )
    }

    # Individual channel results
    channel_results = []

    for i, channel_index in enumerate(
        artifact["target_indices"]
    ):

        channel_results.append({
            "channel": SENSOR_COLUMNS[channel_index],

            "coverage_percent": float(
                coverage_per_channel[i] * 100
            ),

            "normalized_width": float(
                width_per_channel[i]
            )
        })

    return metrics, channel_results


# --------------------------------------------------
# 6. Calibrate all six reconstruction models
# --------------------------------------------------

def main():

    print("SENSEFUSION - UNCERTAINTY ESTIMATION")
    print("=" * 60)

    model_path = (
        MODEL_DIR / "reconstruction.joblib"
    )

    artifacts = joblib.load(model_path)

    validation_df = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    # Separate calibration and evaluation subjects
    calibration_df = validation_df[
        validation_df["subject_id"] == 7
    ]

    evaluation_df = validation_df[
        validation_df["subject_id"] == 8
    ]

    print("Reconstruction models:", len(artifacts))
    print("Calibration subject: 7")
    print("Evaluation subject: 8")

    print(
        f"Target coverage: "
        f"{TARGET_COVERAGE * 100:.0f}%"
    )

    calibrations = {}
    results = []
    all_channel_results = []

    for number, (key, artifact) in enumerate(
        artifacts.items(), start=1
    ):

        print(f"\nMODEL {number}/{len(artifacts)}")
        print("-" * 60)
        print("Failed devices:", key)

        # Learn uncertainty calibration factors
        calibration = calibrate_model(
            artifact,
            calibration_df
        )

        calibrations[key] = calibration

        print(
            "Calibration samples:",
            calibration["calibration_samples"]
        )

        # Evaluate on the separate subject
        metrics, channel_results = (
            evaluate_uncertainty(
                artifact,
                calibration,
                evaluation_df
            )
        )

        print(
            "Evaluation samples:",
            metrics["evaluation_samples"]
        )

        print(
            f"Empirical coverage: "
            f"{metrics['coverage_percent']:.2f}%"
        )

        print(
            f"Mean normalized interval width: "
            f"{metrics['mean_normalized_width']:.4f}"
        )

        print(
            f"Minimum channel coverage: "
            f"{metrics['minimum_channel_coverage']:.2f}%"
        )

        print(
            f"Maximum channel coverage: "
            f"{metrics['maximum_channel_coverage']:.2f}%"
        )

        results.append({
            "failed_devices": key,
            **metrics
        })

        for row in channel_results:

            all_channel_results.append({
                "failed_devices": key,
                **row
            })

    # Save calibrated uncertainty parameters
    joblib.dump(
        calibrations,
        MODEL_DIR / "uncertainty.joblib",
        compress=3
    )

    # Save overall diagnostic results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        MODEL_DIR / "uncertainty_validation.csv",
        index=False
    )

    # Save individual sensor channel results
    pd.DataFrame(all_channel_results).to_csv(
        MODEL_DIR / "uncertainty_channels.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("UNCERTAINTY VALIDATION SUMMARY")
    print("=" * 60)

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    print("\nCalibrated models:", len(calibrations))
    print("Calibration parameters saved!")
    print("Validation results saved!")
    print("Channel-level results saved!")
    print("Uncertainty estimation completed!")


if __name__ == "__main__":
    main()
