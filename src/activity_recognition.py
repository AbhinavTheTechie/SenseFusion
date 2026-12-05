
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import (
    SENSOR_COLUMNS,
    SAMPLING_RATE
)

from sensor_health import (
    WINDOW_SIZE,
    inject_failure
)

from reconstruction import (
    DATA_DIR,
    MODEL_DIR
)

from recalibration import run_pipeline


# --------------------------------------------------
# 1. Activity labels
# --------------------------------------------------

ACTIVITY_NAMES = {
    -1: "Unavailable",
    0: "Unlabeled activity",
    1: "Standing",
    2: "Sitting",
    3: "Lying down",
    4: "Walking",
    5: "Climbing stairs",
    6: "Waist bends",
    7: "Arm elevation",
    8: "Crouching",
    9: "Cycling",
    10: "Jogging",
    11: "Running",
    12: "Jumping"
}


# --------------------------------------------------
# 2. Extract statistical features
# --------------------------------------------------

def extract_features(windows):

    # Expected shape:
    # number of windows x 50 samples x 23 channels

    windows = np.asarray(
        windows, dtype=np.float32
    )

    mean = windows.mean(axis=1)

    std = windows.std(axis=1)

    minimum = windows.min(axis=1)

    maximum = windows.max(axis=1)

    rms = np.sqrt(
        np.mean(windows ** 2, axis=1)
    )

    mean_difference = np.mean(
        np.abs(np.diff(windows, axis=1)),
        axis=1
    )

    features = np.concatenate(
        [
            mean,
            std,
            minimum,
            maximum,
            rms,
            mean_difference
        ],
        axis=1
    )

    return features


# --------------------------------------------------
# 3. Prepare labeled training windows
# --------------------------------------------------

def prepare_activity_data(df):

    X_parts = []
    y_parts = []

    for subject_id, subject in df.groupby(
        "subject_id"
    ):

        subject = subject.sort_values(
            "sample_index"
        )

        values = subject[
            SENSOR_COLUMNS
        ].to_numpy(dtype=np.float32)

        labels = subject[
            "activity"
        ].to_numpy()

        usable = (
            len(values) // WINDOW_SIZE
        ) * WINDOW_SIZE

        windows = values[:usable].reshape(
            -1,
            WINDOW_SIZE,
            len(SENSOR_COLUMNS)
        )

        label_windows = labels[:usable].reshape(
            -1, WINDOW_SIZE
        )

        # Retain windows containing one activity
        pure = np.all(
            label_windows == label_windows[:, :1],
            axis=1
        )

        # Exclude the unlabeled activity class
        valid = pure & (label_windows[:, 0] != 0)

        X = extract_features(windows[valid])

        y = label_windows[valid, 0]

        X_parts.append(X)
        y_parts.append(y)

        print(
            f"Subject {subject_id:02d}: "
            f"{len(y):,} labeled windows"
        )

    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0)
    )


# --------------------------------------------------
# 4. Predict activity safely
# --------------------------------------------------

def classify_window(artifact, window):

    window = np.asarray(
        window, dtype=np.float32
    )

    expected_shape = (
        WINDOW_SIZE,
        len(SENSOR_COLUMNS)
    )

    # Do not classify incomplete sensor windows
    if window.shape != expected_shape:
        return -1, 0.0

    if not np.isfinite(window).all():
        return -1, 0.0

    X = extract_features(
        window[np.newaxis, :, :]
    )

    model = artifact["model"]

    probabilities = model.predict_proba(X)[0]

    index = int(np.argmax(probabilities))

    label = int(model.classes_[index])

    score = float(probabilities[index])

    return label, score


# --------------------------------------------------
# 5. Find continuous activity recordings
# --------------------------------------------------

def find_activity_segments(subject):

    subject = subject.sort_values(
        "sample_index"
    )

    values = subject[
        SENSOR_COLUMNS
    ].to_numpy(dtype=np.float32)

    labels = subject[
        "activity"
    ].to_numpy()

    usable = (
        len(values) // WINDOW_SIZE
    ) * WINDOW_SIZE

    label_windows = labels[:usable].reshape(
        -1, WINDOW_SIZE
    )

    pure = np.all(
        label_windows == label_windows[:, :1],
        axis=1
    )

    segments = []

    for label in range(1, 13):

        indices = np.flatnonzero(
            pure & (label_windows[:, 0] == label)
        )

        if len(indices) == 0:
            continue

        # Split into continuous recording segments
        runs = np.split(
            indices,
            np.where(np.diff(indices) != 1)[0] + 1
        )

        longest = max(runs, key=len)

        duration = min(20, len(longest))

        # Allow time for history and recovery
        if duration < 6:
            continue

        start = int(longest[0]) * WINDOW_SIZE

        end = start + duration * WINDOW_SIZE

        segments.append((
            label,
            values[start:end].copy()
        ))

    return segments


# --------------------------------------------------
# 6. Compare classification conditions
# --------------------------------------------------

def evaluate_faults(
    classifier,
    validation_df,
    reconstructions,
    calibrations,
    thresholds
):

    subject = validation_df[
        validation_df["subject_id"] == 8
    ]

    segments = find_activity_segments(subject)

    # Apply each failure scenario to each activity
    scenarios = {
        "wrist_dropout": [
            ("wrist", "dropout")
        ],

        "ankle_stuck": [
            ("ankle", "stuck")
        ],

        "chest_noise": [
            ("chest", "noise")
        ],

        "dual_dropout": [
            ("chest", "dropout"),
            ("wrist", "dropout")
        ]
    }

    rng = np.random.default_rng(42)

    records = []

    for label, original in segments:

        print(
            "Evaluating:",
            ACTIVITY_NAMES[label]
        )

        duration = len(original) // WINDOW_SIZE

        start_sec = 2
        end_sec = min(12, duration - 2)

        for scenario, faults in scenarios.items():

            corrupted = original.copy()

            for device, fault in faults:

                inject_failure(
                    corrupted,
                    device,
                    fault,
                    start_sec,
                    end_sec,
                    thresholds,
                    rng
                )

            # Run our integrated SenseFusion pipeline
            result = run_pipeline(
                corrupted,
                reconstructions,
                calibrations,
                thresholds
            )

            # Simple baseline:
            # Replace rejected readings with
            # training-set channel averages
            mean_filled = np.where(
                result["source"] == "observed",
                corrupted,
                classifier["channel_mean"]
            )

            # Evaluate only the injected fault period
            for second in range(start_sec, end_sec):

                start = second * WINDOW_SIZE

                end = start + WINDOW_SIZE

                clean_window = original[start:end]

                baseline_window = mean_filled[start:end]

                fused_window = result[
                    "output"
                ][start:end]

                # Condition 1: All sensors healthy
                clean_pred, _ = classify_window(
                    classifier,
                    clean_window
                )

                # Condition 2: Simple mean replacement
                if np.any(
                    result["source"][start:end]
                    == "observed"
                ):

                    baseline_pred, _ = classify_window(
                        classifier,
                        baseline_window
                    )

                else:
                    baseline_pred = -1

                # Condition 3: SenseFusion reconstruction
                fusion_pred, fusion_score = (
                    classify_window(
                        classifier,
                        fused_window
                    )
                )

                records.append({
                    "activity": label,
                    "activity_name": ACTIVITY_NAMES[label],
                    "scenario": scenario,
                    "second": second,
                    "clean_prediction": clean_pred,
                    "baseline_prediction": baseline_pred,
                    "sensefusion_prediction": fusion_pred,
                    "sensefusion_model_score": fusion_score
                })

    return pd.DataFrame(records)


# --------------------------------------------------
# 7. Calculate evaluation metrics
# --------------------------------------------------

def calculate_metrics(results):

    summaries = []

    y_true = results["activity"]

    labels = sorted(y_true.unique())

    conditions = {
        "Healthy sensors": "clean_prediction",

        "Mean replacement": "baseline_prediction",

        "SenseFusion": "sensefusion_prediction"
    }

    for condition, column in conditions.items():

        predictions = results[column]

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        macro_f1 = f1_score(
            y_true,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        )

        abstention = (
            predictions == -1
        ).mean()

        summaries.append({
            "condition": condition,
            "windows": len(results),
            "accuracy_percent": accuracy * 100,
            "macro_f1": macro_f1,
            "abstention_percent": abstention * 100
        })

    return pd.DataFrame(summaries)


# --------------------------------------------------
# 8. Train and evaluate the activity classifier
# --------------------------------------------------

def main():

    print("SENSEFUSION - ACTIVITY RECOGNITION")
    print("=" * 65)

    train_df = pd.read_parquet(
        DATA_DIR / "train.parquet"
    )

    validation_df = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    print("\nPREPARING TRAINING DATA")
    print("-" * 65)

    X_train, y_train = prepare_activity_data(
        train_df
    )

    print(
        "\nTraining windows:",
        len(X_train)
    )

    print(
        "Input features:",
        X_train.shape[1]
    )

    print(
        "Activity classes:",
        len(np.unique(y_train))
    )

    # Train on original healthy sensor recordings
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=2
    )

    print("\nTraining Random Forest Classifier...")

    model.fit(X_train, y_train)

    print("Activity classifier trained!")

    classifier = {
        "model": model,

        "activity_names": ACTIVITY_NAMES,

        "channel_mean": train_df[
            SENSOR_COLUMNS
        ].mean().to_numpy(),

        "window_size": WINDOW_SIZE
    }

    # Save the trained activity model
    joblib.dump(
        classifier,
        MODEL_DIR / "activity.joblib",
        compress=3
    )

    # Load previous SenseFusion modules
    reconstructions = joblib.load(
        MODEL_DIR / "reconstruction.joblib"
    )

    calibrations = joblib.load(
        MODEL_DIR / "uncertainty.joblib"
    )

    thresholds = np.load(
        MODEL_DIR / "sensor_thresholds.npy"
    )

    print("\nCONTEXT-AWARE VALIDATION")
    print("-" * 65)
    print("Validation subject: 8")

    results = evaluate_faults(
        classifier,
        validation_df,
        reconstructions,
        calibrations,
        thresholds
    )

    if results.empty:
        raise ValueError(
            "No eligible activity windows found"
        )

    summary = calculate_metrics(results)

    print("\nCLASSIFICATION RESULTS")
    print("=" * 65)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nRESULTS BY FAILURE SCENARIO")
    print("-" * 65)

    scenario_summaries = []

    for scenario, rows in results.groupby(
        "scenario"
    ):

        print(f"\n{scenario.upper()}")

        scenario_summary = calculate_metrics(rows)

        print(
            scenario_summary.round(4).to_string(
                index=False
            )
        )

        scenario_summary["scenario"] = scenario

        scenario_summaries.append(
            scenario_summary
        )

    # Save genuine experiment results
    results.to_csv(
        MODEL_DIR / "activity_predictions.csv",
        index=False
    )

    summary.to_csv(
        MODEL_DIR / "activity_validation.csv",
        index=False
    )

    pd.concat(
        scenario_summaries,
        ignore_index=True
    ).to_csv(
        MODEL_DIR / "activity_scenarios.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print(
        "Evaluated activity classes:",
        results["activity"].nunique()
    )

    print(
        "Total evaluated windows:",
        len(results)
    )

    print("Activity model saved!")
    print("Experiment results saved!")
    print("Activity recognition completed!")


if __name__ == "__main__":
    main()
