
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from preprocessing import SENSOR_COLUMNS

from sensor_health import (
    GROUP_INDICES,
    WINDOW_SIZE,
    inject_failure
)

from reconstruction import (
    DATA_DIR,
    MODEL_DIR,
    DEVICES,
    evaluate_model
)

from uncertainty import evaluate_uncertainty

from recalibration import run_pipeline

from activity_recognition import (
    ACTIVITY_NAMES,
    classify_window,
    find_activity_segments
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

SCENARIOS = {
    "chest_noise": [
        ("chest", "noise")
    ],

    "ankle_stuck": [
        ("ankle", "stuck")
    ],

    "wrist_dropout": [
        ("wrist", "dropout")
    ],

    "chest_ankle_dropout": [
        ("chest", "dropout"),
        ("ankle", "dropout")
    ],

    "chest_wrist_dropout": [
        ("chest", "dropout"),
        ("wrist", "dropout")
    ],

    "ankle_wrist_dropout": [
        ("ankle", "dropout"),
        ("wrist", "dropout")
    ],

    "total_dropout": [
        ("chest", "dropout"),
        ("ankle", "dropout"),
        ("wrist", "dropout")
    ]
}


# --------------------------------------------------
# 2. Evaluate reconstruction and uncertainty
#    on the complete test recordings
# --------------------------------------------------

def evaluate_offline(
    test_df, artifacts, calibrations
):

    reconstruction_rows = []
    uncertainty_rows = []
    channel_rows = []

    for key, artifact in artifacts.items():

        print(f"\nFailed devices: {key}")

        metrics = evaluate_model(
            artifact, test_df
        )

        reconstruction_rows.append({
            "failed_devices": key,
            **metrics
        })

        uncertainty_metrics, channels = (
            evaluate_uncertainty(
                artifact,
                calibrations[key],
                test_df
            )
        )

        uncertainty_rows.append({
            "failed_devices": key,
            **uncertainty_metrics
        })

        for channel in channels:

            channel_rows.append({
                "failed_devices": key,
                **channel
            })

        print(
            "Test interval coverage: "
            f"{uncertainty_metrics['coverage_percent']:.2f}%"
        )

    pd.DataFrame(reconstruction_rows).to_csv(
        RESULTS_DIR / "reconstruction_test.csv",
        index=False
    )

    pd.DataFrame(uncertainty_rows).to_csv(
        RESULTS_DIR / "uncertainty_test.csv",
        index=False
    )

    pd.DataFrame(channel_rows).to_csv(
        RESULTS_DIR / "uncertainty_channels_test.csv",
        index=False
    )

    return (
        pd.DataFrame(reconstruction_rows),
        pd.DataFrame(uncertainty_rows)
    )


# --------------------------------------------------
# 3. Construct reconstruction error scales
# --------------------------------------------------

def get_error_scales(artifacts):

    scales = np.ones(
        len(SENSOR_COLUMNS)
    )

    for device in DEVICES:

        indices = GROUP_INDICES[device]

        scales[indices] = artifacts[
            device
        ]["target_scale"]

    return scales


# --------------------------------------------------
# 4. Evaluate the integrated AI pipeline
# --------------------------------------------------

def evaluate_pipeline(
    test_df,
    artifacts,
    calibrations,
    thresholds,
    classifier
):

    detection_rows = []
    activity_rows = []
    reconstruction_rows = []
    safety_rows = []

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    scales = get_error_scales(
        artifacts
    )

    processing_seconds = 0.0
    recording_seconds = 0.0

    for subject_id, subject in test_df.groupby(
        "subject_id"
    ):

        print(f"\nTEST SUBJECT {subject_id}")
        print("-" * 60)

        segments = find_activity_segments(
            subject
        )

        for label, original in segments:

            duration = (
                len(original) // WINDOW_SIZE
            )

            # Require sufficient time for
            # two outages and sensor recovery
            if duration < 16:
                continue

            print(
                "Evaluating:",
                ACTIVITY_NAMES[label]
            )

            # Two separate failure periods
            events = [
                (2, 5),
                (10, 14)
            ]

            for scenario, faults in (
                SCENARIOS.items()
            ):

                corrupted = original.copy()

                # Ground truth failure labels
                # Used only for evaluation
                actual_faults = np.zeros(
                    original.shape,
                    dtype=bool
                )

                for begin, finish in events:

                    for device, fault in faults:

                        inject_failure(
                            corrupted,
                            device,
                            fault,
                            begin,
                            finish,
                            thresholds,
                            rng
                        )

                        indices = GROUP_INDICES[
                            device
                        ]

                        start = begin * WINDOW_SIZE
                        end = finish * WINDOW_SIZE

                        actual_faults[
                            start:end, indices
                        ] = True

                # Run SenseFusion without supplying
                # the ground truth failure schedule
                start_time = perf_counter()

                result = run_pipeline(
                    corrupted,
                    artifacts,
                    calibrations,
                    thresholds
                )

                processing_seconds += (
                    perf_counter() - start_time
                )

                recording_seconds += duration

                output = result["output"]
                source = result["source"]

                # ----------------------------------
                # A. Failure detection evaluation
                # ----------------------------------

                for row in result[
                    "records"
                ].itertuples(index=False):

                    expected = "healthy"

                    for begin, finish in events:

                        if begin <= row.second < finish:

                            for device, fault in faults:

                                if device == row.device:
                                    expected = fault

                    detection_rows.append({
                        "subject_id": subject_id,
                        "activity": label,
                        "scenario": scenario,
                        "second": row.second,
                        "device": row.device,
                        "actual": expected,
                        "predicted": row.detected_health
                    })

                # ----------------------------------
                # B. Create simple baseline methods
                # ----------------------------------

                channel_mean = classifier[
                    "channel_mean"
                ]

                mean_filled = np.where(
                    source == "observed",
                    corrupted,
                    channel_mean
                )

                last_known = channel_mean.copy()

                locf = np.empty_like(
                    corrupted
                )

                for i in range(len(corrupted)):

                    observed_mask = (
                        source[i] == "observed"
                    )

                    last_known[observed_mask] = (
                        corrupted[i, observed_mask]
                    )

                    locf[i] = last_known

                # ----------------------------------
                # C. Evaluate the two outage events
                # ----------------------------------

                for event_id, (begin, finish) in (
                    enumerate(events, start=1)
                ):

                    start = begin * WINDOW_SIZE
                    end = finish * WINDOW_SIZE

                    target = original[start:end]

                    fused = output[start:end]

                    base = result[
                        "base_predictions"
                    ][start:end]

                    expected_missing = actual_faults[
                        start:end
                    ]

                    inferred = (
                        expected_missing
                        & (source[start:end] == "inferred")
                        & np.isfinite(fused)
                        & np.isfinite(base)
                    )

                    # Complete sensor failure:
                    # verify abstention separately
                    if scenario == "total_dropout":

                        safe = np.isnan(fused).all()

                        safety_rows.append({
                            "subject_id": subject_id,
                            "activity": label,
                            "event": event_id,
                            "safe_abstention": safe,
                            "measurements": fused.size,
                            "unavailable_measurements":
                                np.isnan(fused).sum()
                        })

                        continue

                    # Compare all reconstruction
                    # methods on identical cells
                    count = int(inferred.sum())

                    record = {
                        "subject_id": subject_id,
                        "activity": label,
                        "scenario": scenario,
                        "event": event_id,
                        "expected_measurements":
                            int(expected_missing.sum()),
                        "inferred_measurements": count
                    }

                    methods = {
                        "mean": mean_filled[start:end],
                        "locf": locf[start:end],
                        "original_ai": base,
                        "sensefusion": fused
                    }

                    for name, prediction in (
                        methods.items()
                    ):

                        error = (
                            np.abs(
                                target - prediction
                            ) / scales
                        )

                        record[f"{name}_error_sum"] = (
                            float(error[inferred].sum())
                        )

                    # Evaluate uncertainty coverage
                    lo = result["lower"][start:end]
                    hi = result["upper"][start:end]

                    covered = (
                        (target >= lo)
                        & (target <= hi)
                    )

                    record["covered_measurements"] = (
                        int((covered & inferred).sum())
                    )

                    reconstruction_rows.append(
                        record
                    )

                    # ------------------------------
                    # D. Downstream activity accuracy
                    # ------------------------------

                    for second in range(begin, finish):

                        a = second * WINDOW_SIZE
                        b = a + WINDOW_SIZE

                        clean_pred, _ = classify_window(
                            classifier,
                            original[a:b]
                        )

                        fusion_pred, score = (
                            classify_window(
                                classifier,
                                output[a:b]
                            )
                        )

                        # Baselines also abstain
                        # if no observed sensor exists
                        if np.any(
                            source[a:b] == "observed"
                        ):

                            mean_pred, _ = (
                                classify_window(
                                    classifier,
                                    mean_filled[a:b]
                                )
                            )

                            locf_pred, _ = (
                                classify_window(
                                    classifier,
                                    locf[a:b]
                                )
                            )

                        else:

                            mean_pred = -1
                            locf_pred = -1

                        activity_rows.append({
                            "subject_id": subject_id,
                            "activity": label,
                            "scenario": scenario,
                            "event": event_id,
                            "second": second,
                            "healthy": clean_pred,
                            "mean_replacement": mean_pred,
                            "last_observation": locf_pred,
                            "sensefusion": fusion_pred,
                            "model_score": score
                        })

    print("\nPERFORMANCE TIMING")
    print("-" * 60)

    print(
        f"Recording duration evaluated: "
        f"{recording_seconds:.2f} seconds"
    )

    print(
        f"Pipeline processing time: "
        f"{processing_seconds:.2f} seconds"
    )

    timing = {
        "recording_seconds": recording_seconds,
        "processing_seconds": processing_seconds,
        "processing_seconds_per_recorded_second":
            processing_seconds
            / max(recording_seconds, 1e-8)
    }

    pd.DataFrame([timing]).to_csv(
        RESULTS_DIR / "runtime_test.csv",
        index=False
    )

    return (
        pd.DataFrame(detection_rows),
        pd.DataFrame(activity_rows),
        pd.DataFrame(reconstruction_rows),
        pd.DataFrame(safety_rows)
    )


# --------------------------------------------------
# 5. Summarize failure detection
# --------------------------------------------------

def summarize_detection(df):

    y_true = (
        df["actual"] != "healthy"
    ).astype(int)

    y_pred = (
        df["predicted"] != "healthy"
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "device_windows": len(df),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


# --------------------------------------------------
# 6. Summarize activity recognition
# --------------------------------------------------

def summarize_activity(df):

    rows = []

    y_true = df["activity"]

    labels = sorted(y_true.unique())

    for column in [
        "healthy",
        "mean_replacement",
        "last_observation",
        "sensefusion"
    ]:

        prediction = df[column]

        rows.append({
            "condition": column,
            "windows": len(df),

            "accuracy_percent":
                accuracy_score(
                    y_true, prediction
                ) * 100,

            "macro_f1":
                f1_score(
                    y_true,
                    prediction,
                    labels=labels,
                    average="macro",
                    zero_division=0
                ),

            "abstention_percent":
                (prediction == -1).mean() * 100
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 7. Summarize integrated reconstruction
# --------------------------------------------------

def summarize_reconstruction(df):

    rows = []

    for scenario, group in df.groupby(
        "scenario"
    ):

        count = group[
            "inferred_measurements"
        ].sum()

        expected = group[
            "expected_measurements"
        ].sum()

        row = {
            "scenario": scenario,

            "reconstruction_rate_percent":
                100 * count / max(expected, 1)
        }

        for method in [
            "mean",
            "locf",
            "original_ai",
            "sensefusion"
        ]:

            row[f"{method}_mae"] = (
                group[f"{method}_error_sum"].sum()
                / count
                if count > 0 else np.nan
            )

        row["interval_coverage_percent"] = (
            group["covered_measurements"].sum()
            * 100 / count
            if count > 0 else np.nan
        )

        rows.append(row)

    return pd.DataFrame(rows)


# --------------------------------------------------
# 8. Main experimental evaluation
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("SENSEFUSION - FINAL TEST EVALUATION")
    print("=" * 65)

    test_df = pd.read_parquet(
        DATA_DIR / "test.parquet"
    )

    subjects = sorted(
        test_df["subject_id"].unique()
    )

    print("Final test subjects:", subjects)
    print("Total test samples:", len(test_df))

    assert set(subjects) == {9, 10}

    artifacts = joblib.load(
        MODEL_DIR / "reconstruction.joblib"
    )

    calibrations = joblib.load(
        MODEL_DIR / "uncertainty.joblib"
    )

    classifier = joblib.load(
        MODEL_DIR / "activity.joblib"
    )

    thresholds = np.load(
        MODEL_DIR / "sensor_thresholds.npy"
    )

    print("\nOFFLINE MODEL EVALUATION")
    print("=" * 65)

    reconstruction_test, uncertainty_test = (
        evaluate_offline(
            test_df,
            artifacts,
            calibrations
        )
    )

    print("\nINTEGRATED PIPELINE EVALUATION")
    print("=" * 65)

    detection, activity, reconstruction, safety = (
        evaluate_pipeline(
            test_df,
            artifacts,
            calibrations,
            thresholds,
            classifier
        )
    )

    if any(df.empty for df in [
        detection,
        activity,
        reconstruction,
        safety
    ]):

        raise ValueError(
            "Insufficient test experiment records"
        )

    # Save detailed experiment results
    detection.to_csv(
        RESULTS_DIR / "detection_details.csv",
        index=False
    )

    activity.to_csv(
        RESULTS_DIR / "activity_details.csv",
        index=False
    )

    reconstruction.to_csv(
        RESULTS_DIR / "reconstruction_details.csv",
        index=False
    )

    safety.to_csv(
        RESULTS_DIR / "safety_test.csv",
        index=False
    )

    # Generate summaries
    detection_summary = pd.DataFrame([
        summarize_detection(detection)
    ])

    activity_summary = summarize_activity(
        activity
    )

    reconstruction_summary = (
        summarize_reconstruction(
            reconstruction
        )
    )

    detection_summary.to_csv(
        RESULTS_DIR / "detection_test.csv",
        index=False
    )

    activity_summary.to_csv(
        RESULTS_DIR / "activity_test.csv",
        index=False
    )

    reconstruction_summary.to_csv(
        RESULTS_DIR / "pipeline_test.csv",
        index=False
    )

    # Activity performance by scenario
    scenario_rows = []

    for scenario, rows in activity.groupby(
        "scenario"
    ):

        summary = summarize_activity(rows)
        summary["scenario"] = scenario

        scenario_rows.append(summary)

    pd.concat(
        scenario_rows,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "activity_scenarios_test.csv",
        index=False
    )

    # Activity performance by subject
    subject_rows = []

    for subject_id, rows in activity.groupby(
        "subject_id"
    ):

        summary = summarize_activity(rows)
        summary["subject_id"] = subject_id

        subject_rows.append(summary)

    pd.concat(
        subject_rows,
        ignore_index=True
    ).to_csv(
        RESULTS_DIR / "activity_subjects_test.csv",
        index=False
    )

    # Report failure type identification
    print("\nFAILURE TYPE IDENTIFICATION")
    print("=" * 65)

    for fault in ["dropout", "stuck", "noise"]:

        rows = detection[
            detection["actual"] == fault
        ]

        correct = (
            rows["predicted"] == fault
        ).sum()

        print(
            f"{fault}: {correct}/{len(rows)}"
        )

    print("\nFINAL SENSOR DETECTION RESULTS")
    print("=" * 65)

    print(
        detection_summary.round(4).to_string(
            index=False
        )
    )

    print("\nFINAL RECONSTRUCTION RESULTS")
    print("=" * 65)

    print(
        reconstruction_test.round(4).to_string(
            index=False
        )
    )

    print("\nFINAL UNCERTAINTY RESULTS")
    print("=" * 65)

    print(
        uncertainty_test.round(4).to_string(
            index=False
        )
    )

    print("\nINTEGRATED RECONSTRUCTION RESULTS")
    print("=" * 65)

    print(
        reconstruction_summary.round(4).to_string(
            index=False
        )
    )

    print("\nFINAL ACTIVITY RECOGNITION RESULTS")
    print("=" * 65)

    print(
        activity_summary.round(4).to_string(
            index=False
        )
    )

    # Evaluate adaptive recalibration during
    # the second single-device failure event
    repeated = reconstruction[
        (reconstruction["event"] == 2)
        & reconstruction["scenario"].isin([
            "chest_noise",
            "ankle_stuck",
            "wrist_dropout"
        ])
    ]

    count = repeated[
        "inferred_measurements"
    ].sum()

    print("\nRECALIBRATION TEST")
    print("=" * 65)

    if count > 0:

        original_mae = repeated[
            "original_ai_error_sum"
        ].sum() / count

        adapted_mae = repeated[
            "sensefusion_error_sum"
        ].sum() / count

        improvement = (
            1 - adapted_mae
            / max(original_mae, 1e-8)
        ) * 100

        print(
            f"Original AI MAE: "
            f"{original_mae:.4f}"
        )

        print(
            f"Recalibrated AI MAE: "
            f"{adapted_mae:.4f}"
        )

        print(
            f"Error reduction: "
            f"{improvement:+.2f}%"
        )

        pd.DataFrame([{
            "original_mae": original_mae,
            "recalibrated_mae": adapted_mae,
            "improvement_percent": improvement,
            "inferred_measurements": count
        }]).to_csv(
            RESULTS_DIR / "recalibration_test.csv",
            index=False
        )

    else:

        print("No valid recalibration measurements")

    print("\nTOTAL SENSOR FAILURE SAFETY TEST")
    print("=" * 65)

    print("Total events:", len(safety))

    print(
        "Successful safe abstentions:",
        safety["safe_abstention"].sum()
    )

    print(
        "All safety tests passed:",
        safety["safe_abstention"].all()
    )

    print(
        "Evaluated activity classes:",
        activity["activity"].nunique()
    )

    print("\n" + "=" * 65)
    print("All test results saved to results/")
    print("Final evaluation completed!")


if __name__ == "__main__":
    main()
