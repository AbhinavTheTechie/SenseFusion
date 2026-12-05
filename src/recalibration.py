
import numpy as np
import pandas as pd
import joblib

from preprocessing import (
    SENSOR_COLUMNS,
    SAMPLING_RATE
)

from sensor_health import (
    GROUP_INDICES,
    WINDOW_SIZE,
    learn_noise_thresholds,
    inject_failure,
    detect_failure
)

from reconstruction import (
    DATA_DIR,
    MODEL_DIR,
    DEVICES,
    LAGS,
    make_features
)

from uncertainty import (
    predict_with_uncertainty
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ADAPTATION_RATE = 0.30

# Recalibrate during the first five healthy windows
# after a detected sensor failure
RECOVERY_WINDOWS = 5


# --------------------------------------------------
# 2. Integrated SenseFusion processing engine
# --------------------------------------------------

def run_pipeline(
    data, artifacts, calibrations, thresholds
):

    # Process complete one-second windows
    usable = (
        len(data) // WINDOW_SIZE
    ) * WINDOW_SIZE

    observed = np.asarray(
        data[:usable], dtype=np.float32
    ).copy()

    # Final processed sensor measurements
    output = np.full_like(
        observed, np.nan
    )

    # Predictions before online bias correction
    base_predictions = np.full_like(
        observed, np.nan
    )

    lower = np.full_like(
        observed, np.nan
    )

    upper = np.full_like(
        observed, np.nan
    )

    # Track the origin of each measurement
    source = np.full(
        observed.shape,
        "unavailable",
        dtype="<U12"
    )

    # Track trustworthy observed measurements
    trusted = np.zeros(
        observed.shape, dtype=bool
    )

    # Store separate corrections for each device
    biases = {
        device: np.zeros(
            len(GROUP_INDICES[device])
        )
        for device in DEVICES
    }

    previous_health = {
        device: "healthy"
        for device in DEVICES
    }

    recovery_left = {
        device: 0
        for device in DEVICES
    }

    records = []

    # Process the stream in chronological order
    for start in range(0, usable, WINDOW_SIZE):

        end = start + WINDOW_SIZE

        rows = np.arange(start, end)

        window = observed[start:end]

        second = start // SAMPLING_RATE

        health = {}

        # ------------------------------------------
        # A. Detect failures independently
        # ------------------------------------------

        for device in DEVICES:

            health[device] = detect_failure(
                window,
                device,
                thresholds
            )

            indices = GROUP_INDICES[device]

            if health[device] == "healthy":

                trusted[start:end, indices] = True

                output[start:end, indices] = (
                    window[:, indices]
                )

                source[start:end, indices] = (
                    "observed"
                )

                # Detect transition from failed
                # to healthy
                if previous_health[device] != "healthy":

                    recovery_left[device] = (
                        RECOVERY_WINDOWS
                    )

            else:

                recovery_left[device] = 0

        # ------------------------------------------
        # B. Identify trustworthy input histories
        # ------------------------------------------

        available = []

        if start >= max(LAGS):

            history_start = start - max(LAGS)

            for device in DEVICES:

                indices = GROUP_INDICES[device]

                history = trusted[
                    history_start:end
                ][:, indices]

                if np.all(history):
                    available.append(device)

        failed = [
            device
            for device in DEVICES
            if health[device] != "healthy"
        ]

        # ------------------------------------------
        # C. Reconstruct failed devices
        # ------------------------------------------

        if failed and available:

            # Exclude devices with unreliable
            # current or historical measurements
            missing = [
                device
                for device in DEVICES
                if device not in available
            ]

            key = "+".join(missing)

            if key in artifacts:

                artifact = artifacts[key]

                calibration = calibrations[key]

                X = make_features(
                    observed,
                    rows,
                    artifact["available_indices"]
                )

                prediction, lo, hi = (
                    predict_with_uncertainty(
                        artifact,
                        calibration,
                        X
                    )
                )

                target_indices = artifact[
                    "target_indices"
                ]

                # Only correct actual failed devices.
                # Healthy observations are preserved.
                for device in failed:

                    indices = GROUP_INDICES[device]

                    positions = [
                        target_indices.index(i)
                        for i in indices
                    ]

                    raw = prediction[:, positions]

                    device_lo = lo[:, positions]

                    device_hi = hi[:, positions]

                    correction = np.zeros(
                        len(indices)
                    )

                    # Bias correction is specific
                    # to the single-device model
                    if key == device:
                        correction = biases[device]

                    corrected = raw + correction

                    base_predictions[
                        start:end, indices
                    ] = raw

                    output[
                        start:end, indices
                    ] = corrected

                    # Preserve the original interval
                    # and include the shifted interval
                    lower[start:end, indices] = (
                        device_lo
                        + np.minimum(correction, 0)
                    )

                    upper[start:end, indices] = (
                        device_hi
                        + np.maximum(correction, 0)
                    )

                    source[
                        start:end, indices
                    ] = "inferred"

        # ------------------------------------------
        # D. Recover and recalibrate
        # ------------------------------------------

        for device in DEVICES:

            indices = GROUP_INDICES[device]

            state = health[device]

            updated = False

            shadow_mae = np.nan

            if (
                health[device] == "healthy"
                and recovery_left[device] > 0
            ):

                state = "recovering"

                other_devices = [
                    d for d in DEVICES
                    if d != device
                ]

                # Use the recovered sensor only
                # as feedback, never as a predictor
                if all(
                    d in available
                    for d in other_devices
                ):

                    artifact = artifacts[device]

                    X = make_features(
                        observed,
                        rows,
                        artifact["available_indices"]
                    )

                    shadow_prediction, _, _ = (
                        predict_with_uncertainty(
                            artifact,
                            calibrations[device],
                            X
                        )
                    )

                    # Actual recovered measurements
                    actual = window[:, indices]

                    residual = (
                        actual - shadow_prediction
                    )

                    mean_residual = residual.mean(
                        axis=0
                    )

                    # Online exponential moving
                    # average correction
                    biases[device] = (
                        (1 - ADAPTATION_RATE)
                        * biases[device]
                        + ADAPTATION_RATE
                        * mean_residual
                    )

                    # Limit extreme corrections
                    scale = artifact["target_scale"]

                    biases[device] = np.clip(
                        biases[device],
                        -2 * scale,
                        2 * scale
                    )

                    shadow_mae = np.mean(
                        np.abs(residual) / scale
                    )

                    updated = True

                recovery_left[device] -= 1

            records.append({
                "second": second,
                "device": device,
                "detected_health": health[device],
                "state": state,
                "source": source[start, indices[0]],
                "calibration_updated": updated,
                "shadow_normalized_mae": shadow_mae
            })

        previous_health = health.copy()

    return {
        "output": output,
        "base_predictions": base_predictions,
        "lower": lower,
        "upper": upper,
        "source": source,
        "records": pd.DataFrame(records),
        "biases": biases
    }


# --------------------------------------------------
# 3. Evaluate individual failure events
# --------------------------------------------------

def evaluate_event(
    original, result, artifacts,
    device, start_sec, end_sec
):

    indices = GROUP_INDICES[device]

    start = start_sec * SAMPLING_RATE
    end = end_sec * SAMPLING_RATE

    actual = original[start:end, indices]

    base = result[
        "base_predictions"
    ][start:end, indices]

    corrected = result[
        "output"
    ][start:end, indices]

    sources = result[
        "source"
    ][start:end, indices]

    valid = (
        (sources == "inferred")
        & np.isfinite(base)
        & np.isfinite(corrected)
    )

    print(f"\n{device.upper()}: "
          f"{start_sec}-{end_sec} seconds")

    print(
        f"Inferred measurements: "
        f"{valid.sum()}/{valid.size}"
    )

    if not valid.any():

        print("No valid reconstruction available")
        return

    scale = artifacts[device]["target_scale"]

    base_error = (
        np.abs(actual - base) / scale
    )

    corrected_error = (
        np.abs(actual - corrected) / scale
    )

    base_mae = base_error[valid].mean()

    corrected_mae = corrected_error[valid].mean()

    lo = result["lower"][start:end, indices]
    hi = result["upper"][start:end, indices]

    covered = (
        (actual >= lo) & (actual <= hi)
    )

    print(f"Original AI MAE: {base_mae:.4f}")

    print(
        f"Recalibrated AI MAE: "
        f"{corrected_mae:.4f}"
    )

    print(
        f"Empirical interval coverage: "
        f"{covered[valid].mean() * 100:.2f}%"
    )

    improvement = (
        1 - corrected_mae
        / max(base_mae, 1e-8)
    ) * 100

    print(
        f"Effect of recalibration: "
        f"{improvement:+.2f}%"
    )


# --------------------------------------------------
# 4. Run a controlled recovery experiment
# --------------------------------------------------

def main():

    print("SENSEFUSION - RECOVERY AND RECALIBRATION")
    print("=" * 60)

    train_df = pd.read_parquet(
        DATA_DIR / "train.parquet"
    )

    validation_df = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    artifacts = joblib.load(
        MODEL_DIR / "reconstruction.joblib"
    )

    calibrations = joblib.load(
        MODEL_DIR / "uncertainty.joblib"
    )

    thresholds = learn_noise_thresholds(
        train_df
    )

    # Save thresholds for our future dashboard
    np.save(
        MODEL_DIR / "sensor_thresholds.npy",
        thresholds
    )

    # Use 120 seconds of Subject 8
    subject = validation_df[
        validation_df["subject_id"] == 8
    ].sort_values("sample_index")

    original = subject[
        SENSOR_COLUMNS
    ].to_numpy(dtype=np.float32)[
        :120 * SAMPLING_RATE
    ]

    corrupted = original.copy()

    rng = np.random.default_rng(42)

    scenarios = [
        ("wrist", "dropout", 20, 30),
        ("wrist", "dropout", 45, 55),
        ("ankle", "stuck", 70, 80),
        ("chest", "dropout", 95, 100),
        ("ankle", "dropout", 95, 100),
        ("wrist", "dropout", 95, 100),
        ("chest", "noise", 105, 110)
    ]

    print("\nSIMULATED FAILURE EVENTS")
    print("-" * 60)

    for device, fault, start, end in scenarios:

        inject_failure(
            corrupted,
            device,
            fault,
            start,
            end,
            thresholds,
            rng
        )

        print(
            f"{device:6} | {fault:8} | "
            f"{start}-{end} seconds"
        )

    # Run the complete integrated pipeline
    result = run_pipeline(
        corrupted,
        artifacts,
        calibrations,
        thresholds
    )

    records = result["records"]

    # ----------------------------------------------
    # Evaluate recovery and adaptation
    # ----------------------------------------------

    print("\nRECOVERY EVENTS")
    print("-" * 60)

    recovering = records[
        records["state"] == "recovering"
    ]

    print(
        "Recovery windows:",
        len(recovering)
    )

    print(
        "Successful calibration updates:",
        records["calibration_updated"].sum()
    )

    print(
        recovering[
            [
                "second",
                "device",
                "source",
                "calibration_updated"
            ]
        ].to_string(index=False)
    )

    print("\nRECONSTRUCTION COMPARISON")
    print("-" * 60)

    # Compare first and subsequent wrist outages
    for device, start, end in [
        ("wrist", 20, 30),
        ("wrist", 45, 55),
        ("ankle", 70, 80),
        ("chest", 105, 110)
    ]:

        evaluate_event(
            original,
            result,
            artifacts,
            device,
            start,
            end
        )

    # ----------------------------------------------
    # Check safe handling of total sensor failure
    # ----------------------------------------------

    start = 95 * SAMPLING_RATE
    end = 100 * SAMPLING_RATE

    all_failed_output = result[
        "output"
    ][start:end]

    safe_abstention = np.isnan(
        all_failed_output
    ).all()

    print("\nTOTAL SENSOR FAILURE TEST")
    print("-" * 60)

    print(
        "All devices unavailable:",
        safe_abstention
    )

    print(
        "Unavailable measurements:",
        np.isnan(all_failed_output).sum()
    )

    # ----------------------------------------------
    # Save genuine experiment records
    # ----------------------------------------------

    records.to_csv(
        MODEL_DIR / "recovery_validation.csv",
        index=False
    )

    print("\nFINAL MEASUREMENT SUMMARY")
    print("-" * 60)

    for state in [
        "observed", "inferred", "unavailable"
    ]:

        count = np.sum(
            result["source"] == state
        )

        print(f"{state.capitalize()}: {count:,}")

    print("\n" + "=" * 60)
    print("Recovery experiment saved!")
    print("Sensor recovery and recalibration completed!")


if __name__ == "__main__":
    main()
