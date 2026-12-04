
from pathlib import Path
import numpy as np
import pandas as pd

from preprocessing import (
    SENSOR_COLUMNS,
    SENSOR_GROUPS,
    SAMPLING_RATE
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

WINDOW_SIZE = SAMPLING_RATE

# Convert sensor names into column indices
GROUP_INDICES = {
    group: [
        SENSOR_COLUMNS.index(column)
        for column in columns
    ]
    for group, columns in SENSOR_GROUPS.items()
}


# 1. Learn normal signal fluctuation thresholds
def learn_noise_thresholds(train_df):

    fluctuation_scores = []

    for _, subject in train_df.groupby("subject_id"):

        values = subject[SENSOR_COLUMNS].to_numpy()

        usable = (
            len(values) // WINDOW_SIZE
        ) * WINDOW_SIZE

        windows = values[:usable].reshape(
            -1, WINDOW_SIZE, len(SENSOR_COLUMNS)
        )

        # Calculate changes between consecutive samples
        differences = np.diff(windows, axis=1)

        scores = np.mean(
            np.abs(differences), axis=1
        )

        fluctuation_scores.append(scores)

    all_scores = np.concatenate(
        fluctuation_scores, axis=0
    )

    # Learn the upper range of normal fluctuations
    thresholds = np.quantile(
        all_scores, 0.995, axis=0
    )

    return np.maximum(thresholds, 1e-6)


# 2. Simulate sensor failures
def inject_failure(
    data, device, failure_type,
    start_sec, end_sec, thresholds, rng
):

    indices = GROUP_INDICES[device]

    start = int(start_sec * SAMPLING_RATE)
    end = int(end_sec * SAMPLING_RATE)

    if not 0 <= start < end <= len(data):
        raise ValueError("Invalid failure interval")

    if failure_type == "dropout":

        data[start:end, indices] = np.nan

    elif failure_type == "stuck":

        previous_index = max(0, start - 1)

        data[start:end, indices] = (
            data[previous_index, indices]
        )

    elif failure_type == "noise":

        noise = rng.normal(
            loc=0,
            scale=4 * thresholds[indices],
            size=(end - start, len(indices))
        )

        data[start:end, indices] += noise

    else:
        raise ValueError("Unknown failure type")


# 3. Automatically assess sensor health
def detect_failure(window, device, thresholds):

    indices = GROUP_INDICES[device]
    values = window[:, indices]

    # Detect missing or invalid measurements
    if not np.isfinite(values).all():
        return "dropout"

    # Detect completely frozen sensor signals
    signal_range = np.ptp(values, axis=0)

    if np.all(signal_range <= 1e-8):
        return "stuck"

    # Detect excessive signal fluctuations
    differences = np.diff(values, axis=0)

    noise_score = np.mean(
        np.abs(differences), axis=0
    )

    noisy_channels = (
        noise_score > thresholds[indices]
    )

    if np.mean(noisy_channels) >= 0.5:
        return "noise"

    return "healthy"


# 4. Run a controlled validation experiment
def main():

    print("SENSEFUSION - SENSOR HEALTH MONITOR")
    print("=" * 55)

    train_df = pd.read_parquet(
        DATA_DIR / "train.parquet"
    )

    validation_df = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    print("Learning normal sensor thresholds...")

    thresholds = learn_noise_thresholds(train_df)

    print("Thresholds learned successfully!")

    # Use the first 120 seconds of Subject 7
    subject = validation_df[
        validation_df["subject_id"] == 7
    ]

    original = subject[SENSOR_COLUMNS].to_numpy()[
        :120 * SAMPLING_RATE
    ]

    # Preserve the original real measurements
    corrupted = original.copy()

    rng = np.random.default_rng(42)

    scenarios = [
        ("wrist", "dropout", 20, 30),
        ("ankle", "stuck", 50, 60),
        ("chest", "noise", 80, 90)
    ]

    print("\nSIMULATED FAILURES")
    print("-" * 55)

    for device, failure, start, end in scenarios:

        inject_failure(
            corrupted, device, failure,
            start, end, thresholds, rng
        )

        print(
            f"{device.upper():6} | "
            f"{failure.upper():8} | "
            f"{start}-{end} seconds"
        )

    actual = []
    predicted = []

    # Examine one-second windows
    number_of_windows = len(corrupted) // WINDOW_SIZE

    for second in range(number_of_windows):

        start = second * WINDOW_SIZE
        end = start + WINDOW_SIZE

        window = corrupted[start:end]

        for device in SENSOR_GROUPS:

            # Ground truth is used only for evaluation
            expected = "healthy"

            for dev, fault, begin, finish in scenarios:

                if dev == device and begin <= second < finish:
                    expected = fault

            detected = detect_failure(
                window, device, thresholds
            )

            actual.append(expected)
            predicted.append(detected)

    # Convert failure types to binary health labels
    y_true = [
        int(label != "healthy")
        for label in actual
    ]

    y_pred = [
        int(label != "healthy")
        for label in predicted
    ]

    print("\nFAILURE DETECTION RESULTS")
    print("-" * 55)

    print("Total device windows:", len(actual))
    print("Actual failed windows:", sum(y_true))
    print("Detected failed windows:", sum(y_pred))

    print(
        f"Precision: "
        f"{precision_score(y_true, y_pred, zero_division=0):.4f}"
    )

    print(
        f"Recall: "
        f"{recall_score(y_true, y_pred, zero_division=0):.4f}"
    )

    print(
        f"F1-score: "
        f"{f1_score(y_true, y_pred, zero_division=0):.4f}"
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    print("\nCONFUSION MATRIX")
    print("True negatives:", tn)
    print("False positives:", fp)
    print("False negatives:", fn)
    print("True positives:", tp)

    print("\nFAILURE TYPE IDENTIFICATION")

    for failure in ["dropout", "stuck", "noise"]:

        total = actual.count(failure)

        correct = sum(
            a == failure and p == failure
            for a, p in zip(actual, predicted)
        )

        print(f"{failure}: {correct}/{total}")

    print("=" * 55)
    print("Sensor health experiment completed!")


if __name__ == "__main__":
    main()
