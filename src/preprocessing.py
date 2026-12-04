
from pathlib import Path
import pandas as pd
import numpy as np

# Project directories
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SAMPLING_RATE = 50

# Define the 23 sensor signal columns
SENSOR_COLUMNS = [
    # Chest accelerometer
    "chest_acc_x",
    "chest_acc_y",
    "chest_acc_z",

    # Chest ECG
    "ecg_1",
    "ecg_2",

    # Left ankle accelerometer
    "ankle_acc_x",
    "ankle_acc_y",
    "ankle_acc_z",

    # Left ankle gyroscope
    "ankle_gyro_x",
    "ankle_gyro_y",
    "ankle_gyro_z",

    # Left ankle magnetometer
    "ankle_mag_x",
    "ankle_mag_y",
    "ankle_mag_z",

    # Right wrist accelerometer
    "wrist_acc_x",
    "wrist_acc_y",
    "wrist_acc_z",

    # Right wrist gyroscope
    "wrist_gyro_x",
    "wrist_gyro_y",
    "wrist_gyro_z",

    # Right wrist magnetometer
    "wrist_mag_x",
    "wrist_mag_y",
    "wrist_mag_z"
]

COLUMNS = SENSOR_COLUMNS + ["activity"]

# Group sensor channels by physical device
SENSOR_GROUPS = {
    "chest": SENSOR_COLUMNS[0:5],
    "ankle": SENSOR_COLUMNS[5:14],
    "wrist": SENSOR_COLUMNS[14:23]
}

# Define independent subject splits
SPLITS = {
    "train": [1, 2, 3, 4, 5, 6],
    "validation": [7, 8],
    "test": [9, 10]
}


def load_subject(subject_id):

    # Locate the subject recording
    filename = f"mHealth_subject{subject_id}.log"
    matches = list(RAW_DIR.rglob(filename))

    if len(matches) != 1:
        raise ValueError(
            f"Expected one file for Subject {subject_id}, "
            f"found {len(matches)}"
        )

    # Read the raw sensor file
    df = pd.read_csv(
        matches[0],
        sep=r"\s+",
        header=None
    )

    # Validate the number of columns
    if df.shape[1] != 24:
        raise ValueError(
            f"Invalid column count for Subject {subject_id}"
        )

    # Assign meaningful column names
    df.columns = COLUMNS

    # Check invalid sensor measurements
    if not np.isfinite(
        df[SENSOR_COLUMNS].to_numpy()
    ).all():
        raise ValueError(
            f"Invalid sensor values in Subject {subject_id}"
        )

    # Check activity labels
    if not df["activity"].isin(range(13)).all():
        raise ValueError("Invalid activity labels detected")

    # Reduce memory usage
    df[SENSOR_COLUMNS] = df[SENSOR_COLUMNS].astype(
        np.float32
    )
    df["activity"] = df["activity"].astype(np.int8)

    # Preserve subject identity and sample order
    df["subject_id"] = subject_id
    df["sample_index"] = np.arange(
        len(df), dtype=np.int32
    )

    # Reconstruct relative recording time
    df["time_seconds"] = (
        df["sample_index"] / SAMPLING_RATE
    )

    print(
        f"Subject {subject_id:02d}: "
        f"{len(df):,} samples loaded"
    )

    return df


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("SENSEFUSION - DATA PREPROCESSING")
    print("=" * 55)

    total_samples = 0

    for split_name, subject_ids in SPLITS.items():

        print(f"\nProcessing {split_name.upper()} dataset")
        print("-" * 55)

        frames = [
            load_subject(subject_id)
            for subject_id in subject_ids
        ]

        # Combine subjects belonging to this split
        combined = pd.concat(
            frames, ignore_index=True
        )

        # Save as a Parquet file
        output_path = (
            PROCESSED_DIR / f"{split_name}.parquet"
        )

        combined.to_parquet(
            output_path,
            index=False
        )

        total_samples += len(combined)

        print(f"Subjects: {subject_ids}")
        print(f"Total samples: {len(combined):,}")
        print(f"Columns: {combined.shape[1]}")

        print(
            "Labeled activity samples:",
            f"{(combined['activity'] != 0).sum():,}"
        )

        print(
            "Missing values:",
            combined.isna().sum().sum()
        )

        print(
            f"File size: "
            f"{output_path.stat().st_size / (1024 ** 2):.2f} MB"
        )

        print(f"Saved: {output_path.name}")

    print("\n" + "=" * 55)
    print(f"Total processed samples: {total_samples:,}")
    print("All 10 subjects processed successfully!")


if __name__ == "__main__":
    main()
