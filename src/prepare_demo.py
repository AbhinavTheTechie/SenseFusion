
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import SENSOR_COLUMNS

from sensor_health import WINDOW_SIZE

from activity_recognition import (
    ACTIVITY_NAMES,
    find_activity_segments
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


def main():

    print("SENSEFUSION - DEPLOYMENT DATA")
    print("=" * 55)

    validation = pd.read_parquet(
        DATA_DIR / "validation.parquet"
    )

    # Use development data for the public demo
    subject = validation[
        validation["subject_id"] == 8
    ]

    segments = find_activity_segments(subject)

    recordings = {}

    for label, values in segments:

        if len(values) < 16 * WINDOW_SIZE:
            continue

        recordings[str(label)] = values.astype(
            np.float32
        )

        print(
            f"{ACTIVITY_NAMES[label]:20} | "
            f"{len(values):4} samples | "
            f"{len(values) / WINDOW_SIZE:.0f} seconds"
        )

    expected = {str(i) for i in range(1, 13)}

    if set(recordings) != expected:

        raise ValueError(
            "Some activity recordings are missing"
        )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        MODEL_DIR / "demo_recordings.npz"
    )

    # Save compressed demonstration recordings
    np.savez_compressed(
        output_path,
        **recordings
    )

    # Verify that the archive can be loaded
    with np.load(
        output_path,
        allow_pickle=False
    ) as archive:

        for key in archive.files:

            values = archive[key]

            assert values.shape[1] == len(
                SENSOR_COLUMNS
            )

            assert np.isfinite(values).all()

    print("\n" + "=" * 55)

    print("Activities exported:", len(recordings))

    print(
        "Total samples:",
        sum(len(v) for v in recordings.values())
    )

    print(
        f"File size: "
        f"{output_path.stat().st_size / 1024**2:.2f} MB"
    )

    print("Saved:", output_path.name)

    print("Demo recordings verified successfully!")


if __name__ == "__main__":
    main()
