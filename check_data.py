
from pathlib import Path
import pandas as pd

# Locate the dataset folder
data_folder = Path("data/raw")

# Find all subject files
files = sorted(data_folder.rglob("mHealth_subject*.log"))

print("SENSEFUSION - DATASET EXPLORATION")
print("=" * 50)

print("Total subject files:", len(files))

# Find Subject 1
subject_file = next(data_folder.rglob("mHealth_subject1.log"))

# Load Subject 1 data
df = pd.read_csv(subject_file, sep=r"\s+", header=None)

# Display basic information
print("\nDataset:", subject_file.name)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print("Sensor channels:", df.shape[1] - 1)

# Check missing and duplicate values
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# Display activity labels
print("\nActivity labels:")
print(sorted(df.iloc[:, -1].unique()))

# Count samples for each activity
print("\nSamples per activity:")
print(df.iloc[:, -1].value_counts().sort_index())

# Display the first five rows
print("\nFirst five rows:")
print(df.head())

# Calculate recording duration
print("\nRecording duration (seconds):", len(df) / 50)

print("=" * 50)
print("Dataset loaded successfully!")
