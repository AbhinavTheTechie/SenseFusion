# Dataset Attribution

## MHEALTH Dataset

Banos, O., Garcia, R., & Saez, A. (2014). MHEALTH [Dataset]. UCI Machine Learning Repository.

- Source: https://archive.ics.uci.edu/dataset/319/mhealth+dataset
- DOI: https://doi.org/10.24432/C5TW22
- License: Creative Commons Attribution 4.0 International
- License URL: https://creativecommons.org/licenses/by/4.0/

## Usage in SenseFusion

The MHEALTH dataset is used to train, calibrate and evaluate multimodal sensor reconstruction and human activity recognition models.

## Modifications

The original recordings were processed by assigning sensor channel names, converting numerical data types, adding relative timestamps and separating subjects into independent training, validation and testing datasets.

The `models/demo_recordings.npz` file contains selected continuous activity recordings from Subject 8, converted to compressed NumPy arrays for demonstration purposes.

Sensor failures are simulated programmatically during application execution.

The original dataset is not owned by SenseFusion. All appropriate credit belongs to its original creators.

## Responsible Use

SenseFusion is a research and educational prototype. It is not intended for clinical diagnosis or safety-critical applications.