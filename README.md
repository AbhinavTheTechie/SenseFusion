# SenseFusion — Resilient Multimodal Sensor Intelligence

**SpectoV National Hackathon 2026 | AI Track | SNH-AI-04**

[![Live demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B)](https://sensefusion-ai-snh.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![ML](https://img.shields.io/badge/ML-scikit--learn-F7931E)

[**Open the live dashboard**](https://sensefusion-ai-snh.streamlit.app/) · [Experimental results](results/) · [Model repository on Hugging Face](https://huggingface.co/AbhinavTheTechie/SenseFusion) (may require authorized access)

## Overview

SenseFusion is a research prototype for maintaining useful sensor-based intelligence when wearable sensing devices become unreliable. Rather than treating failed readings as trustworthy measurements, it detects faults, reconstructs affected signals from surviving devices, reports uncertainty, adapts after recovery and performs downstream activity recognition. If sufficient reliable information is unavailable, the system abstains.

The implementation uses real MHEALTH recordings and controlled synthetic failures, not a physical live sensor connection. It is designed to demonstrate resilience and honest measurement provenance, not to guarantee exact recovery.

## Highlights

- **99.51%** failure detection F1-score over 10,080 device-window evaluations.
- **9.93–26.79%** reduction in offline normalized reconstruction MAE versus the training-mean baseline across all six models.
- **90.21%** unweighted mean empirical interval coverage across six offline test models (nominal target: 90%).
- **24.50%** error reduction after adaptive recalibration in the repeated single-device failure experiment.
- **53.87%** activity accuracy during partial failures, versus 34.92% for mean replacement and 48.61% for last observation.
- **48/48** complete-loss events correctly handled by withholding unavailable measurements.

All figures are from the saved held-out experiments on Subjects 9 and 10, with the scope and limitations described below.

## 1. System architecture

```mermaid
flowchart TD
    A[Recorded multimodal signals] --> B[Controlled fault injection for replay]
    B --> C[Sensor health monitor: one-second windows]
    C --> D{Reliable measurements available?}
    D -->|Healthy| E[Preserve observed readings]
    D -->|Partial failure and trusted history| F[Select reconstruction model]
    D -->|Insufficient information| G[Mark missing readings unavailable]
    F --> H[Ensemble prediction and calibrated interval]
    H --> I[Apply bounded adaptive correction when available]
    E --> J[Assemble signals and provenance]
    I --> J
    G --> J
    J --> K[Activity classifier or abstention]
    J --> L[Streamlit and Plotly dashboard]
    K --> L
    E --> M[Recovery feedback and shadow prediction]
    M --> I
```

The failure schedule and original target measurements are retained for visualization and evaluation only; they are not supplied to the fault detector or reconstruction pipeline as ground truth during inference.

## 2. Technical methodology

| Module | Implementation |
|---|---|
| Sensor health | Non-finite readings, frozen device signals and excessive fluctuations; thresholds learned from training data |
| Reconstruction | Six multi-output Extra Trees regressors for the three single-device and three dual-device failure combinations |
| Temporal context | Current and lagged trusted readings at offsets of 0, 5, 25 and 50 samples (up to one second) |
| Uncertainty | Tree-ensemble spread and per-channel conformal-style residual calibration |
| Recalibration | Bounded exponential moving average (EMA) of recovery residuals; model weights remain fixed |
| Activity recognition | Random Forest with summary statistics computed over one-second windows, covering 12 activity classes |
| Provenance and safety | Observed, inferred and unavailable readings are distinguished; unavailable readings are not fabricated |
| Interface | Interactive recorded-data replay and experimental results using Streamlit and Plotly |

During recovery, actual recovered readings take precedence over inferred values. Shadow predictions provide feedback for adaptive residual correction in subsequent applicable failures. The classifier abstains if its input window contains unavailable values. Displayed classifier scores are not calibrated probabilities of correctness.

## 3. Dataset and experimental design

[MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset), UCI Machine Learning Repository.

| Property | Value |
|---|---:|
| Participants | 10 |
| Wearable device locations | 3 |
| Signal channels | 23 |
| Sampling frequency | 50 Hz |
| Processed samples | 1,215,745 |
| Activity classes | 12 |

| Device | Signals | Channels |
|---|---|---:|
| Chest | Accelerometer, two-lead ECG | 5 |
| Left ankle | Accelerometer, gyroscope, magnetometer | 9 |
| Right wrist / lower arm | Accelerometer, gyroscope, magnetometer | 9 |

| Split | Subjects | Samples |
|---|---|---:|
| Training | 1–6 | 748,801 |
| Validation / calibration | 7–8 | 233,472 |
| Final held-out test | 9–10 | 233,472 |

Subject 7 is used for interval calibration and Subject 8 for development diagnostics and dashboard demonstration. The final test subjects are not used for model training or interval calibration. The compact dashboard archive contains 11,950 real samples from Subject 8 across all 12 activities.

### Fault scenarios

- Dropout: missing device measurements.
- Stuck sensor: frozen device readings.
- Excessive noise: injected high-amplitude noise.
- Simultaneous dropout of two devices.
- Complete dropout of all three devices.

Final integrated experiments use seven scenarios with two failure periods per selected activity recording. Offline reconstruction evaluation uses sampled rows from the complete held-out recordings, with 23,338 examples per model. Integrated evaluation additionally accounts for detected faults, trusted history, recovery and abstention.

## 4. Held-out experimental results

### 4.1 Sensor failure detection

| Metric | Result |
|---|---:|
| Precision | 99.02% |
| Recall | 100.00% |
| F1-score | 99.51% |
| True positives | 2,016 |
| True negatives | 8,044 |
| False positives | 20 |
| False negatives | 0 |

These measurements concern the controlled injected faults, not every possible hardware failure.

### 4.2 Offline reconstruction and uncertainty

Lower normalized MAE is better. Improvement is measured against training-mean replacement, and coverage is the observed fraction of targets inside the prediction intervals.

| Failed devices | Mean baseline MAE | AI MAE | Error reduction | Coverage |
|---|---:|---:|---:|---:|
| Chest | 0.6009 | 0.4899 | 18.47% | 91.87% |
| Ankle | 0.6441 | 0.4716 | 26.79% | 90.85% |
| Wrist | 0.7259 | 0.5809 | 19.98% | 87.82% |
| Chest + ankle | 0.6287 | 0.5136 | 18.30% | 90.05% |
| Chest + wrist | 0.6813 | 0.5663 | 16.88% | 88.45% |
| Ankle + wrist | 0.6850 | 0.6170 | 9.93% | 92.21% |

The nominal interval target is 90%, not a per-prediction guarantee. The weakest individual channel coverage in these offline tests is approximately 72.38%.

### 4.3 Integrated reconstruction

| Scenario | Mean MAE | Last-observation MAE | SenseFusion MAE | Reconstruction rate |
|---|---:|---:|---:|---:|
| Ankle stuck | 0.7297 | 0.6114 | 0.4580 | 100.00% |
| Ankle + wrist dropout | 0.7301 | 0.5603 | 0.6066 | 100.00% |
| Chest + ankle dropout | 0.7483 | 0.6291 | 0.5932 | 100.00% |
| Chest noise | 0.7818 | 0.6609 | 0.5127 | 100.00% |
| Chest + wrist dropout | 0.7370 | 0.5462 | 0.5587 | 98.21% |
| Wrist dropout | 0.7305 | 0.5092 | 0.4277 | 100.00% |

Errors are compared on the same successfully inferred, truly affected measurements. Reconstruction rate is reported separately so abstentions are not hidden. SenseFusion beats mean replacement in all six scenarios and last-observation replacement in four of six.

### 4.4 Recalibration and downstream activity recognition

For repeated single-device failures, normalized MAE decreases from **0.5352 to 0.4041** after recovery-based adaptation (24.50% reduction).

| Condition | Accuracy | Macro F1 | Abstention rate |
|---|---:|---:|---:|
| Healthy recordings | 98.21% | 0.9821 | 0.00% |
| Mean replacement | 34.92% | 0.3660 | 0.20% |
| Last observation | 48.61% | 0.4646 | 0.20% |
| SenseFusion | 53.87% | 0.5489 | 0.30% |

Each condition uses 1,008 evaluated activity windows; the same clean reference windows can recur across fault scenarios. SenseFusion improves accuracy by 18.95 percentage points over mean replacement and 5.26 points over last observation. It does not fully restore healthy-sensor performance.

### 4.5 Safety and computation

All 48 complete-dropout events passed the measurement-withholding test. The local pipeline processed 3,360 seconds of replayed recordings in 14.77 seconds (~227 times the recording duration). This timing excludes classification, physical sensor communication, networking and dashboard rendering; it is not an end-to-end real-time latency measurement.

Detailed evidence: [detection](results/detection_test.csv), [reconstruction](results/reconstruction_test.csv), [integrated pipeline](results/pipeline_test.csv), [uncertainty](results/uncertainty_test.csv), [channel coverage](results/uncertainty_channels_test.csv), [activity](results/activity_test.csv), [recalibration](results/recalibration_test.csv), [safety](results/safety_test.csv), [runtime](results/runtime_test.csv).

## 5. Interactive dashboard

Open the [live application](https://sensefusion-ai-snh.streamlit.app/) and select a recorded activity. Choose a device or combination of devices, select a fault type and set the failure interval. Inspect a completed replay window and a signal channel associated with the affected device.

Enable repeated failure to examine recovery feedback and subsequent reconstruction. Enable hidden ground truth to compare estimates with the original recordings. Select all three devices with dropout to demonstrate unavailable readings and activity abstention. The Experimental Results tab displays saved evaluation CSVs rather than invented metrics.

## 6. Run locally

Python 3.11 is recommended to match the development environment. The checked-in model artifacts and demonstration recordings are sufficient to launch the dashboard; the full dataset is not required for this step.

```bash
git clone https://github.com/AbhinavTheTechie/SenseFusion.git
cd SenseFusion
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Then install the pinned dependencies and launch:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Only deserialize Joblib files from a trusted source. Model compatibility across different scikit-learn versions is not guaranteed.

## 7. Reproduce experiments

Download the original [MHEALTH dataset](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) and extract the ten `mHealth_subject*.log` files under `data/raw/` (nested directories are supported). The full raw and processed datasets are intentionally excluded from version control.

To evaluate the supplied trained models against the original held-out recordings:

```bash
python src/preprocessing.py
python src/evaluate.py
```

For a complete rebuild of the training and evaluation pipeline, run the following in order after obtaining the dataset:

```bash
python src/preprocessing.py
python src/sensor_health.py
python src/reconstruction.py
python src/uncertainty.py
python src/recalibration.py
python src/activity_recognition.py
python src/evaluate.py
python src/prepare_demo.py
```

These commands can overwrite generated local artifacts and result files. Runtime can vary across machines. The published results are the recorded results of the original development run; avoid selecting model parameters using the final test subjects.

## 8. Repository structure

```text
SenseFusion/
├── .streamlit/config.toml      # Dashboard theme
├── app.py                     # Interactive application
├── src/
│   ├── preprocessing.py       # Subject-wise dataset preparation
│   ├── sensor_health.py        # Fault injection and detection
│   ├── reconstruction.py       # Multimodal regression
│   ├── uncertainty.py          # Prediction interval calibration
│   ├── recalibration.py        # Recovery and adaptive correction
│   ├── activity_recognition.py # Downstream classification
│   ├── evaluate.py             # Held-out experiment suite
│   └── prepare_demo.py         # Compact replay archive generation
├── models/                    # Trained artifacts and validation outputs
├── results/                   # Final experiment CSVs
├── check_data.py               # Dataset inspection
├── check_environment.py        # Environment verification
├── requirements.txt           # Pinned dependencies
├── DATA_ATTRIBUTION.md         # Dataset credit and modifications
└── README.md
```

## 9. Limitations and future work

- Only two held-out subjects and controlled synthetic faults are used in the final evaluation; generalization to new environments and real physical failures remains unverified.
- The health monitor operates on complete one-second windows, and reconstruction depends on trusted current and historical measurements.
- Two-device failures can be difficult to reconstruct; simpler temporal baselines can perform better in some scenarios.
- Prediction intervals are empirically calibrated and can under-cover individual signals or shifted data. ECG estimates must not be treated as actual clinical measurements.
- Activity recognition covers only the twelve predefined activities.
- Future work: real sensor integration, broader fault severities and durations, larger subject cohorts, improved temporal models and adaptive baseline selection.

SenseFusion is an educational research prototype, not a medical device or a validated safety-critical system.

## 10. AI assistance, attribution and rights

ChatGPT was used extensively for project planning, architecture discussions, generation and refinement of implementation code, debugging guidance, and documentation. The participant configured the environment, executed the pipeline, ran the experiments and deployed the application. Reported experimental figures are based on actual program outputs. This statement is intended to be transparent about AI assistance; it does not claim compliance with any specific hackathon rule without review.

Third-party tools include Python, NumPy, pandas, SciPy, scikit-learn, Joblib, PyArrow, Plotly, Streamlit, Graphviz, Matplotlib, Hugging Face Hub and GitHub. Their respective licenses remain applicable.

**Dataset citation:** Banos, O., Garcia, R., & Saez, A. (2014). MHEALTH [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TW22. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md) for modifications and reuse details.

The dataset license is distinct from the project's source-code and model licensing. No separate project license is declared here pending review of the hackathon's intellectual property terms.

## Author

**Abhinav Paila** — B.Tech, Computer Science and Engineering (Data Science), GITAM, Visakhapatnam.

Developed for SpectoV National Hackathon 2026 — SNH-AI-04.
