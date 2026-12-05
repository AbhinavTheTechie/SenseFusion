
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from preprocessing import SENSOR_COLUMNS, SAMPLING_RATE

from sensor_health import (
    WINDOW_SIZE,
    GROUP_INDICES,
    inject_failure
)

from recalibration import run_pipeline

from activity_recognition import (
    ACTIVITY_NAMES,
    classify_window,
    find_activity_segments
)

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

st.set_page_config(
    page_title="SenseFusion | Sensor Intelligence",
    page_icon="📡",
    layout="wide"
)

BLUE = "#38BDF8"
TEAL = "#14B8A6"
AMBER = "#FBBF24"
RED = "#F87171"
GRAY = "#94A3B8"


# ==================================================
# 2. CUSTOM STYLING
# ==================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    div[data-testid="stMetric"] {
        background: #131E30;
        border: 1px solid #26354A;
        border-radius: 14px;
        padding: 18px;
    }

    h1, h2, h3 {
        letter-spacing: -0.5px;
    }

    .subtitle {
        color: #94A3B8;
        letter-spacing: 2px;
        font-size: 12px;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 3. LOAD EXISTING AI MODELS
# ==================================================

@st.cache_resource
def load_assets():

    reconstruction = joblib.load(
        MODEL_DIR / "reconstruction.joblib"
    )

    uncertainty = joblib.load(
        MODEL_DIR / "uncertainty.joblib"
    )

    classifier = joblib.load(
        MODEL_DIR / "activity.joblib"
    )

    thresholds = np.load(
        MODEL_DIR / "sensor_thresholds.npy"
    )

    return (
        reconstruction,
        uncertainty,
        classifier,
        thresholds
    )


# ==================================================
# 4. LOAD DEMONSTRATION RECORDINGS
# ==================================================

@st.cache_data
def load_recordings():

    # Compact demonstration dataset for deployment
    demo_path = MODEL_DIR / "demo_recordings.npz"

    if demo_path.exists():

        with np.load(
            demo_path,
            allow_pickle=False
        ) as archive:

            return {
                int(key): archive[key].copy()
                for key in archive.files
            }

    # Use validation recordings during development
    validation_path = (
        ROOT / "data" / "processed"
        / "validation.parquet"
    )

    df = pd.read_parquet(validation_path)

    subject = df[df["subject_id"] == 8]

    segments = find_activity_segments(subject)

    return {
        int(label): values
        for label, values in segments
        if len(values) >= 16 * WINDOW_SIZE
    }


@st.cache_data
def load_results(filename):

    return pd.read_csv(
        RESULTS_DIR / filename
    )


# ==================================================
# 5. EXECUTE INTERACTIVE FAILURE SIMULATION
# ==================================================

@st.cache_data(show_spinner=False)
def simulate(
    activity,
    failed_devices,
    failure_type,
    events,
    seed
):

    models, calibrations, _, thresholds = (
        load_assets()
    )

    recordings = load_recordings()

    original = recordings[activity].copy()

    corrupted = original.copy()

    rng = np.random.default_rng(seed)

    for start, end in events:

        for device in failed_devices:

            inject_failure(
                corrupted,
                device,
                failure_type,
                start,
                end,
                thresholds,
                rng
            )

    result = run_pipeline(
        corrupted,
        models,
        calibrations,
        thresholds
    )

    return original, corrupted, result


# ==================================================
# 6. SENSOR RECONSTRUCTION CHART
# ==================================================

def reconstruction_chart(
    original,
    result,
    channel,
    events,
    inspect_second,
    show_truth
):

    index = SENSOR_COLUMNS.index(channel)

    output = result["output"][:, index]

    sources = result["source"][:, index]

    lower = result["lower"][:, index]
    upper = result["upper"][:, index]

    t = np.arange(len(output)) / SAMPLING_RATE

    observed = np.where(
        sources == "observed",
        output,
        np.nan
    )

    inferred = np.where(
        sources == "inferred",
        output,
        np.nan
    )

    fig = go.Figure()

    # Shade injected failure periods
    for start, end in events:

        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor=RED,
            opacity=0.07,
            line_width=0
        )

    # Draw uncertainty intervals separately
    # for each continuous inferred region
    valid = np.flatnonzero(
        np.isfinite(lower)
        & np.isfinite(upper)
        & (sources == "inferred")
    )

    if len(valid):

        runs = np.split(
            valid,
            np.where(np.diff(valid) != 1)[0] + 1
        )

        for number, run in enumerate(runs):

            fig.add_trace(go.Scatter(
                x=t[run],
                y=upper[run],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip"
            ))

            fig.add_trace(go.Scatter(
                x=t[run],
                y=lower[run],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(251,191,36,0.18)",
                name="Uncertainty interval",
                showlegend=(number == 0),
                hoverinfo="skip"
            ))

    if show_truth:

        fig.add_trace(go.Scatter(
            x=t,
            y=original[:len(t), index],
            name="Hidden ground truth",
            mode="lines",
            line=dict(
                color=GRAY,
                width=1.4,
                dash="dot"
            )
        ))

    fig.add_trace(go.Scatter(
        x=t,
        y=observed,
        name="Observed measurement",
        mode="lines",
        connectgaps=False,
        line=dict(color=BLUE, width=2)
    ))

    fig.add_trace(go.Scatter(
        x=t,
        y=inferred,
        name="AI reconstruction",
        mode="lines",
        connectgaps=False,
        line=dict(
            color=AMBER,
            width=2,
            dash="dash"
        )
    ))

    fig.add_vline(
        x=inspect_second + 1,
        line_dash="dot",
        line_color=TEAL
    )

    fig.update_layout(
        template="plotly_dark",
        height=440,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        xaxis_title="Recording time (seconds)",
        yaxis_title=channel,
        legend=dict(
            orientation="h",
            y=1.15
        ),
        margin=dict(
            l=20, r=20, t=60, b=20
        )
    )

    return fig


# ==================================================
# 7. SENSOR HEALTH TIMELINE
# ==================================================

def health_chart(records):

    state_codes = {
        "healthy": 0,
        "recovering": 1,
        "dropout": 2,
        "stuck": 2,
        "noise": 2
    }

    table = records.pivot(
        index="device",
        columns="second",
        values="state"
    ).reindex(
        ["chest", "ankle", "wrist"]
    )

    codes = np.array([
        [state_codes[value] for value in row]
        for row in table.to_numpy()
    ])

    fig = go.Figure(go.Heatmap(
        z=codes,
        x=table.columns,
        y=table.index.str.title(),
        text=table.to_numpy(),
        hovertemplate=(
            "Device: %{y}<br>"
            "Second: %{x}<br>"
            "State: %{text}<extra></extra>"
        ),
        zmin=0,
        zmax=2,
        colorscale=[
            [0.0, TEAL],
            [0.2499, TEAL],
            [0.25, AMBER],
            [0.7499, AMBER],
            [0.75, RED],
            [1.0, RED]
        ],
        showscale=False,
        xgap=2,
        ygap=4
    ))

    fig.update_layout(
        template="plotly_dark",
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Recording second",
        margin=dict(
            l=20, r=20, t=10, b=20
        )
    )

    fig.update_yaxes(autorange="reversed")

    return fig


# ==================================================
# 8. HEADER AND RESOURCE VALIDATION
# ==================================================

st.title("📡 SenseFusion")

st.markdown(
    """
    <div class="subtitle">
    RESILIENT MULTIMODAL INTELLIGENCE |
    SNH-AI-04
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "SpectoV National Hackathon 2026 • AI Track"
)

try:

    models, calibrations, classifier, thresholds = (
        load_assets()
    )

    recordings = load_recordings()

    detection = load_results(
        "detection_test.csv"
    )

    activity_results = load_results(
        "activity_test.csv"
    )

    recalibration = load_results(
        "recalibration_test.csv"
    )

except Exception as error:

    st.error(
        f"Unable to load project resources: {error}"
    )

    st.info(
        "Run preprocessing, model training and "
        "final evaluation before starting the app."
    )

    st.stop()

if not recordings:

    st.error("No eligible demonstration recordings.")

    st.stop()


# ==================================================
# 9. SIDEBAR CONTROLS
# ==================================================

with st.sidebar:

    st.header("Simulation Controls")

    activity = st.selectbox(
        "Select recorded activity",
        options=sorted(recordings.keys()),
        format_func=lambda x: ACTIVITY_NAMES[x],
        index=list(
            sorted(recordings.keys())
        ).index(4) if 4 in recordings else 0
    )

    failed_devices = st.multiselect(
        "Simulate failure of",
        options=["chest", "ankle", "wrist"],
        default=["wrist"],
        format_func=str.title
    )

    failure_type = st.selectbox(
        "Failure type",
        options=["dropout", "stuck", "noise"],
        format_func=str.title
    )

    duration = (
        len(recordings[activity]) // WINDOW_SIZE
    )

    start, end = st.slider(
        "First failure interval (seconds)",
        min_value=2,
        max_value=min(8, duration - 7),
        value=(2, 5)
    )

    repeat_failure = st.checkbox(
        "Enable repeated failure",
        value=True
    )

    events = [(start, end)]

    if repeat_failure:

        events.append((10, 14))

    if not failed_devices:

        events = []

    show_truth = st.checkbox(
        "Reveal hidden ground truth",
        value=False
    )

    st.divider()

    st.caption(
        "Recorded-data simulation using real "
        "MHEALTH sensor signals and injected faults."
    )

    st.caption(
        "Model weights remain fixed. Recovery "
        "corrections adapt within each replay."
    )


# ==================================================
# 10. DASHBOARD TABS
# ==================================================

control_tab, results_tab, about_tab = st.tabs([
    "Control Center",
    "Experimental Results",
    "About SenseFusion"
])


# ==================================================
# 11. INTERACTIVE CONTROL CENTER
# ==================================================

with control_tab:

    st.subheader("Sensor Intelligence Control Center")

    with st.spinner("Processing sensor recording..."):

        original, corrupted, result = simulate(
            activity,
            tuple(failed_devices),
            failure_type,
            tuple(events),
            42
        )

    records = result["records"]

    duration = len(result["output"]) // WINDOW_SIZE

    inspect_second = st.slider(
        "Replay position — completed window",
        min_value=0,
        max_value=duration - 1,
        value=min(start, duration - 1)
    )

    current = records[
        records["second"] == inspect_second
    ]

    st.subheader("Detected Device Status")

    device_columns = st.columns(3)

    for column, device in zip(
        device_columns,
        ["chest", "ankle", "wrist"]
    ):

        row = current[
            current["device"] == device
        ].iloc[0]

        state = row["state"]

        with column:

            st.metric(
                device.title(),
                state.upper()
            )

            st.caption(
                f"Source: {row['source']}"
            )

            if state == "healthy":

                st.success("Measurements accepted")

            elif state == "recovering":

                st.warning(
                    "Recovered • observed data"
                )

                if row["calibration_updated"]:

                    st.caption(
                        "Adaptive correction updated"
                    )

            else:

                st.error(
                    "Fault detected automatically"
                )

    st.divider()

    # Classify the currently inspected window
    a = inspect_second * WINDOW_SIZE
    b = a + WINDOW_SIZE

    current_window = result["output"][a:b]

    label, score = classify_window(
        classifier,
        current_window
    )

    left, right = st.columns(2)

    with left:

        st.metric(
            "Estimated activity",
            ACTIVITY_NAMES.get(label, "Unknown")
        )

        if label == -1:

            st.warning(
                "Insufficient reliable information"
            )

        else:

            st.caption(
                f"Uncalibrated model score: "
                f"{score * 100:.1f}%"
            )

    with right:

        st.metric(
            "Recalibration updates so far",
            int(records.loc[
                records["second"] <= inspect_second,
                "calibration_updated"
            ].sum())
        )

    if show_truth:

        st.info(
            "Recorded activity label: "
            + ACTIVITY_NAMES[activity]
        )

    st.subheader("Multimodal Signal Reconstruction")

    default_channel = (
        GROUP_INDICES[failed_devices[0]][0]
        if failed_devices
        else 0
    )

    channel = st.selectbox(
        "Inspect sensor channel",
        SENSOR_COLUMNS,
        index=default_channel
    )

    fig = reconstruction_chart(
        original,
        result,
        channel,
        events,
        inspect_second,
        show_truth
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Blue = observed. Amber = AI-inferred. "
        "Shaded intervals = estimated uncertainty. "
        "Gaps = unavailable measurements. "
        "Vertical cursor = completed replay window."
    )

    st.subheader("Sensor Health Timeline")

    st.plotly_chart(
        health_chart(records),
        use_container_width=True
    )

    st.caption(
        "Teal: healthy • Amber: recovering "
        "• Red: detected failure"
    )

    # Summarize provenance for the entire replay
    st.subheader("Measurement Provenance")

    source = result["source"]

    observed_count = int(
        (source == "observed").sum()
    )

    inferred_count = int(
        (source == "inferred").sum()
    )

    unavailable_count = int(
        (source == "unavailable").sum()
    )

    cols = st.columns(3)

    cols[0].metric(
        "Observed",
        f"{observed_count:,}"
    )

    cols[1].metric(
        "AI-inferred",
        f"{inferred_count:,}"
    )

    cols[2].metric(
        "Unavailable",
        f"{unavailable_count:,}"
    )

    provenance = go.Figure(go.Pie(
        labels=[
            "Observed",
            "AI-inferred",
            "Unavailable"
        ],
        values=[
            observed_count,
            inferred_count,
            unavailable_count
        ],
        hole=0.65,
        marker=dict(
            colors=[BLUE, AMBER, GRAY]
        )
    ))

    provenance.update_layout(
        template="plotly_dark",
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(
            l=10, r=10, t=10, b=10
        )
    )

    st.plotly_chart(
        provenance,
        use_container_width=True
    )

    # Ground truth is used only for evaluation
    if show_truth:

        st.subheader("Replay Reconstruction Evaluation")

        valid = (
            (source == "inferred")
            & np.isfinite(result["output"])
        )

        if valid.any():

            actual = original[:len(source)]

            errors = np.abs(
                actual - result["output"]
            )

            scale = np.ones(
                len(SENSOR_COLUMNS)
            )

            for device, indices in (
                GROUP_INDICES.items()
            ):

                scale[indices] = models[
                    device
                ]["target_scale"]

            normalized_errors = errors / scale

            coverage = (
                (actual >= result["lower"])
                & (actual <= result["upper"])
            )

            cols = st.columns(2)

            cols[0].metric(
                "Replay normalized MAE",
                f"{normalized_errors[valid].mean():.4f}"
            )

            cols[1].metric(
                "Empirical interval coverage",
                f"{coverage[valid].mean() * 100:.2f}%"
            )

        else:

            st.info(
                "No inferred readings to evaluate."
            )

    st.subheader("Recovery and Recalibration Log")

    recovery = records[
        records["state"] == "recovering"
    ]

    if recovery.empty:

        st.info("No detected recovery events.")

    else:

        st.dataframe(
            recovery[[
                "second",
                "device",
                "state",
                "source",
                "calibration_updated"
            ]],
            hide_index=True,
            use_container_width=True
        )


# ==================================================
# 12. EXPERIMENTAL RESULTS
# ==================================================

with results_tab:

    st.subheader("Held-out Test Evaluation")

    st.caption(
        "Subjects 9 and 10 • Fixed trained models "
        "• Genuine saved experimental results"
    )

    safety = load_results(
        "safety_test.csv"
    )

    runtime = load_results(
        "runtime_test.csv"
    )

    detection_row = detection.iloc[0]

    recalibration_row = recalibration.iloc[0]

    cols = st.columns(4)

    cols[0].metric(
        "Detection F1",
        f"{detection_row['f1_score'] * 100:.2f}%"
    )

    cols[1].metric(
        "Detection recall",
        f"{detection_row['recall'] * 100:.2f}%"
    )

    cols[2].metric(
        "Recalibration error reduction",
        f"{recalibration_row['improvement_percent']:.2f}%"
    )

    passed = int(
        safety["safe_abstention"].sum()
    )

    cols[3].metric(
        "Safe abstention events",
        f"{passed}/{len(safety)}"
    )

    st.divider()

    # Failure detection confusion matrix
    st.subheader("Sensor Failure Detection")

    matrix = [
        [
            detection_row["true_negatives"],
            detection_row["false_positives"]
        ],
        [
            detection_row["false_negatives"],
            detection_row["true_positives"]
        ]
    ]

    fig = px.imshow(
        np.asarray(matrix, dtype=int),
        x=["Healthy", "Failed"],
        y=["Healthy", "Failed"],
        text_auto=True,
        color_continuous_scale="Teal"
    )

    fig.update_layout(
        template="plotly_dark",
        height=350,
        xaxis_title="Predicted condition",
        yaxis_title="Actual condition"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Multimodal Reconstruction")

    reconstruction = load_results(
        "reconstruction_test.csv"
    )

    fig = px.bar(
        reconstruction,
        x="failed_devices",
        y=["baseline_mae", "normalized_mae"],
        barmode="group",
        color_discrete_sequence=[GRAY, TEAL],
        labels={
            "failed_devices": "Failed devices",
            "value": "Normalized MAE",
            "variable": "Method"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name={
                "baseline_mae": "Mean baseline",
                "normalized_mae": "SenseFusion"
            }.get(trace.name, trace.name)
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Lower normalized MAE indicates "
        "better reconstruction."
    )

    st.subheader("Integrated Baseline Comparison")

    pipeline = load_results(
        "pipeline_test.csv"
    )

    fig = px.bar(
        pipeline,
        x="scenario",
        y=[
            "mean_mae",
            "locf_mae",
            "sensefusion_mae"
        ],
        barmode="group",
        color_discrete_sequence=[
            GRAY, BLUE, TEAL
        ],
        labels={
            "scenario": "Failure scenario",
            "value": "Normalized MAE",
            "variable": "Method"
        }
    )

    fig.for_each_trace(
        lambda trace: trace.update(
            name={
                "mean_mae": "Mean replacement",
                "locf_mae": "Last observation",
                "sensefusion_mae": "SenseFusion"
            }.get(trace.name, trace.name)
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        pipeline.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Uncertainty Calibration")

    uncertainty = load_results(
        "uncertainty_test.csv"
    )

    fig = px.bar(
        uncertainty,
        x="failed_devices",
        y="coverage_percent",
        color_discrete_sequence=[TEAL],
        labels={
            "failed_devices": "Failed devices",
            "coverage_percent": "Empirical coverage (%)"
        }
    )

    fig.add_hline(
        y=90,
        line_dash="dash",
        line_color=AMBER,
        annotation_text="90% target"
    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Empirical coverage varies by subject "
        "and individual signal channel. "
        "It is not a guaranteed probability."
    )

    st.subheader("Activity Recognition")

    readable = activity_results.copy()

    readable["condition"] = readable[
        "condition"
    ].map({
        "healthy": "Healthy sensors",
        "mean_replacement": "Mean replacement",
        "last_observation": "Last observation",
        "sensefusion": "SenseFusion"
    })

    fig = px.bar(
        readable,
        x="condition",
        y="accuracy_percent",
        color="condition",
        color_discrete_sequence=[
            BLUE, GRAY, "#64748B", TEAL
        ],
        labels={
            "condition": "Method",
            "accuracy_percent": "Accuracy (%)"
        },
        text_auto=".2f"
    )

    fig.update_yaxes(range=[0, 100])

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        readable.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Adaptive Recalibration")

    fig = go.Figure(go.Bar(
        x=["Original AI", "Recalibrated AI"],
        y=[
            recalibration_row["original_mae"],
            recalibration_row["recalibrated_mae"]
        ],
        marker_color=[GRAY, TEAL]
    ))

    fig.update_layout(
        yaxis_title="Normalized MAE",
        height=330
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Computational Performance")

    timing = runtime.iloc[0]

    cols = st.columns(3)

    cols[0].metric(
        "Recording duration",
        f"{timing['recording_seconds']:.2f} s"
    )

    cols[1].metric(
        "Processing time",
        f"{timing['processing_seconds']:.2f} s"
    )

    speed = (
        timing["recording_seconds"]
        / max(timing["processing_seconds"], 1e-8)
    )

    cols[2].metric(
        "Replay computation speed",
        f"{speed:.1f}x"
    )

    st.caption(
        "Local pipeline computation only. "
        "Not a physical sensor latency benchmark."
    )

    st.subheader("Download Experimental Results")

    result_files = sorted(
        RESULTS_DIR.glob("*.csv")
    )

    if result_files:

        selected_file = st.selectbox(
            "Select experiment file",
            result_files,
            format_func=lambda path: path.name
        )

        st.download_button(
            "Download CSV",
            data=selected_file.read_bytes(),
            file_name=selected_file.name,
            mime="text/csv"
        )


# ==================================================
# 13. ABOUT THE PROJECT
# ==================================================

with about_tab:

    st.header("About SenseFusion")

    st.markdown(
        """
        SenseFusion is a fault-tolerant multimodal
        sensor intelligence system developed for
        **SpectoV National Hackathon 2026**.

        Its objective is to maintain useful
        sensor-based intelligence when one or
        more sensing devices become unreliable.
        """
    )

    st.subheader("System Architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        bgcolor="transparent";

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#131E30",
            color="#14B8A6",
            fontcolor="white",
            fontname="Arial"
        ];

        edge [color="#94A3B8"];

        A [label="Multimodal Sensor Signals"];
        B [label="Sensor Health Monitor"];
        C [label="Extra Trees Reconstruction"];
        D [label="Calibrated Uncertainty"];
        E [label="Adaptive EMA Recalibration"];
        F [label="Activity Recognition"];
        G [label="SenseFusion Dashboard"];

        A -> B -> C -> D -> E -> F -> G;
    }
    """)

    st.subheader("Technical Methodology")

    st.markdown(
        """
        - **Failure detection:** Statistical
          sensor-health monitoring with learned
          fluctuation thresholds.
        - **Reconstruction:** Six multi-output
          Extra Trees regression models.
        - **Temporal context:** Historical
          readings up to one second.
        - **Uncertainty:** Ensemble disagreement
          and conformal-style calibration.
        - **Recovery:** Bounded online residual
          correction using EMA.
        - **Context recognition:** Random Forest
          classification of twelve activities.
        """
    )

    st.subheader("Dataset")

    st.markdown(
        """
        **MHEALTH — UCI Machine Learning Repository**

        - 10 human subjects
        - 23 signal channels
        - 4 sensor modalities
        - 50 Hz sampling frequency
        - 1,215,745 processed samples

        Training: Subjects 1–6

        Validation and calibration: Subjects 7–8

        Final test: Subjects 9–10

        Dataset attribution: Banos et al.,
        MHEALTH Dataset, UCI Machine Learning
        Repository. CC BY 4.0.
        """
    )

    st.markdown(
        "[Official MHEALTH dataset]"
        "(https://archive.ics.uci.edu/dataset/"
        "319/mhealth+dataset)"
    )

    st.subheader("Limitations and Responsible Use")

    st.markdown(
        """
        - This prototype uses recorded sensor
          data with simulated faults.
        - It is not connected to live medical
          or wearable hardware.
        - Inferred measurements are estimates,
          not direct observations.
        - Uncertainty intervals are not
          guaranteed to cover every measurement.
        - Activity recognition is limited to
          twelve predefined activities.
        - Last-observation replacement performs
          better in some dual-device scenarios.
        - Complete sensor loss triggers
          abstention rather than unsupported
          predictions.
        - This system is not intended for
          clinical diagnosis or safety-critical
          deployment.
        """
    )


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    "SenseFusion • SNH-AI-04 • "
    "SpectoV National Hackathon 2026"
)
