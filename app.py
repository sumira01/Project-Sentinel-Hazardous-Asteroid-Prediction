
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Project Sentinel",
    page_icon="🛰️",
    layout="wide"
)

MODEL_FILE = "project_sentinel_neo_model.joblib"
DATA_FILE = "neo (3).csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    df["estimated_diameter_mean"] = (
        df["est_diameter_min"] + df["est_diameter_max"]
    ) / 2

    return df

model = load_model()
df = load_data()

st.title("🛰️ PROJECT SENTINEL")
st.subheader("Hazardous Asteroid Prediction AI")
st.write(
    "An interactive dashboard to explore Near-Earth Objects "
    "and predict whether an asteroid is classified as hazardous."
)

st.divider()

# Overview
st.header("📊 Dataset Overview")

total = len(df)
hazardous = int(df["hazardous"].sum())
safe = total - hazardous

c1, c2, c3 = st.columns(3)

c1.metric("Total Asteroids", f"{total:,}")
c2.metric("Hazardous Objects", f"{hazardous:,}")
c3.metric("Non-Hazardous Objects", f"{safe:,}")

st.divider()

# Dataset charts
st.header("🔍 Asteroid Data Analysis")

left, right = st.columns(2)

with left:
    st.write("**Hazardous vs Non-Hazardous**")
    counts = df["hazardous"].value_counts()
    fig, ax = plt.subplots()
    ax.bar(
        ["Non-Hazardous", "Hazardous"],
        [counts.get(False, 0), counts.get(True, 0)]
    )
    ax.set_ylabel("Number of Asteroids")
    st.pyplot(fig)

with right:
    st.write("**Asteroid Relative Velocity**")
    fig, ax = plt.subplots()
    ax.hist(df["relative_velocity"], bins=30)
    ax.set_xlabel("Relative Velocity")
    ax.set_ylabel("Count")
    st.pyplot(fig)

st.write("**Asteroid Diameter Distribution**")
fig, ax = plt.subplots()
ax.hist(df["estimated_diameter_mean"], bins=30)
ax.set_xlabel("Mean Estimated Diameter")
ax.set_ylabel("Count")
st.pyplot(fig)

st.divider()

# Prediction
st.header("🤖 AI Asteroid Prediction")
st.write("Enter asteroid details to get a model prediction.")

with st.form("prediction_form"):
    magnitude = st.number_input(
        "Absolute Magnitude",
        min_value=-10.0,
        max_value=40.0,
        value=22.0
    )

    diameter = st.number_input(
        "Mean Estimated Diameter",
        min_value=0.0,
        max_value=100.0,
        value=0.1
    )

    velocity = st.number_input(
        "Relative Velocity",
        min_value=0.0,
        max_value=200000.0,
        value=25000.0
    )

    distance = st.number_input(
        "Miss Distance",
        min_value=0.0,
        max_value=1000000000.0,
        value=50000000.0
    )

    submitted = st.form_submit_button("Predict Asteroid")

if submitted:
    input_data = pd.DataFrame([{
        "absolute_magnitude": magnitude,
        "estimated_diameter_mean": diameter,
        "relative_velocity": velocity,
        "miss_distance": distance
    }])

    prediction = model.predict(input_data)[0]

    if bool(prediction):
        st.error("Model Prediction: Hazardous")
    else:
        st.success("Model Prediction: Non-Hazardous")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0]
        st.write(
            f"Model probability for hazardous class: "
            f"{probability[1] * 100:.2f}%"
        )

st.divider()

# Dataset preview
st.header("📄 Dataset Preview")
st.dataframe(df.head(100), use_container_width=True)

st.caption(
    "Educational project only. This model predicts the dataset's "
    "hazardous label and is not an official NASA risk assessment."
)
