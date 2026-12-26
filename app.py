"""Streamlit UI for predicting food-delivery time."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Ensure the custom transformer module is importable when loading the joblib artifact.
import food_delivery_features  # noqa: F401


MODEL_PATH = Path(__file__).with_name("model.joblib")


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model.joblib is missing. Run `python train.py` before starting the app."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Dubai Delivery Time", page_icon="🛵")
st.title("Dubai Food Delivery Time")
st.write("Estimate delivery time from order and dispatch conditions.")

try:
    artifact = load_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.form("delivery_inputs"):
    area = st.selectbox(
        "Delivery area",
        [
            "Dubai Marina",
            "Jumeirah Village Circle",
            "Downtown Dubai",
            "Business Bay",
            "Al Barsha",
            "Deira",
            "Jumeirah",
            "Dubai Silicon Oasis",
        ],
    )
    food_type = st.selectbox(
        "Food type",
        [
            "Burgers",
            "Pizza",
            "Fried chicken",
            "Grills",
            "Sandwiches",
            "Salads",
            "Seafood",
            "Desserts",
        ],
    )
    time_of_day = st.selectbox(
        "Time of day", ["Morning", "Afternoon", "Lunch", "Evening", "Late night"]
    )
    distance_km = st.number_input(
        "Delivery distance (km)", min_value=0.1, max_value=50.0, value=4.1, step=0.1
    )
    items_in_order = st.number_input(
        "Items in order", min_value=1, max_value=20, value=2, step=1
    )
    traffic_level = st.selectbox("Traffic", ["Low", "Medium", "High", "Unknown"])
    weather = st.selectbox(
        "Weather", ["Clear", "Extreme heat", "Sandstorm", "Rain", "Fog", "Unknown"]
    )
    vehicle_type = st.selectbox("Vehicle", ["Motorbike", "Car", "Bicycle"])
    submitted = st.form_submit_button("Predict delivery time")

if submitted:
    row = pd.DataFrame(
        [
            {
                "area": area,
                "food_type": food_type,
                "time_of_day": time_of_day,
                "distance_km": distance_km,
                "items_in_order": items_in_order,
                "traffic_level": traffic_level,
                "weather": weather,
                "vehicle_type": vehicle_type,
            }
        ]
    )
    prediction = float(artifact["pipeline"].predict(row)[0])
    st.metric("Estimated delivery time", f"{prediction:.1f} minutes")

st.caption(
    "Predictions are estimates. Inputs should reflect information available before or "
    "during dispatch."
)
