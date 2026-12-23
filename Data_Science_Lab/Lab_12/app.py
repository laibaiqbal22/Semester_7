"""Streamlit website. Run: python -m streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model" / "models.joblib"
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
WEATHER = {"Clear or partly cloudy": 1, "Mist or cloudy": 2,
           "Light rain or snow": 3, "Heavy rain, snow or fog": 4}


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


def parse_number(label, text, low, high, whole, errors):
    """Return the number, or record an error that names the field."""
    text = text.strip()
    if not text:
        errors.append(f"{label}: enter a value.")
        return None
    try:
        value = float(text)
    except ValueError:
        errors.append(f"{label}: “{text}” is not a number.")
        return None
    if not low <= value <= high:   # also rejects nan and inf
        errors.append(f"{label}: must be from {low} to {high}.")
        return None
    if whole and not value.is_integer():
        errors.append(f"{label}: use a whole number.")
        return None
    return int(value) if whole else value


st.set_page_config(page_title="Bike demand planner", page_icon="🚲")
st.title("Hourly bike demand planner")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()
bundle = load_bundle()
cutoff = bundle["cutoff"]

st.write(
    "For rental operators deciding whether to arrange extra bicycles for one hour. "
    f"An alert means demand may reach **{cutoff} or more rentals in that hour**, "
    "the assumed number of bicycles available."
)

with st.form("inputs"):
    left, right = st.columns(2)
    hour_text = left.text_input("Hour of day (0–23, 24-hour clock)", placeholder="17")
    weekday = right.selectbox("Day of week", WEEKDAYS, index=None)
    month = left.selectbox("Month", MONTHS, index=None)
    weather = right.selectbox("Forecast weather", list(WEATHER), index=None)
    temp_text = left.text_input("Temperature (°C, −8 to 39)", placeholder="24")
    humidity_text = right.text_input("Relative humidity (%, 1 to 100)", placeholder="55")
    holiday = st.checkbox("This day is a public holiday")
    submitted = st.form_submit_button("Predict", type="primary")

# Results are drawn only on a submit run, so an invalid entry leaves none behind.
if submitted:
    errors = []
    hour = parse_number("Hour of day", hour_text, 0, 23, True, errors)
    temp = parse_number("Temperature", temp_text, -8, 39, False, errors)
    humidity = parse_number("Relative humidity", humidity_text, 1, 100, False, errors)
    for label, choice in [("Day of week", weekday), ("Month", month), ("Forecast weather", weather)]:
        if choice is None:
            errors.append(f"{label}: choose an option.")

    if errors:
        for message in errors:
            st.error(message)
        st.stop()

    row = pd.DataFrame([{
        "hour": hour, "weekday": WEEKDAYS.index(weekday),
        "month": MONTHS.index(month) + 1, "weather": WEATHER[weather],
        "temp_c": temp, "humidity_pct": humidity, "holiday": int(holiday),
    }])[bundle["features"]]

    raw = float(bundle["regressor"].predict(row)[0])
    alert = int(bundle["classifier"].predict(row)[0])
    estimate = max(0, round(raw))   # a linear model can go below zero

    st.metric("Estimated demand", f"{estimate} rentals per hour")
    show = st.warning if alert else st.success
    show(bundle["class_labels"][alert])
    st.caption(f"Estimate: {bundle['regressor_name']}. Alert: {bundle['classifier_name']}.")

    if (raw >= cutoff) != bool(alert):
        st.info(
            "The estimate and the alert disagree because the two models learned different "
            "objectives: one predicts a quantity, the other whether the cutoff is reached. "
            "Before acting, check the latest forecast, local events and recent rentals "
            "for this hour."
        )
    st.write(
        "Limitation: trained on Washington, D.C. data from 2011 to early 2012. It knows "
        "nothing about events, station locations or current stock, so verify before "
        "using it elsewhere."
    )
