# app/main.py
# Bike Demand Forecaster — Streamlit app
# Loads the pre-trained model artifact (app/bike_model.joblib) and serves an
# interactive demand prediction form.
#
# Run from the repo root:
#   python train_model.py            # creates app/bike_model.joblib (run once)
#   streamlit run app/main.py

import os
import joblib
import pandas as pd
import streamlit as st

# ── Load the trained model artifact ──────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "bike_model.joblib")


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"]


model, FEATURES = load_model()

# UCI normalisation scales (the model was trained on these normalised values)
TEMP_SCALE, ATEMP_SCALE, HUM_SCALE, WIND_SCALE = 41.0, 50.0, 100.0, 67.0

SEASONS = {"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4}
WEEKDAYS = {"Sunday": 0, "Monday": 1, "Tuesday": 2, "Wednesday": 3,
            "Thursday": 4, "Friday": 5, "Saturday": 6}
WEATHER = {"1 — Clear / Few clouds": 1, "2 — Mist / Cloudy": 2,
           "3 — Light rain / snow": 3, "4 — Heavy rain / snow": 4}


def predict_demand(hr, workingday, weathersit, temp_c, hum_pct, wind_kmh,
                   season, yr, mnth, holiday, weekday):
    """Build one normalised feature row and return the predicted rental count."""
    row = {
        "season": season, "yr": yr, "mnth": mnth, "hr": hr,
        "holiday": holiday, "weekday": weekday, "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp_c / TEMP_SCALE,
        "atemp": temp_c / ATEMP_SCALE,   # feels-like proxied from temp
        "hum": hum_pct / HUM_SCALE,
        "windspeed": wind_kmh / WIND_SCALE,
    }
    X = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
    pred = float(model.predict(X)[0])
    return max(0, round(pred)), row


# ── UI ───────────────────────────────────────────────────────────────────────
st.title("🚲 Bike Demand Forecaster")
st.write("Predict hourly bike rental demand using a trained gradient boosting model.")

col1, col2 = st.columns(2)
with col1:
    hr = st.slider("Hour of day", 0, 23, 8)
    st.write("Day type")
    day_type = st.radio("Day type", ["Working day", "Weekend / Holiday"],
                        label_visibility="collapsed")
with col2:
    weather_label = st.selectbox("Weather situation", list(WEATHER.keys()))
    temp_c = st.slider("Temperature (°C)", -10, 41, 20)

st.divider()
col3, col4 = st.columns(2)
with col3:
    hum_pct = st.slider("Humidity (%)", 0, 100, 55)
with col4:
    wind_kmh = st.slider("Wind speed (km/h)", 0, 67, 15)

with st.expander("⚙️ Advanced options (season, month, weekday, year)"):
    a1, a2 = st.columns(2)
    with a1:
        season_label = st.selectbox("Season", list(SEASONS.keys()), index=1)
        mnth = st.slider("Month", 1, 12, 6)
    with a2:
        weekday_label = st.selectbox("Weekday", list(WEEKDAYS.keys()), index=3)
        year_label = st.radio("Year", ["2011", "2012"], index=1, horizontal=True)
    holiday_label = st.radio("Public holiday?", ["No", "Yes"], horizontal=True)

# ── Map UI selections to model inputs ─────────────────────────────────────────
workingday = 1 if day_type == "Working day" else 0
weathersit = WEATHER[weather_label]
season = SEASONS[season_label]
weekday = WEEKDAYS[weekday_label]
yr = 0 if year_label == "2011" else 1
holiday = 1 if holiday_label == "Yes" else 0

if st.button("🔮 Predict demand", use_container_width=True):
    pred, sent = predict_demand(hr, workingday, weathersit, temp_c, hum_pct,
                                wind_kmh, season, yr, mnth, holiday, weekday)

    st.metric("Predicted rentals this hour", pred)

    if pred < 50:
        st.info("🌙 Very low demand")
    elif pred < 200:
        st.success("🚲 Moderate demand")
    elif pred < 450:
        st.success("🚴 High demand")
    else:
        st.error("⚡ Very high demand")

    with st.expander("🔎 Normalised inputs sent to model"):
        st.json(sent)
