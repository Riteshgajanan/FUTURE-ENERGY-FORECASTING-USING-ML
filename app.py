import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

# ------------------------------------
# PAGE CONFIG
# ------------------------------------
st.set_page_config(
    page_title="JeevanUrja — Energy Forecasting",
    layout="wide"
)

st.title("🔋 JeevanUrja — Intelligent Power Consumption Forecasting")
st.markdown("Real-time energy consumption prediction using a trained ML model.")

# ------------------------------------
# LOAD MODEL + SCALER
# ------------------------------------
@st.cache_resource
def load_model():
    try:
        model = joblib.load("energy_consumption_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler, None
    except FileNotFoundError as e:
        return None, None, f"Missing file: {e}"
    except Exception as e:
        return None, None, f"Error: {e}"

model, scaler, load_error = load_model()

if load_error:
    st.error(f"⚠️ Model could not be loaded. Reason: {load_error}")
    st.stop()

# ------------------------------------
# FEATURE ORDER
# ------------------------------------
FEATURE_ORDER = [
    "Temperature", "Humidity", "WindSpeed",
    "GeneralDiffuseFlows", "DiffuseFlows",
    "Hour", "DayOfWeek", "IsWeekend", "Month"
]

# ------------------------------------
# INPUT SECTION
# ------------------------------------
st.header("📥 Input Parameters")

col1, col2 = st.columns(2)

with col1:
    temp = st.number_input("🌡️ Temperature (°C)", 0.0, 50.0, 25.0)
    humidity = st.number_input("💧 Humidity (%)", 0.0, 100.0, 60.0)
    wind = st.number_input("🌬️ Wind Speed (m/s)", 0.0, 10.0, 3.0)
    gdf = st.number_input("☀️ General Diffuse Flows (W/m²)", 0.0, 500.0, 120.0)
    dfv = st.number_input("🌤️ Diffuse Flows (W/m²)", 0.0, 500.0, 80.0)

with col2:
    st.subheader("⏰ Date & Time")
    d = st.date_input("Select Date")
    t = st.time_input("Select Time")
    dt = datetime.combine(d, t)

    hour = dt.hour
    day = dt.weekday()
    month = dt.month
    weekend = 1 if day >= 5 else 0

    st.info(
        f"Derived Features → Hour: {hour}, "
        f"DayOfWeek: {day}, Month: {month}, Weekend: {weekend}"
    )

# ------------------------------------
# PREDICT
# ------------------------------------
if st.button("🔮 Predict Consumption"):
    input_df = pd.DataFrame(
        [[temp, humidity, wind, gdf, dfv, hour, day, weekend, month]],
        columns=FEATURE_ORDER
    )

    scaled = scaler.transform(input_df)
    pred = model.predict(scaled)[0]

    st.success(f"⚡ Predicted Total Consumption: **{pred:.2f} kW**")

# ------------------------------------
# SAMPLE PLOT
# ------------------------------------
st.markdown("---")
st.header("📊 Sample Energy Consumption Trend")

times = pd.date_range("2025-01-01", periods=24, freq="H")
values = 100 + 20 * np.sin(np.linspace(0, 2 * np.pi, 24)) + np.random.randn(24) * 3

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(times, values, linewidth=2)
ax.set_title("Hourly Energy Consumption (Demo)")
ax.set_xlabel("Time")
ax.set_ylabel("Consumption (kW)")

st.pyplot(fig)

st.caption("Developed by Ritesh — JeevanUrja Project")

