
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AirAware AI 2.0",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AirAware AI 2.0")
st.subheader("Air Quality Monitoring & Forecasting Dashboard")
st.caption("Historical air-quality analysis and experimental forecasting")

# =====================================
# 2. LOAD DATA
# =====================================

@st.cache_data
def load_data():
    data = pd.read_csv("airaware_dataset_v2_flagged.csv")

    data["Date"] = pd.to_datetime(
        data["Date"], utc=True
    ).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()

    data["PM2.5"] = pd.to_numeric(
        data["PM2.5"], errors="coerce"
    )

    data = data.dropna(
        subset=["Date", "PM2.5", "City", "Station"]
    )

    return data.sort_values(["Station", "Date"])


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

# =====================================
# 3. SIDEBAR FILTERS
# =====================================

st.sidebar.header("🔎 Dashboard Filters")

cities = ["All"] + sorted(df["City"].unique())
selected_city = st.sidebar.selectbox("Select City", cities)

city_data = df.copy()

if selected_city != "All":
    city_data = city_data[city_data["City"] == selected_city]

stations = ["All"] + sorted(city_data["Station"].unique())

selected_station = st.sidebar.selectbox(
    "Select Station", stations
)

if selected_station != "All":
    city_data = city_data[
        city_data["Station"] == selected_station
    ]

min_date = city_data["Date"].min().date()
max_date = city_data["Date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(selected_dates) != 2:
    st.info("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = selected_dates

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()

filtered = city_data[
    (city_data["Date"].dt.date >= start_date)
    & (city_data["Date"].dt.date <= end_date)
].copy()

if filtered.empty:
    st.warning("No observations available for these filters.")
    st.stop()

# =====================================
# 4. POLLUTION LEVEL
# =====================================

def pollution_level(value):
    if value <= 30:
        return "Good"
    elif value <= 60:
        return "Satisfactory"
    elif value <= 90:
        return "Moderate"
    elif value <= 120:
        return "Poor"
    elif value <= 250:
        return "Very Poor"
    return "Severe"


filtered["Pollution Level"] = filtered["PM2.5"].apply(
    pollution_level
)

# =====================================
# 5. OVERVIEW
# =====================================

st.header("📊 Air Quality Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Average PM2.5", f"{filtered['PM2.5'].mean():.2f}")
c2.metric("Maximum PM2.5", f"{filtered['PM2.5'].max():.2f}")
c3.metric("Monitoring Stations", filtered["Station"].nunique())
c4.metric("Observations", f"{len(filtered):,}")

st.caption(
    "Metrics describe selected station observations, not citywide exposure."
)

# =====================================
# 6. POLLUTION LEVEL SUMMARY
# =====================================

st.header("⚠️ PM2.5 Level Summary")

level_order = [
    "Good", "Satisfactory", "Moderate",
    "Poor", "Very Poor", "Severe"
]

level_counts = (
    filtered["Pollution Level"]
    .value_counts()
    .reindex(level_order, fill_value=0)
    .rename_axis("Pollution Level")
    .reset_index(name="Observations")
)

fig = px.bar(
    level_counts,
    x="Pollution Level",
    y="Observations",
    color="Pollution Level",
    title="Observations by PM2.5 Concentration Band"
)

st.plotly_chart(fig, width="stretch")

st.caption(
    "Indicative PM2.5 concentration bands, not official AQI calculations."
)

# =====================================
# 7. HISTORICAL TREND
# =====================================

st.header("📈 Historical PM2.5 Trend")

show_extremes = st.checkbox(
    "Show full range including extreme readings",
    value=False
)

fig = px.line(
    filtered.sort_values("Date"),
    x="Date",
    y="PM2.5",
    color="Station",
    title="Daily PM2.5 Measurements"
)

if not show_extremes:
    fig.update_yaxes(range=[0, 300])

st.plotly_chart(fig, width="stretch")

# =====================================
# 8. STATION COMPARISON
# =====================================

st.header("🏙️ Station Comparison")

comparison = (
    filtered.groupby("Station")["PM2.5"]
    .mean()
    .reset_index()
    .sort_values("PM2.5", ascending=False)
)

fig = px.bar(
    comparison,
    x="Station",
    y="PM2.5",
    color="PM2.5",
    title="Average PM2.5 by Monitoring Station"
)

st.plotly_chart(fig, width="stretch")

# =====================================
# 9. LATEST AVAILABLE READINGS
# =====================================

st.header("🕒 Latest Available Readings")

latest = (
    city_data.sort_values("Date")
    .groupby("Station", as_index=False)
    .tail(1)
    .sort_values("Date", ascending=False)
    .copy()
)

latest["Pollution Level"] = latest["PM2.5"].apply(
    pollution_level
)

st.dataframe(
    latest[
        ["City", "Station", "Date", "PM2.5", "Pollution Level"]
    ],
    width="stretch",
    hide_index=True
)

# =====================================
# 10. DATA FRESHNESS
# =====================================

st.header("🕐 Data Freshness")

today = pd.Timestamp.now(
    tz="Asia/Kolkata"
).tz_localize(None).normalize()

freshness_rows = []

for _, row in latest.iterrows():

    age_days = (today - row["Date"]).days

    freshness_rows.append({
        "Station": row["Station"],
        "Latest Observation": row["Date"].date(),
        "Age (days)": age_days,
        "Status": (
            "Current" if age_days <= 2
            else "Delayed" if age_days <= 7
            else "Outdated"
        )
    })

freshness_df = pd.DataFrame(freshness_rows)

st.dataframe(
    freshness_df,
    width="stretch",
    hide_index=True
)

if (freshness_df["Age (days)"] > 7).any():
    st.warning("Some stations have not reported recently.")
else:
    st.success("All displayed station observations are recent.")

# =====================================
# 11. NEXT-DAY BASELINE FORECAST
# =====================================

st.header("🔮 Next-Day Baseline Forecast")

st.info(
    "This simple estimate carries forward the latest available "
    "reading for each station. It is not a guaranteed forecast."
)

forecast_rows = []

for _, row in latest.iterrows():

    forecast_rows.append({
        "City": row["City"],
        "Station": row["Station"],
        "Latest Observation": row["Date"].date(),
        "Latest PM2.5": row["PM2.5"],
        "Baseline Estimate": row["PM2.5"],
        "Estimated For": (
            row["Date"] + pd.Timedelta(days=1)
        ).date()
    })

forecast_df = pd.DataFrame(forecast_rows)

st.dataframe(
    forecast_df,
    width="stretch",
    hide_index=True
)

# =====================================
# 12. HISTORICAL BACKTEST PERFORMANCE
# =====================================

st.header("📉 Historical Forecast Performance")

st.caption(
    "Average results from our three-fold chronological backtest."
)

performance = pd.DataFrame({
    "Model": [
        "Yesterday Baseline",
        "Original Random Forest",
        "Robust Random Forest"
    ],
    "MAE": [17.63, 23.24, 28.35],
    "RMSE": [55.88, 68.64, 86.49]
})

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        performance,
        x="Model",
        y="MAE",
        color="Model",
        title="MAE (lower is better)"
    )
    st.plotly_chart(fig, width="stretch")

with col2:
    fig = px.bar(
        performance,
        x="Model",
        y="RMSE",
        color="Model",
        title="RMSE (lower is better)"
    )
    st.plotly_chart(fig, width="stretch")

st.dataframe(
    performance,
    width="stretch",
    hide_index=True
)

st.success(
    "Yesterday baseline performed best on both metrics "
    "in our three-fold backtest."
)

# =====================================
# 13. RANDOM FOREST EXPERIMENTAL MODEL
# =====================================

st.header("🤖 Experimental Random Forest Comparison")

model_path = Path("airaware_model_v2.pkl")
features_path = Path("model_features_v2.pkl")

if model_path.exists() and features_path.exists():

    try:
        model = joblib.load(model_path)
        model_features = joblib.load(features_path)

        # Use previous available observations, not exact calendar days.
        rf_data = df.sort_values(["Station", "Date"]).copy()

        grouped = rf_data.groupby("Station")["PM2.5"]

        rf_data["Previous_PM25"] = grouped.shift(1)
        rf_data["Previous_2_Days"] = grouped.shift(2)
        rf_data["Previous_3_Days"] = grouped.shift(3)
        rf_data["Previous_7_Days"] = grouped.shift(7)

        rf_data["Previous_3_Day_Average"] = (
            grouped.transform(
                lambda values: values.shift(1).rolling(3).mean()
            )
        )

        rf_data["Year"] = rf_data["Date"].dt.year
        rf_data["Month"] = rf_data["Date"].dt.month
        rf_data["Day"] = rf_data["Date"].dt.day
        rf_data["DayOfWeek"] = rf_data["Date"].dt.dayofweek

        # Select the latest available observation for each station.
        latest_rf = (
            rf_data.sort_values("Date")
            .groupby("Station")
            .tail(1)
            .copy()
        )

        rf_rows = []
        unavailable_rows = []

        required_columns = [
            "Previous_PM25",
            "Previous_2_Days",
            "Previous_3_Days",
            "Previous_7_Days",
            "Previous_3_Day_Average"
        ]

        for _, row in latest_rf.iterrows():

            station = row["Station"]

            if row[required_columns].isna().any():

                unavailable_rows.append({
                    "Station": station,
                    "Reason": "Insufficient previous observations"
                })
                continue

            features = {
                "Previous_PM25": row["Previous_PM25"],
                "Previous_2_Days": row["Previous_2_Days"],
                "Previous_3_Days": row["Previous_3_Days"],
                "Previous_7_Days": row["Previous_7_Days"],
                "Previous_3_Day_Average": row[
                    "Previous_3_Day_Average"
                ],
                "Year": row["Year"],
                "Month": row["Month"],
                "Day": row["Day"],
                "DayOfWeek": row["DayOfWeek"],
                "City": row["City"],
                "Station": station
            }

            input_df = pd.DataFrame([features])

            input_df = pd.get_dummies(
                input_df,
                columns=["City", "Station"],
                dtype=int
            )

            input_df = input_df.reindex(
                columns=model_features,
                fill_value=0
            )

            prediction = float(model.predict(input_df)[0])

            rf_rows.append({
                "City": row["City"],
                "Station": station,
                "Latest Observation": row["Date"].date(),
                "Baseline Estimate": round(
                    float(row["Previous_PM25"]), 2
                ),
                "Experimental RF Estimate": round(
                    max(0, prediction), 2
                )
            })

        if rf_rows:

            rf_df = pd.DataFrame(rf_rows)

            if selected_city != "All":
                rf_df = rf_df[rf_df["City"] == selected_city]

            if selected_station != "All":
                rf_df = rf_df[
                    rf_df["Station"] == selected_station
                ]

            if not rf_df.empty:

                st.dataframe(
                    rf_df,
                    width="stretch",
                    hide_index=True
                )

                st.caption(
                    "Previous available observations are used as "
                    "historical features. They are not necessarily "
                    "consecutive calendar days. These are experimental "
                    "estimates, not validated next-day forecasts."
                )

            else:
                st.info(
                    "No Random Forest estimates are available "
                    "for the current station selection."
                )

        else:
            st.warning(
                "No station has enough previous observations "
                "for a Random Forest estimate."
            )

        if unavailable_rows:
            st.subheader("Stations Without Predictions")
            st.dataframe(
                pd.DataFrame(unavailable_rows),
                width="stretch",
                hide_index=True
            )

    except Exception as error:
        st.error(f"Random Forest error: {error}")

else:
    st.warning(
        "Saved Random Forest model files not found. "
        "Historical backtest comparisons remain available."
    )

# =====================================
# 14. EXTREME PM2.5 INVESTIGATION
# =====================================

st.header("🚨 Extreme PM2.5 Readings")

st.caption(
    "Extreme readings are preserved in the dataset. "
    "Values above 500 µg/m³ are flagged for investigation, "
    "not automatically classified as invalid."
)

# Use the full dataset for the overall count.
all_extreme = df[df["PM2.5"] > 500].copy()

# Apply current dashboard filters for the detailed view.
extreme = filtered[
    filtered["PM2.5"] > 500
].copy()

# Summary metrics
e1, e2, e3 = st.columns(3)

e1.metric(
    "Total Extreme Observations",
    f"{len(all_extreme):,}"
)

e2.metric(
    "In Current Selection",
    f"{len(extreme):,}"
)

e3.metric(
    "Stations Affected",
    all_extreme["Station"].nunique()
)

# Extreme readings by station
if not all_extreme.empty:

    st.subheader("Extreme Readings by Station")

    station_extreme = (
        all_extreme.groupby("Station")
        .size()
        .reset_index(name="Extreme Observations")
        .sort_values("Extreme Observations", ascending=False)
    )

    fig = px.bar(
        station_extreme,
        x="Station",
        y="Extreme Observations",
        color="Extreme Observations",
        title="Extreme Observations Across Stations"
    )

    st.plotly_chart(fig, width="stretch")

    # Extreme readings by city
    st.subheader("Extreme Readings by City")

    city_extreme = (
        all_extreme.groupby("City")
        .size()
        .reset_index(name="Extreme Observations")
    )

    fig = px.bar(
        city_extreme,
        x="City",
        y="Extreme Observations",
        color="City",
        title="Extreme Observations Across Cities"
    )

    st.plotly_chart(fig, width="stretch")

    # Historical extreme trend
    st.subheader("Historical Extreme Reading Trend")

    trend_extreme = (
        all_extreme.groupby("Date")
        .size()
        .reset_index(name="Number of Extreme Observations")
    )

    fig = px.line(
        trend_extreme,
        x="Date",
        y="Number of Extreme Observations",
        markers=True,
        title="Extreme Observations Over Time"
    )

    st.plotly_chart(fig, width="stretch")

    # Detailed filtered table
    st.subheader("Extreme Reading Details")

    if not extreme.empty:

        extreme = extreme.sort_values(
            "PM2.5", ascending=False
        )

        st.dataframe(
            extreme[
                ["City", "Station", "Date", "PM2.5"]
            ],
            width="stretch",
            hide_index=True
        )

        extreme_csv = extreme.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Selected Extreme Readings",
            data=extreme_csv,
            file_name="airaware_extreme_readings.csv",
            mime="text/csv"
        )

    else:
        st.info(
            "No extreme readings in the currently selected "
            "city, station and date range."
        )

    # Overall extreme data download
    all_extreme_csv = all_extreme.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download All Extreme Readings",
        data=all_extreme_csv,
        file_name="airaware_all_extreme_readings.csv",
        mime="text/csv"
    )

else:
    st.success(
        "No observations above 500 µg/m³ were found in the dataset."
    )

# =====================================
# 15. DOWNLOAD FILTERED DATA
# =====================================

st.header("📥 Download Filtered Data")

csv_data = filtered.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Filtered CSV",
    data=csv_data,
    file_name="airaware_filtered_data.csv",
    mime="text/csv",
    width="stretch"
)

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "AirAware AI 2.0 | Historical Monitoring, "
    "Data Analysis and Experimental Forecasting"
)
