import streamlit as st
import pandas as pd
import numpy as np
from modules.clustering import cluster_locations
from modules.preprocessing import prepare_weekly_data
from modules.forecasting import forecast_attacks
from modules.visualisation import plot_clusters, plot_weekly_trend, plot_forecast

st.set_page_config(page_title="Geo-Temporal Cyber Attack Prediction System", layout="wide")

st.title("🌍🔐 Geo-Temporal Cyber Attack Prediction System")
st.markdown("""
This system integrates **geographical (latitude & longitude)** and **temporal (weekly timestamps)** data  
to cluster attack-prone regions and predict future cyber-attacks.
""")

# -----------------------------
# Step 1 — Upload dataset
# -----------------------------
st.header("📁 Upload Cyber Attack Dataset")
file = st.file_uploader("Upload CSV containing Latitude, Longitude, Timestamp, Attack Type", type=["csv"])

if file:
    df = pd.read_csv('first_5000_records_with_timestamps.csv')
    st.success("✅ File uploaded successfully!")
    st.write("### 📄 Sample Data")
    st.dataframe(df.head())

    # -----------------------------------
    # Step 2 — Cluster locations
    # -----------------------------------
    st.header("📍 Step 1 — Location Clustering")

    n_clusters = st.slider("Select Number of Clusters", 3, 25, 10)
    df_clustered, centroids = cluster_locations(df, n_clusters)

    st.write("### ✅ Clustered Data Preview")
    st.dataframe(df_clustered.head())

    st.write("### 🗺️ Location Cluster Map")
    st.pyplot(plot_clusters(df_clustered, centroids))

    # -----------------------------------
    # Step 3 — Weekly aggregation
    # -----------------------------------
    st.header("📅 Step 2 — Weekly Attack Aggregation")

    weekly_df = prepare_weekly_data(df_clustered)

    st.write("### ✅ Weekly Aggregated Data")
    st.dataframe(weekly_df.head())

    st.write("### 📈 Weekly Attack Trend (All Clusters)")
    st.pyplot(plot_weekly_trend(weekly_df))

    # -----------------------------------
    # Step 4 — Time-Series Forecasting
    # -----------------------------------
    st.header("📊 Step 3 — Forecast Cyber Attacks")

    model_choice = st.selectbox("Choose forecasting model", 
                                ["GradientBoosting", "ARIMA"])

    weeks_ahead = st.slider("Predict weeks ahead", 1, 12, 4)

    result_df, forecast_plots = forecast_attacks(weekly_df, model_choice, weeks_ahead)

    st.write("### ✅ Forecasted Results")
    st.dataframe(result_df)

    st.write("### 🔮 Forecast Plots")
    for p in forecast_plots:
        st.pyplot(p)

    # -----------------------------------
    # Step 5 — Download
    # -----------------------------------
    st.download_button(
        label="⬇️ Download Forecast Results",
        data=result_df.to_csv(index=False),
        file_name="cyber_attack_forecast.csv",
        mime="text/csv"
    )
