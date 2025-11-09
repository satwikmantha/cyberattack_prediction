import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from modules.visualisation import plot_forecast

def forecast_attacks(weekly_df, model_choice, weeks_ahead):
    """
    Forecast cyber attacks for each cluster using the specified model.

    Parameters:
    - weekly_df: DataFrame with columns 'Cluster', 'Week', 'Attacks'
    - model_choice: 'GradientBoosting' or 'ARIMA'
    - weeks_ahead: Number of weeks to forecast

    Returns:
    - result_df: DataFrame with forecasted values
    - forecast_plots: List of matplotlib figures for each cluster
    """
    forecasts = []
    plots = []

    for cluster in weekly_df['Cluster'].unique():
        cluster_data = weekly_df[weekly_df['Cluster'] == cluster].copy()
        cluster_data = cluster_data.sort_values('Week')
        cluster_data['Week'] = pd.to_datetime(cluster_data['Week'])
        cluster_data.set_index('Week', inplace=True)

        if model_choice == 'GradientBoosting':
            # Prepare features for GradientBoosting
            cluster_data['lag1'] = cluster_data['Attacks'].shift(1)
            cluster_data['lag2'] = cluster_data['Attacks'].shift(2)
            cluster_data.dropna(inplace=True)

            X = cluster_data[['lag1', 'lag2']]
            y = cluster_data['Attacks']

            if len(X) < 5:  # Not enough data
                continue

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            # Forecast future values
            last_values = cluster_data[['lag1', 'lag2']].iloc[-1].values.reshape(1, -1)
            forecast_values = []
            for _ in range(weeks_ahead):
                pred = model.predict(last_values)[0]
                forecast_values.append(pred)
                # Update lags
                last_values = np.array([[last_values[0][1], pred]])

        elif model_choice == 'ARIMA':
            # Fit ARIMA model
            model = ARIMA(cluster_data['Attacks'], order=(5,1,0))
            model_fit = model.fit()

            # Forecast
            forecast_values = model_fit.forecast(steps=weeks_ahead)

        # Create future dates
        last_date = cluster_data.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=weeks_ahead, freq='W')

        # Store forecasts
        for date, val in zip(future_dates, forecast_values):
            forecasts.append({'Cluster': cluster, 'Week': date, 'Forecasted_Attacks': val})

        # Generate plot
        plot = plot_forecast(cluster_data['Attacks'], forecast_values, future_dates, cluster)
        plots.append(plot)

    result_df = pd.DataFrame(forecasts)
    return result_df, plots
