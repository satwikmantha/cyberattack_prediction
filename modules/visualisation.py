import matplotlib.pyplot as plt

def plot_clusters(df, centroids):
    fig, ax = plt.subplots(figsize=(6,5))
    ax.scatter(df["Longitude"], df["Latitude"], c=df["Cluster"], cmap="tab10")
    ax.scatter(centroids[:,1], centroids[:,0], c="red", marker="X", s=200)
    ax.set_title("Geographical Clustering of Cyber Attacks")
    return fig

def plot_weekly_trend(weekly_df):
    fig, ax = plt.subplots(figsize=(7,4))
    for c in weekly_df["Cluster"].unique():
        tmp = weekly_df[weekly_df["Cluster"] == c]
        ax.plot(tmp["Week"], tmp["Attacks"], label=f"Cluster {c}")
    ax.legend()
    ax.set_title("Weekly Attack Trends")
    return fig

def plot_forecast(series, forecast, fut_idx, cluster_id):
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(series.index, series.values, label="Actual")
    ax.plot(fut_idx, forecast, label="Forecast", linestyle="--")
    ax.set_title(f"Cluster {cluster_id} Forecast")
    ax.legend()
    return fig
