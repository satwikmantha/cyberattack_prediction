import pandas as pd
from sklearn.cluster import MiniBatchKMeans
import numpy as np

def cluster_locations(df, n_clusters):
    df = df.copy()

    lat_col = "Latitude"
    lon_col = "Longitude"

    coords = df[[lat_col, lon_col]].values

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(coords)
    df["Cluster"] = labels

    centroids = kmeans.cluster_centers_
    return df, centroids

