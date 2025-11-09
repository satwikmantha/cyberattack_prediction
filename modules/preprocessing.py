import pandas as pd

def prepare_weekly_data(df):
    df = df.copy()

    # ✅ 1. Auto-detect timestamp column
    timestamp_candidates = [
        c for c in df.columns
        if "time" in c.lower() or "date" in c.lower()
    ]

    if len(timestamp_candidates) == 0:
        raise ValueError(
            "❌ No timestamp column found. Available columns: "
            + str(df.columns.tolist())
        )

    ts_col = timestamp_candidates[0]   # pick the first match

    # ✅ 2. Convert timestamp column
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col])

    # ✅ 3. Create weekly time period column
    df["Week"] = df[ts_col].dt.to_period("W").apply(lambda r: r.start_time)

    # ✅ 4. Add attacks column (if no attack count)
    if "Attacks" not in df.columns:
        df["Attacks"] = 1

    # ✅ 5. Aggregate weekly attack count per cluster
    weekly_df = (
        df.groupby(["Cluster", "Week"])["Attacks"]
        .sum()
        .reset_index()
        .sort_values(["Cluster", "Week"])
    )

    return weekly_df
