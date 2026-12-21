"""
Step 2: Data Cleaning, Feature Engineering & Chronological Split
Dataset: Metro Interstate Traffic Volume (UCI #492)

Key engineering principles (connected to ml_unit2.pdf):
1. Deduplicate duplicate timestamps (aggregate weather per unique hour).
2. Fix real sensor glitches: temp == 0 K (10 rows), rain_1h > 100 mm (1 row).
3. Fix UCI's holiday quirk: original CSV only tags 00:00 of each holiday;
   propagate holiday flag to ALL hours of that calendar date!
4. Create 4 congestion classes using TRAIN-ONLY quartiles (zero data leakage!):
      0 = Low       (<= Q1)
      1 = Moderate  (Q1, Q2]
      2 = High      (Q2, Q3]
      3 = Severe    (> Q3)
5. Chronological split (NOT random shuffle!):
      70% Train (past) -> 15% Validation (later) -> 15% Test (newest)
6. Gap-aware contiguous sequence builder for Track 2 (LSTM & lag-XGBoost).
"""

import os
import json
import numpy as np
import pandas as pd

RAW_PATH = "data/Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = "data/processed"

CLASS_NAMES = ["Low", "Moderate", "High", "Severe"]

# Simplify weather_main into clean categories matching Open-Meteo WMO mapping
WEATHER_GROUPS = {
    "Clear": "Clear",
    "Clouds": "Clouds",
    "Rain": "Rain",
    "Drizzle": "Rain",
    "Thunderstorm": "Storm",
    "Squall": "Storm",
    "Snow": "Snow",
    "Mist": "Fog_Mist",
    "Fog": "Fog_Mist",
    "Haze": "Fog_Mist",
    "Smoke": "Fog_Mist",
}

WEATHER_SEVERITY = {
    "Clear": 0,
    "Clouds": 1,
    "Fog_Mist": 2,
    "Rain": 3,
    "Snow": 4,
    "Storm": 5,
}

WEATHER_CATEGORIES = ["Clear", "Clouds", "Fog_Mist", "Rain", "Snow", "Storm"]


def load_and_clean(raw_path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    df["date_time"] = pd.to_datetime(df["date_time"])

    # 1. Fix sensor glitches
    df.loc[df["temp"] <= 0, "temp"] = np.nan
    df.loc[df["rain_1h"] > 100, "rain_1h"] = np.nan
    df["temp_c"] = df["temp"] - 273.15

    # 2. Map detailed weather_main -> clean 6-group weather_group (matches Open-Meteo)
    df["weather_group"] = df["weather_main"].map(WEATHER_GROUPS).fillna("Clouds")
    df["w_sev"] = df["weather_group"].map(WEATHER_SEVERITY)

    # 3. Extract full-day holiday dates BEFORE deduplication
    holiday_dates = set(
        df.loc[df["holiday"].notna() & (df["holiday"] != "None"), "date_time"].dt.date
    )

    # 4. Aggregate duplicate timestamps (one clean row per unique hour)
    #    Keep worst weather severity reported in that hour, max rain/snow, mean temp/clouds
    df = df.sort_values(["date_time", "w_sev"], ascending=[True, False])
    agg = df.groupby("date_time", as_index=False).agg(
        traffic_volume=("traffic_volume", "first"),
        temp_c=("temp_c", "mean"),
        rain_1h=("rain_1h", "max"),
        snow_1h=("snow_1h", "max"),
        clouds_all=("clouds_all", "mean"),
        weather_group=("weather_group", "first"),
    )

    agg = agg.sort_values("date_time").reset_index(drop=True)

    # Fill the few NaNs created by sensor glitches using time interpolation / ffill
    agg["temp_c"] = agg["temp_c"].interpolate(method="linear").bfill().ffill()
    agg["rain_1h"] = agg["rain_1h"].fillna(0.0)
    agg["snow_1h"] = agg["snow_1h"].fillna(0.0)
    agg["clouds_all"] = agg["clouds_all"].clip(0, 100)

    # 5. Full-day holiday flag (fixes UCI 00:00-only quirk!)
    agg["is_holiday"] = agg["date_time"].dt.date.isin(holiday_dates).astype(int)

    # Flag whether this hour is contiguous (+1h from previous row) for sequence modeling
    agg["is_contiguous"] = (agg["date_time"].diff() == pd.Timedelta(hours=1)).astype(int)

    return agg


def add_calendar_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ONLY features available from Date + Time + Weather (Track 1 / Live App)."""
    out = df.copy()
    dt = out["date_time"]

    hour = dt.dt.hour
    dow = dt.dt.dayofweek
    month = dt.dt.month

    out["hour"] = hour
    out["dow"] = dow
    out["month"] = month
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_morning_rush"] = ((dow < 5) & hour.isin([6, 7, 8, 9])).astype(int)
    out["is_evening_rush"] = ((dow < 5) & hour.isin([15, 16, 17, 18])).astype(int)

    # Cyclic sin/cos encodings so 23:00 and 00:00 are numerically neighbors!
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)

    # Weather features (log1p dampens heavy rain skewness)
    out["rain_log1p"] = np.log1p(out["rain_1h"].clip(lower=0))
    out["snow_log1p"] = np.log1p(out["snow_1h"].clip(lower=0))
    out["is_rain"] = (out["rain_1h"] > 0).astype(int)
    out["is_snow"] = (out["snow_1h"] > 0).astype(int)

    # One-hot encode weather_group with fixed category list (safe for live inference!)
    for cat in WEATHER_CATEGORIES:
        out[f"wx_{cat}"] = (out["weather_group"] == cat).astype(int)

    # Notice: NO raw 'year' feature (prevents broken extrapolation in 2026+)
    return out


TABULAR_FEATURES = [
    "hour", "dow", "month",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "is_holiday", "is_morning_rush", "is_evening_rush",
    "temp_c", "clouds_all", "rain_log1p", "snow_log1p", "is_rain", "is_snow",
] + [f"wx_{c}" for c in WEATHER_CATEGORIES]


def build_and_save():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    clean_df = load_and_clean()
    feat_df = add_calendar_weather_features(clean_df)

    # Chronological 70% / 15% / 15% split (NEVER random shuffle for time series!)
    n = len(feat_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = feat_df.iloc[:train_end].copy()
    val_df = feat_df.iloc[train_end:val_end].copy()
    test_df = feat_df.iloc[val_end:].copy()

    # Define 4 congestion tiers using TRAIN-ONLY quartiles (zero leakage!)
    q25, q50, q75 = train_df["traffic_volume"].quantile([0.25, 0.50, 0.75]).values
    cutoffs = [float(q25), float(q50), float(q75)]

    def to_class(vol_series: pd.Series) -> pd.Series:
        return pd.Series(
            np.digitize(vol_series.values, bins=cutoffs, right=True),
            index=vol_series.index,
            dtype=int,
        )

    for split_df in (train_df, val_df, test_df):
        split_df["congestion_class"] = to_class(split_df["traffic_volume"])

    # Also save full cleaned dataframe with class labels for Track 2 contiguous sequence builder
    feat_df["congestion_class"] = to_class(feat_df["traffic_volume"])
    feat_df["split"] = "train"
    feat_df.iloc[train_end:val_end, feat_df.columns.get_loc("split")] = "val"
    feat_df.iloc[val_end:, feat_df.columns.get_loc("split")] = "test"

    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    feat_df.to_csv(os.path.join(PROCESSED_DIR, "full_clean.csv"), index=False)

    # Save seasonal weather averages (month, hour) from TRAIN ONLY for far-future fallback (Method A!)
    seasonal_wx = (
        train_df.groupby(["month", "hour"], as_index=False)
        .agg(
            temp_c=("temp_c", "mean"),
            clouds_all=("clouds_all", "mean"),
            rain_1h=("rain_1h", "mean"),
            snow_1h=("snow_1h", "mean"),
            weather_group=("weather_group", lambda s: s.mode().iloc[0]),
        )
    )
    seasonal_wx.to_csv(os.path.join(PROCESSED_DIR, "seasonal_weather_fallback.csv"), index=False)

    # Save metadata JSON for reproducible inference & reporting
    meta = {
        "class_names": CLASS_NAMES,
        "quartile_cutoffs_train_only": {
            "Q1_Low_max": cutoffs[0],
            "Q2_Moderate_max": cutoffs[1],
            "Q3_High_max": cutoffs[2],
        },
        "tabular_features": TABULAR_FEATURES,
        "weather_categories": WEATHER_CATEGORIES,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "start": str(train_df["date_time"].min()),
                "end": str(train_df["date_time"].max()),
                "class_counts": train_df["congestion_class"].value_counts().sort_index().to_dict(),
            },
            "val": {
                "rows": int(len(val_df)),
                "start": str(val_df["date_time"].min()),
                "end": str(val_df["date_time"].max()),
                "class_counts": val_df["congestion_class"].value_counts().sort_index().to_dict(),
            },
            "test": {
                "rows": int(len(test_df)),
                "start": str(test_df["date_time"].min()),
                "end": str(test_df["date_time"].max()),
                "class_counts": test_df["congestion_class"].value_counts().sort_index().to_dict(),
            },
        },
        "holiday_hours_fixed": int(feat_df["is_holiday"].sum()),
    }
    with open(os.path.join(PROCESSED_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("=== DATA PREP & CHRONOLOGICAL SPLIT COMPLETE ===")
    print(f"Total clean unique hourly rows: {len(feat_df)}")
    print(f"Full-day holiday hours (fixed from 53 ->): {meta['holiday_hours_fixed']}")
    print(f"Train-only tier cutoffs (veh/hr): Low <= {cutoffs[0]:.0f} | "
          f"Moderate <= {cutoffs[1]:.0f} | High <= {cutoffs[2]:.0f} | Severe > {cutoffs[2]:.0f}")
    for name, info in meta["splits"].items():
        print(f"  {name.upper():5s}: {info['rows']:5d} rows | {info['start']} -> {info['end']} | classes={info['class_counts']}")
    print(f"Tabular features ({len(TABULAR_FEATURES)}): {TABULAR_FEATURES}")


if __name__ == "__main__":
    build_and_save()
