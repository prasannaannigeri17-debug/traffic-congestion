"""
Step 1: Data Audit & Exploratory Data Analysis (EDA)
Dataset: Metro Interstate Traffic Volume (UCI ML Repository #492)
Corridor: I-94 Westbound, ATR Station 301 (Minneapolis - St. Paul, MN)

Purpose:
- Verify this dataset is REAL (contrast against the synthetic Bangalore CSV)
- Catch data anomalies BEFORE modeling (duplicates, 0 K temp glitches, rain outlier, time gaps)
- Generate clear EDA plots saved to outputs/
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

DATA_PATH = "data/Metro_Interstate_Traffic_Volume.csv"
df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("METRO INTERSTATE TRAFFIC VOLUME — REAL-DATA AUDIT")
print("=" * 65)
print("Raw shape:", df.shape)
print("Columns:", list(df.columns))
print("\nMissing values (pandas NaN):\n", df.isna().sum().to_dict())
print("Exact duplicate rows:", df.duplicated().sum())

df["date_time"] = pd.to_datetime(df["date_time"])
print("Date range:", df["date_time"].min(), "->", df["date_time"].max())
print("Unique timestamps:", df["date_time"].nunique(), f"(out of {len(df)} rows)")
print("Duplicate timestamps:", df["date_time"].duplicated().sum())

# --- Anomaly Checks ---
print("\n--- DATA ANOMALIES CAUGHT ---")
print("temp == 0.0 K (sensor glitch):", (df["temp"] == 0).sum())
print("temp min/max (non-zero, K):",
      round(df.loc[df["temp"] > 0, "temp"].min(), 2), "/", round(df["temp"].max(), 2))
print("rain_1h > 100 mm (extreme outlier):", (df["rain_1h"] > 100).sum(),
      "-> max =", df["rain_1h"].max())
print("snow_1h max (mm):", df["snow_1h"].max())
print("clouds_all range:", df["clouds_all"].min(), "to", df["clouds_all"].max())
print("traffic_volume min/max:", df["traffic_volume"].min(), "/", df["traffic_volume"].max())

# Check duplicate-timestamp cause (same hour, multiple weather_description tags)
dup_sample = df[df["date_time"].duplicated(keep=False)].sort_values("date_time").head(6)
print("\nSample duplicate timestamps (multiple weather reports per hour):")
print(dup_sample[["date_time", "weather_main", "weather_description", "traffic_volume"]].to_string(index=False))

# Check missing hours gap in raw timeline
diffs = df.sort_values("date_time")["date_time"].drop_duplicates().diff().dropna()
print("\nLargest time gaps in raw data:")
print(diffs.sort_values(ascending=False).head(5).to_string())

# --- Quick Clean for Honest EDA Signals ---
eda = df.copy()
eda.loc[eda["temp"] == 0, "temp"] = np.nan
eda.loc[eda["rain_1h"] > 100, "rain_1h"] = np.nan
# Keep one row per timestamp for unbiased hourly stats
eda = eda.drop_duplicates(subset=["date_time"], keep="first").sort_values("date_time")
eda["temp_c"] = eda["temp"] - 273.15
eda["hour"] = eda["date_time"].dt.hour
eda["dow"] = eda["date_time"].dt.dayofweek
eda["month"] = eda["date_time"].dt.month
eda["is_weekend"] = (eda["dow"] >= 5).astype(int)
eda["is_holiday"] = (eda["holiday"].notna() & (eda["holiday"] != "None")).astype(int)

print("\n--- CLEANED HOURLY REALITY CHECKS ---")
print("Unique clean hourly rows:", len(eda))
print("\nMean volume by Weekday vs Weekend:")
print(eda.groupby("is_weekend")["traffic_volume"].agg(["count", "mean", "std"]).round(1).to_string())

print("\nMean volume by Holiday vs Regular day:")
print(eda.groupby("is_holiday")["traffic_volume"].agg(["count", "mean", "std"]).round(1).to_string())

print("\nMean volume by Weather Main (top types):")
w_stats = eda.groupby("weather_main")["traffic_volume"].agg(["count", "mean", "std"]).sort_values("mean", ascending=False)
print(w_stats.round(1).to_string())

print("\nMean volume by Hour (selected hours showing bimodal rush hour):")
print(eda.groupby("hour")["traffic_volume"].mean().round(0).to_dict())

print("\nTraffic volume quartiles (full data preview — final cutoffs MUST come from TRAIN split only!):")
print(eda["traffic_volume"].quantile([0.0, 0.25, 0.50, 0.75, 1.0]).round(1).to_dict())

print("\nHoliday values (non-None):")
print(eda.loc[eda["holiday"].notna() & (eda["holiday"] != "None"), "holiday"].value_counts().to_dict())

print("\nWeather_main value counts:")
print(eda["weather_main"].value_counts().to_dict())

# Also check post-2015 continuous segment (since 2014-2015 had a major gap)
after_gap = eda[eda["date_time"] >= "2015-07-01"]
print(f"\nRows from 2015-07-01 to end: {len(after_gap)} ({after_gap['date_time'].min()} -> {after_gap['date_time'].max()})")
print("Largest gap inside 2015-07-01+ segment:", after_gap["date_time"].diff().max())

# --- Plot 1: Hourly Rush Hour Profile (Weekday vs Weekend) ---
fig, ax = plt.subplots(figsize=(9, 4.8))
for label, grp, color in [
    ("Weekday (Mon-Fri)", eda[eda["is_weekend"] == 0], "#1f77b4"),
    ("Weekend (Sat-Sun)", eda[eda["is_weekend"] == 1], "#ff7f0e"),
]:
    hourly = grp.groupby("hour")["traffic_volume"].agg(["mean", "std"])
    ax.plot(hourly.index, hourly["mean"], marker="o", linewidth=2.3, color=color, label=label)
    ax.fill_between(hourly.index, hourly["mean"] - 0.5 * hourly["std"],
                    hourly["mean"] + 0.5 * hourly["std"], color=color, alpha=0.14)
ax.set_title("I-94 Westbound: Hourly Traffic Volume (Weekday vs Weekend)", fontweight="bold")
ax.set_xlabel("Hour of Day (0-23)")
ax.set_ylabel("Traffic Volume (vehicles / hour)")
ax.set_xticks(range(0, 24, 2))
ax.legend()
plt.tight_layout()
plt.savefig("outputs/eda_hourly_weekday_weekend.png", dpi=150)
plt.close()

# --- Plot 2: Weather & Holiday Impact ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
top_weather = w_stats[w_stats["count"] >= 200].sort_values("mean")
axes[0].barh(top_weather.index, top_weather["mean"], color=sns.color_palette("Blues_d", len(top_weather)))
axes[0].set_title("Avg Traffic Volume by Weather (n >= 200)", fontweight="bold")
axes[0].set_xlabel("Mean Traffic Volume (vehicles / hour)")

# Compare clear vs rain/snow during daytime rush hours (7-19) so weather isn't confounded by night hours
day = eda[(eda["hour"] >= 7) & (eda["hour"] <= 19)].copy()
day["cond"] = np.where(day["snow_1h"] > 0, "Snowing",
              np.where(day["rain_1h"] > 0, "Raining",
              np.where(day["holiday"].notna() & (day["holiday"] != "None"), "Holiday", "Clear / Dry")))
cond_order = ["Clear / Dry", "Raining", "Snowing", "Holiday"]
cond_means = day.groupby("cond")["traffic_volume"].mean().reindex(cond_order)
axes[1].bar(cond_means.index, cond_means.values, color=["#2ca02c", "#1f77b4", "#7f7f7f", "#d62728"])
axes[1].set_title("Daytime (7AM-7PM) Avg Volume: Weather vs Holiday", fontweight="bold")
axes[1].set_ylabel("Mean Traffic Volume (vehicles / hour)")
for i, v in enumerate(cond_means.values):
    axes[1].text(i, v + 80, f"{v:.0f}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/eda_weather_holiday_impact.png", dpi=150)
plt.close()

# --- Plot 3: Volume Distribution + Quartile Congestion Tiers ---
q25, q50, q75 = eda["traffic_volume"].quantile([0.25, 0.50, 0.75])
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.hist(eda["traffic_volume"], bins=45, color="#4c78a8", alpha=0.82, edgecolor="white")
for q, lbl, col in [(q25, f"Q1={q25:.0f}", "#2ca02c"), (q50, f"Q2={q50:.0f}", "#ff7f0e"), (q75, f"Q3={q75:.0f}", "#d62728")]:
    ax.axvline(q, color=col, linestyle="--", linewidth=2, label=lbl)
ax.set_title("Traffic Volume Distribution (Preview of 4 Congestion Tiers)", fontweight="bold")
ax.set_xlabel("Traffic Volume (vehicles / hour)")
ax.set_ylabel("Number of Hours")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/eda_traffic_distribution_tiers.png", dpi=150)
plt.close()

print("\nSaved EDA plots to outputs/")
