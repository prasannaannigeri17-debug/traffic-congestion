"""
Shared weather (Method A + C) and inference helper for the Streamlit app.

Corridor: I-94 Westbound, ATR Station 301 (Minneapolis - St. Paul, MN)
Coords:   44.9537 N, -93.0900 W  (America/Chicago local time)
"""

from datetime import date, datetime, timedelta
import json
import os
import numpy as np
import pandas as pd
import requests

CORRIDOR_NAME = "I-94 Westbound (ATR 301)"
CORRIDOR_CITY = "Minneapolis–St. Paul, MN, USA"
CORRIDOR_LAT = 44.9537
CORRIDOR_LON = -93.0900
CORRIDOR_TZ = "America/Chicago"

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"

CLASS_COLORS = {
    "Low": "#16a34a",
    "Moderate": "#eab308",
    "High": "#f97316",
    "Severe": "#dc2626",
}


def load_metadata() -> dict:
    with open(os.path.join(PROCESSED_DIR, "metadata.json"), "r") as f:
        return json.load(f)


def load_seasonal_fallback() -> pd.DataFrame:
    return pd.read_csv(os.path.join(PROCESSED_DIR, "seasonal_weather_fallback.csv"))


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return the nth (1-based) occurrence of weekday (0=Mon..6=Sun) in month."""
    d = date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return d + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in month."""
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def get_us_mn_holiday_name(d: date) -> str | None:
    """Match the 11 holidays represented in UCI Metro Interstate Traffic Volume."""
    y = d.year
    holidays = {
        date(y, 1, 1): "New Years Day",
        _nth_weekday_of_month(y, 1, 0, 3): "Martin Luther King Jr Day",
        _nth_weekday_of_month(y, 2, 0, 3): "Washingtons Birthday",
        _last_weekday_of_month(y, 5, 0): "Memorial Day",
        date(y, 7, 4): "Independence Day",
        _nth_weekday_of_month(y, 9, 0, 1): "Labor Day",
        _nth_weekday_of_month(y, 10, 0, 2): "Columbus Day",
        date(y, 11, 11): "Veterans Day",
        _nth_weekday_of_month(y, 11, 3, 4): "Thanksgiving Day",
        date(y, 12, 25): "Christmas Day",
    }
    if d in holidays:
        return holidays[d]
    # Minnesota State Fair runs 12 days ending on Labor Day (UCI tags opening day / key day)
    labor_day = _nth_weekday_of_month(y, 9, 0, 1)
    if labor_day - timedelta(days=11) <= d < labor_day:
        return "State Fair"
    return None


def wmo_code_to_group(code: int | float | None) -> str:
    """Map Open-Meteo WMO weather_code -> the 6 training weather groups."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Clouds"
    c = int(code)
    if c == 0:
        return "Clear"
    if c in (1, 2, 3):
        return "Clouds"
    if c in (45, 48):
        return "Fog_Mist"
    if c in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82):
        return "Rain"
    if c in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if c in (95, 96, 99):
        return "Storm"
    return "Clouds"


def get_seasonal_day_weather(d: date, seasonal_df: pd.DataFrame) -> dict[int, dict]:
    """Return 24-hour seasonal average weather dict keyed by hour (0..23)."""
    sub = seasonal_df[seasonal_df["month"] == d.month].sort_values("hour")
    out = {}
    for _, row in sub.iterrows():
        h = int(row["hour"])
        out[h] = {
            "temp_c": round(float(row["temp_c"]), 1),
            "clouds_all": round(float(row["clouds_all"]), 0),
            "rain_1h": round(float(row["rain_1h"]), 2),
            "snow_1h": round(float(row["snow_1h"]), 2),
            "weather_group": str(row["weather_group"]),
        }
    return out


def fetch_day_weather_open_meteo(
    target_date: date,
    seasonal_df: pd.DataFrame,
    today: date | None = None,
) -> tuple[dict[int, dict], str, str]:
    """
    Method A: Fetch 24 hourly weather records for target_date at I-94 (Minneapolis-St. Paul).

    Returns:
      (hourly_weather_dict, source_label, detail_note)
      where source_label is one of:
        "Live forecast (Open-Meteo)"
        "Historical archive (Open-Meteo)"
        "Seasonal fallback (train avg)"
    """
    if today is None:
        today = date.today()

    days_diff = (target_date - today).days
    date_str = target_date.isoformat()

    # Decide which Open-Meteo endpoint matches target_date
    if -1 <= days_diff <= 15:
        url = "https://api.open-meteo.com/v1/forecast"
        source_label = "Live forecast (Open-Meteo)"
        detail = f"Hourly forecast for {CORRIDOR_CITY} on {date_str}."
    elif days_diff < -1 and target_date.year >= 1940:
        url = "https://archive-api.open-meteo.com/v1/archive"
        source_label = "Historical archive (Open-Meteo)"
        detail = f"Actual archived hourly weather for {CORRIDOR_CITY} on {date_str}."
    else:
        return (
            get_seasonal_day_weather(target_date, seasonal_df),
            "Seasonal fallback (train avg)",
            f"Date {date_str} is beyond the 16-day forecast horizon, so training-set "
            f"averages for month {target_date.month} are used. Use What-if mode to test rain or snow.",
        )

    params = {
        "latitude": CORRIDOR_LAT,
        "longitude": CORRIDOR_LON,
        "hourly": "temperature_2m,rain,snowfall,cloud_cover,weather_code",
        "start_date": date_str,
        "end_date": date_str,
        "timezone": CORRIDOR_TZ,
    }
    try:
        resp = requests.get(url, params=params, timeout=6)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        if len(times) < 24:
            raise ValueError("Incomplete hourly weather response")

        out = {}
        for i, t_str in enumerate(times[:24]):
            h = int(t_str.split("T")[1].split(":")[0])
            temp = hourly["temperature_2m"][i]
            rain = hourly["rain"][i]
            snow_cm = hourly["snowfall"][i]
            clouds = hourly["cloud_cover"][i]
            wcode = hourly["weather_code"][i]
            # Open-Meteo reports snowfall in cm/h; UCI snow_1h is ~mm liquid eq. (max 0.51 in dataset).
            # Rough 10:1 snow-to-liquid ratio keeps units aligned (1 cm snow ≈ 1 mm liquid, clipped to training scale).
            snow_mm_eq = min(float(snow_cm or 0.0), 1.0)
            out[h] = {
                "temp_c": round(float(temp if temp is not None else 10.0), 1),
                "clouds_all": round(float(clouds if clouds is not None else 50.0), 0),
                "rain_1h": round(float(rain if rain is not None else 0.0), 2),
                "snow_1h": round(snow_mm_eq, 2),
                "weather_group": wmo_code_to_group(wcode),
            }
        return out, source_label, detail
    except Exception as exc:
        return (
            get_seasonal_day_weather(target_date, seasonal_df),
            "Seasonal fallback (train avg)",
            f"Open-Meteo unavailable ({type(exc).__name__}); using training-set seasonal "
            f"averages for month {target_date.month}. Use What-if mode to test scenarios.",
        )


def build_feature_row(
    target_date: date,
    hour: int,
    weather: dict,
    feature_names: list[str],
    weather_categories: list[str],
) -> np.ndarray:
    """Build the exact 1x25 float32 feature array expected by Track 1 models."""
    dow = target_date.weekday()  # 0=Mon .. 6=Sun (matches pandas dt.dayofweek)
    month = target_date.month
    is_weekend = int(dow >= 5)
    is_holiday = int(get_us_mn_holiday_name(target_date) is not None)
    is_morning_rush = int((dow < 5) and (hour in (6, 7, 8, 9)))
    is_evening_rush = int((dow < 5) and (hour in (15, 16, 17, 18)))

    rain_1h = max(float(weather.get("rain_1h", 0.0)), 0.0)
    snow_1h = max(float(weather.get("snow_1h", 0.0)), 0.0)
    wg = str(weather.get("weather_group", "Clear"))

    feat_map = {
        "hour": hour,
        "dow": dow,
        "month": month,
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "dow_sin": np.sin(2 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0),
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "is_morning_rush": is_morning_rush,
        "is_evening_rush": is_evening_rush,
        "temp_c": float(weather.get("temp_c", 10.0)),
        "clouds_all": float(np.clip(weather.get("clouds_all", 0.0), 0.0, 100.0)),
        "rain_log1p": np.log1p(rain_1h),
        "snow_log1p": np.log1p(snow_1h),
        "is_rain": int(rain_1h > 0),
        "is_snow": int(snow_1h > 0),
    }
    for cat in weather_categories:
        feat_map[f"wx_{cat}"] = int(wg == cat)

    return np.array([[feat_map[k] for k in feature_names]], dtype=np.float32)


def predict_hour(model, X_row: np.ndarray, class_names: list[str]) -> tuple[str, np.ndarray]:
    """Return (predicted_label, probability_vector)."""
    probs = model.predict_proba(X_row)[0]
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], probs


def predict_24h_profile(
    model,
    target_date: date,
    day_weather: dict[int, dict],
    feature_names: list[str],
    weather_categories: list[str],
    class_names: list[str],
) -> pd.DataFrame:
    """Predict congestion probabilities for all 24 hours of target_date."""
    rows = []
    for h in range(24):
        w = day_weather[h]
        X = build_feature_row(target_date, h, w, feature_names, weather_categories)
        label, probs = predict_hour(model, X, class_names)
        expected_tier = float(np.dot(probs, np.arange(len(class_names))))
        rows.append({
            "hour": h,
            "hour_label": f"{h:02d}:00",
            "predicted": label,
            "expected_tier": expected_tier,
            "confidence": float(np.max(probs)),
            "p_Low": float(probs[0]),
            "p_Moderate": float(probs[1]),
            "p_High": float(probs[2]),
            "p_Severe": float(probs[3]),
            "temp_c": w["temp_c"],
            "weather_group": w["weather_group"],
        })
    return pd.DataFrame(rows)


def get_scenario_comparison(
    model,
    target_date: date,
    hour: int,
    current_weather: dict,
    feature_names: list[str],
    weather_categories: list[str],
    class_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Method C helper: compare predicted congestion across weather scenarios.

    Returns:
      summary_df: simple 5-column evaluator-friendly table
      long_df:    tidy probability data for a 100%-stacked horizontal bar chart
    """
    clear_wx = {"temp_c": 20.0, "clouds_all": 5.0, "rain_1h": 0.0, "snow_1h": 0.0, "weather_group": "Clear"}
    scenarios = [
        (f"Your what-if ({current_weather['weather_group']}, {current_weather['temp_c']:.0f}°C)", current_weather, False),
        ("Clear & dry (20°C)", clear_wx, True),
        ("Heavy rain (15 mm/h, 12°C)", {"temp_c": 12.0, "clouds_all": 95.0, "rain_1h": 15.0, "snow_1h": 0.0, "weather_group": "Rain"}, False),
        ("Snowstorm (-6°C)", {"temp_c": -6.0, "clouds_all": 100.0, "rain_1h": 0.0, "snow_1h": 0.5, "weather_group": "Snow"}, False),
    ]

    # Compute Clear & dry baseline first so every row has an easy plain-English takeaway
    X_clear = build_feature_row(target_date, hour, clear_wx, feature_names, weather_categories)
    clear_label, clear_probs = predict_hour(model, X_clear, class_names)
    clear_heavy_risk = float(clear_probs[2] + clear_probs[3]) * 100.0

    summary_rows = []
    long_rows = []
    for name, w, is_baseline in scenarios:
        X = build_feature_row(target_date, hour, w, feature_names, weather_categories)
        label, probs = predict_hour(model, X, class_names)
        heavy_risk = float(probs[2] + probs[3]) * 100.0
        risk_diff = heavy_risk - clear_heavy_risk

        if is_baseline:
            takeaway = "Baseline for comparison"
        elif label != clear_label:
            takeaway = f"Tier changes: {clear_label} → {label}"
        elif abs(risk_diff) < 2.0:
            takeaway = "Almost same as clear weather"
        elif risk_diff > 0:
            takeaway = f"High/Severe chance +{risk_diff:.0f}%"
        else:
            takeaway = f"High/Severe chance {risk_diff:.0f}%"

        summary_rows.append({
            "Weather scenario": name,
            "Predicted level": label,
            "Confidence": f"{np.max(probs)*100:.0f}%",
            "High / Severe chance": round(heavy_risk, 1),
            "Compared to clear weather": takeaway,
        })
        for idx, cname in enumerate(class_names):
            long_rows.append({
                "Scenario": name,
                "Tier": cname,
                "Order": idx,
                "Probability": round(float(probs[idx]) * 100.0, 1),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(long_rows)
