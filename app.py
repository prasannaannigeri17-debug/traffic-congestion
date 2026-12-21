"""
Interactive Traffic Congestion Classifier — Streamlit Web App
Corridor: I-94 Westbound, ATR Station 301 (Minneapolis–St. Paul, MN)
Weather:  Method A (Open-Meteo live forecast / archive / seasonal fallback)
        + Method C (optional manual "What-if" weather override)
"""

from datetime import date, timedelta
import os
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

from src.weather_and_predict import (
    CORRIDOR_NAME,
    CORRIDOR_CITY,
    CORRIDOR_LAT,
    CORRIDOR_LON,
    CLASS_COLORS,
    MODELS_DIR,
    OUTPUTS_DIR,
    load_metadata,
    load_seasonal_fallback,
    get_us_mn_holiday_name,
    fetch_day_weather_open_meteo,
    build_feature_row,
    predict_hour,
    predict_24h_profile,
    get_scenario_comparison,
)

# ------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Traffic congestion predictor",
    page_icon=":material/traffic:",
    layout="wide",
)

# ------------------------------------------------------------------
# Cached loaders
# ------------------------------------------------------------------
@st.cache_data
def get_meta():
    return load_metadata()


@st.cache_data
def get_seasonal_df():
    return load_seasonal_fallback()


@st.cache_data
def get_comparison_df():
    return pd.read_csv(os.path.join(OUTPUTS_DIR, "model_comparison_summary.csv"))


@st.cache_data
def get_feature_importance_df():
    return pd.read_csv(os.path.join(OUTPUTS_DIR, "xgb_t1_feature_importance.csv"))


MODEL_FILES = {
    "XGBoost (winner · 0.900 F1)": "xgboost_track1.joblib",
    "LightGBM (0.897 F1)": "lightgbm_track1.joblib",
    "Random Forest (0.894 F1)": "random_forest.joblib",
    "Logistic Reg OvA (Unit 2 · 0.800 F1)": "logreg_ova.joblib",
}


@st.cache_resource
def load_model(filename: str):
    return joblib.load(os.path.join(MODELS_DIR, filename))


@st.cache_data(ttl="15m", max_entries=64)
def cached_fetch_weather(target_date_iso: str):
    d = date.fromisoformat(target_date_iso)
    return fetch_day_weather_open_meteo(d, get_seasonal_df())


meta = get_meta()
class_names = meta["class_names"]
feature_names = meta["tabular_features"]
weather_categories = meta["weather_categories"]
cutoffs = meta["quartile_cutoffs_train_only"]

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title(":material/traffic: Traffic congestion predictor")
st.caption(
    f"4-class congestion forecasting for **{CORRIDOR_NAME}, {CORRIDOR_CITY}** "
    f"({CORRIDOR_LAT:.4f}° N, {abs(CORRIDOR_LON):.4f}° W) · "
    "Built on UCI Metro Interstate Traffic Volume (40,575 real hourly rows)"
)

# ------------------------------------------------------------------
# Sidebar — Simple User Inputs (Date + Time + Method A / C Weather)
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Prediction inputs")

    with st.container(border=True):
        st.markdown(f"**:material/location_on: Fixed corridor**\n\n{CORRIDOR_NAME}")
        st.caption(
            f"{CORRIDOR_CITY}. Scoped honestly to this real sensor corridor "
            "(avoids invalid domain shift to other cities)."
        )

    selected_date = st.date_input(
        "Date",
        value=date.today(),
        min_value=date(2012, 10, 2),
        max_value=date.today() + timedelta(days=365),
        help="Today to +15 days uses live Open-Meteo forecast; past dates use archive; farther dates use seasonal averages.",
    )
    selected_hour = st.slider(
        "Hour of day (local CT)",
        min_value=0,
        max_value=23,
        value=8,
        format="%d:00",
    )

    model_label = st.selectbox(
        "Model",
        options=list(MODEL_FILES.keys()),
        index=0,
        help="Compare the winning XGBoost model against Logistic Regression OvA from your Unit 2 notes.",
    )

    st.subheader("Weather mode")
    wx_mode = st.segmented_control(
        "Weather input mode",
        options=["Auto (Method A)", "What-if (Method C)"],
        default="Auto (Method A)",
        label_visibility="collapsed",
    )
    if wx_mode is None:
        wx_mode = "Auto (Method A)"

    # Fetch Method A weather so both modes have sensible defaults
    day_weather, wx_source_label, wx_detail = cached_fetch_weather(selected_date.isoformat())
    auto_wx = day_weather[selected_hour]

    if wx_mode == "What-if (Method C)":
        st.caption("Override auto-fetched weather to test how the model reacts.")
        ov_group = st.selectbox(
            "Weather condition",
            options=weather_categories,
            index=weather_categories.index(auto_wx["weather_group"])
            if auto_wx["weather_group"] in weather_categories else 0,
        )
        ov_temp = st.slider("Temperature (°C)", -30.0, 40.0, float(auto_wx["temp_c"]), step=0.5)
        ov_clouds = st.slider("Cloud cover (%)", 0, 100, int(round(auto_wx["clouds_all"])), step=5)
        ov_rain = st.slider("Rain (mm/h)", 0.0, 30.0, float(min(auto_wx["rain_1h"], 30.0)), step=0.5)
        ov_snow = st.slider("Snow (mm/h eq.)", 0.0, 1.0, float(min(auto_wx["snow_1h"], 1.0)), step=0.05)

        active_wx = {
            "temp_c": ov_temp,
            "clouds_all": float(ov_clouds),
            "rain_1h": ov_rain,
            "snow_1h": ov_snow,
            "weather_group": ov_group,
        }
        active_source = "Manual what-if override (Method C)"
        active_detail = "User-specified weather applied to the selected hour."
        # Apply override only to the selected hour in the 24h outlook
        profile_weather = dict(day_weather)
        profile_weather[selected_hour] = active_wx
    else:
        active_wx = auto_wx
        active_source = wx_source_label
        active_detail = wx_detail
        profile_weather = day_weather

# ------------------------------------------------------------------
# Run inference (fast!)
# ------------------------------------------------------------------
model = load_model(MODEL_FILES[model_label])
X_row = build_feature_row(selected_date, selected_hour, active_wx, feature_names, weather_categories)
pred_label, probs = predict_hour(model, X_row, class_names)
confidence = float(np.max(probs))
holiday_name = get_us_mn_holiday_name(selected_date)
day_type = f"Holiday ({holiday_name})" if holiday_name else ("Weekend" if selected_date.weekday() >= 5 else "Weekday")

badge_color_map = {"Low": "green", "Moderate": "yellow", "High": "orange", "Severe": "red"}
tier_volume_hint = {
    "Low": f"≤ {cutoffs['Q1_Low_max']:.0f} veh/h",
    "Moderate": f"{cutoffs['Q1_Low_max']:.0f}–{cutoffs['Q2_Moderate_max']:.0f} veh/h",
    "High": f"{cutoffs['Q2_Moderate_max']:.0f}–{cutoffs['Q3_High_max']:.0f} veh/h",
    "Severe": f"> {cutoffs['Q3_High_max']:.0f} veh/h",
}

# ------------------------------------------------------------------
# Main tabs
# ------------------------------------------------------------------
tab_predict, tab_eval, tab_notes = st.tabs([
    ":material/traffic: Predict congestion",
    ":material/analytics: Model evaluation",
    ":material/school: Data & theory notes",
])

# ==================================================================
# TAB 1: PREDICT CONGESTION
# ==================================================================
with tab_predict:
    # KPI row (responsive horizontal container)
    with st.container(horizontal=True):
        st.metric(
            "Predicted congestion",
            pred_label,
            delta=tier_volume_hint[pred_label],
            delta_color="off",
            border=True,
        )
        st.metric(
            "Model confidence",
            f"{confidence * 100:.1f}%",
            delta=model_label.split(" (")[0],
            delta_color="off",
            border=True,
        )
        st.metric(
            "Day type",
            day_type if len(day_type) <= 18 else "US/MN holiday",
            delta=f"{selected_date.strftime('%a, %d %b %Y')} · {selected_hour:02d}:00",
            delta_color="off",
            border=True,
        )
        st.metric(
            "Weather used",
            f"{active_wx['weather_group']} · {active_wx['temp_c']:.1f}°C",
            delta=f"Rain {active_wx['rain_1h']:.1f} mm · Snow {active_wx['snow_1h']:.2f}",
            delta_color="off",
            border=True,
        )

    # Status badges row
    with st.container(horizontal=True):
        st.badge(
            f"Tier: {pred_label}",
            icon=":material/traffic:",
            color=badge_color_map[pred_label],
        )
        st.badge(
            active_source,
            icon=":material/cloud:" if "Method A" in wx_mode else ":material/tune:",
            color="blue" if "Open-Meteo" in active_source else ("violet" if "Manual" in active_source else "gray"),
        )
        if holiday_name:
            st.badge(holiday_name, icon=":material/celebration:", color="orange")

    st.caption(active_detail)

    # Two-column charts row: Class Probabilities + 24-hour Outlook
    col_prob, col_day = st.columns([1.0, 1.55])

    with col_prob:
        with st.container(border=True):
            st.subheader("Class probabilities")
            prob_df = pd.DataFrame({
                "Tier": class_names,
                "Probability": probs * 100.0,
                "Order": range(len(class_names)),
            })
            prob_chart = (
                alt.Chart(prob_df)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
                    y=alt.Y("Tier:N", sort=class_names, title=None),
                    color=alt.Color(
                        "Tier:N",
                        scale=alt.Scale(
                            domain=class_names,
                            range=[CLASS_COLORS[c] for c in class_names],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Tier:N"),
                        alt.Tooltip("Probability:Q", format=".1f", title="Probability (%)"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(prob_chart, width="stretch")

    with col_day:
        with st.container(border=True):
            st.subheader(f"24-hour outlook ({selected_date.strftime('%a, %d %b %Y')})")
            prof_df = predict_24h_profile(
                model, selected_date, profile_weather,
                feature_names, weather_categories, class_names,
            )
            base_line = (
                alt.Chart(prof_df)
                .mark_line(point=True, strokeWidth=2.5, color="#2563eb")
                .encode(
                    x=alt.X("hour:Q", scale=alt.Scale(domain=[0, 23]),
                            axis=alt.Axis(values=list(range(0, 24, 2)), title="Hour of day")),
                    y=alt.Y(
                        "expected_tier:Q",
                        scale=alt.Scale(domain=[0, 3]),
                        axis=alt.Axis(
                            values=[0, 1, 2, 3],
                            labelExpr="datum.value == 0 ? 'Low' : datum.value == 1 ? 'Moderate' : datum.value == 2 ? 'High' : 'Severe'",
                            title="Expected congestion level",
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("hour_label:N", title="Hour"),
                        alt.Tooltip("predicted:N", title="Predicted"),
                        alt.Tooltip("confidence:Q", format=".1%", title="Confidence"),
                        alt.Tooltip("weather_group:N", title="Weather"),
                        alt.Tooltip("temp_c:Q", format=".1f", title="Temp (°C)"),
                    ],
                )
            )
            selected_rule = (
                alt.Chart(pd.DataFrame({"hour": [selected_hour]}))
                .mark_rule(color="#dc2626", strokeDash=[5, 4], strokeWidth=2)
                .encode(x="hour:Q")
            )
            st.altair_chart((base_line + selected_rule).properties(height=250), width="stretch")

    # Scenario comparison card — shown ONLY when What-if (Method C) is selected
    if wx_mode == "What-if (Method C)":
        with st.container(border=True):
            st.subheader(":material/compare_arrows: Weather what-if comparison")
            st.caption(
                f"Same date & time ({selected_date.strftime('%a, %d %b')} · {selected_hour:02d}:00) "
                "tested under different weather conditions. Green = Low · Yellow = Moderate · Orange = High · Red = Severe."
            )
            scen_summary_df, scen_long_df = get_scenario_comparison(
                model, selected_date, selected_hour, active_wx,
                feature_names, weather_categories, class_names,
            )
            scenario_order = list(scen_summary_df["Weather scenario"])
            stacked_chart = (
                alt.Chart(scen_long_df)
                .mark_bar(cornerRadius=2)
                .encode(
                    x=alt.X("Probability:Q", stack="normalize", axis=alt.Axis(format="%", title="Chance of each congestion level")),
                    y=alt.Y("Scenario:N", sort=scenario_order, title=None),
                    color=alt.Color(
                        "Tier:N",
                        sort=class_names,
                        scale=alt.Scale(
                            domain=class_names,
                            range=[CLASS_COLORS[c] for c in class_names],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    order=alt.Order("Order:Q", sort="ascending"),
                    tooltip=[
                        alt.Tooltip("Scenario:N"),
                        alt.Tooltip("Tier:N", title="Level"),
                        alt.Tooltip("Probability:Q", format=".1f", title="Chance (%)"),
                    ],
                )
                .properties(height=185)
            )
            st.altair_chart(stacked_chart, width="stretch")

            st.dataframe(
                scen_summary_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "High / Severe chance": st.column_config.ProgressColumn(
                        "High / Severe risk",
                        min_value=0,
                        max_value=100,
                        format="%.0f%%",
                        help="Combined probability of High or Severe congestion.",
                    ),
                },
            )

# ==================================================================
# TAB 2: MODEL EVALUATION
# ==================================================================
with tab_eval:
    comp_df = get_comparison_df()

    with st.container(horizontal=True):
        st.metric("Track 1 winner (XGBoost)", "0.900 F1", delta="vs 0.880 baseline", border=True)
        st.metric("Unit 2 linear (LogReg OvA)", "0.800 F1", delta="High bias", delta_color="inverse", border=True)
        st.metric("Track 2 winner (Lag-XGBoost)", "0.928 F1", delta="vs 0.721 persistence", border=True)
        st.metric("Track 2 neural (PyTorch LSTM)", "0.914 F1", delta="+19.3% vs persistence", border=True)

    with st.container(border=True):
        st.subheader("Chronological test set comparison (all 12 models)")
        st.caption(
            "Track 1 uses Date + Time + Weather only (exact inputs available in this app). "
            "Track 2 adds 24 contiguous hours of prior traffic history for 1-hour-ahead forecasting."
        )
        chart_df = comp_df.copy()
        bar = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("test_macro_f1:Q", scale=alt.Scale(domain=[0.65, 0.96]), title="Test Macro-F1"),
                y=alt.Y("model:N", sort="-x", title=None),
                color=alt.Color("track:N", title="Track"),
                tooltip=[
                    "model", "track",
                    alt.Tooltip("train_macro_f1:Q", format=".4f", title="Train F1"),
                    alt.Tooltip("val_macro_f1:Q", format=".4f", title="Val F1"),
                    alt.Tooltip("test_macro_f1:Q", format=".4f", title="Test F1"),
                    alt.Tooltip("test_acc:Q", format=".4f", title="Test Acc"),
                    alt.Tooltip("train_sec:Q", format=".2f", title="Train (s)"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(bar, width="stretch")

        st.dataframe(comp_df, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Confusion matrices")
            st.image(os.path.join(OUTPUTS_DIR, "eval_confusion_matrices.png"), width="stretch")
        with st.container(border=True):
            st.subheader("Top feature importances (XGBoost)")
            st.image(os.path.join(OUTPUTS_DIR, "eval_feature_importance.png"), width="stretch")
    with c2:
        with st.container(border=True):
            st.subheader("Bias–variance & training curves")
            st.image(os.path.join(OUTPUTS_DIR, "eval_bias_variance_curves.png"), width="stretch")
        with st.container(border=True):
            st.subheader("Error analysis by hour & weather")
            st.image(os.path.join(OUTPUTS_DIR, "eval_error_by_hour.png"), width="stretch")

# ==================================================================
# TAB 3: DATA & THEORY NOTES (Plain-English, lecturer-friendly)
# ==================================================================
with tab_notes:
    with st.container(border=True):
        st.subheader("Why this project is built the way it is")
        st.markdown(
            "Instead of jumping straight to a complex model, we built this project step by step — "
            "starting with a simple rule, testing the exact algorithms taught in class, and only moving "
            "to stronger models when the results proved we needed them.\n\n"
            "Every hour is grouped into **4 easy-to-read congestion levels** — **Low**, **Moderate**, "
            "**High**, and **Severe** — using real 24/7 highway sensor records from **I-94 Westbound (2012–2018)**."
        )

    with st.container(border=True):
        st.subheader("How classroom theory connects to real code")
        st.caption("Every concept we learned in ML Unit 2 is tested directly on real traffic data below.")
        bridge_df = pd.DataFrame([
            (
                "Logistic Regression & Log-Loss",
                "We taught a straight-line model to predict the 4 traffic levels and measured its probability errors.",
                "Scored 80.0% F1 — too simple because traffic rises twice a day (morning & evening rush).",
            ),
            (
                "Polynomial Features (curved boundaries)",
                "We gave the linear model curved time-and-weather combinations so it could bend around rush hours.",
                "Macro-F1 jumped from 80.0% to 87.5% (+7.6% gain from one idea in our notes!).",
            ),
            (
                "Feature Scaling (normalization)",
                "We put temperature, cloud cover, rain, and time on the same scale — learned only from training data.",
                "Helped Logistic Regression, SVM, MLP, and LSTM learn smoothly without cheating.",
            ),
            (
                "One-vs-All & Support Vector Machines",
                "We compared a straight-line SVM against a curved (RBF) SVM to separate the 4 congestion tiers.",
                "Straight-line SVM scored 78.5%, while curved SVM jumped to 87.1%.",
            ),
            (
                "Overfitting, Underfitting & Regularization",
                "We tuned the penalty strength (C ≈ 1/λ) on a separate validation set and plotted train vs. validation error.",
                "Too strong a penalty underfit (0.688 loss); the right balance settled cleanly at 0.551 loss.",
            ),
            (
                "Train / Validation / Test split",
                "We split by time (not randomly): 70% past data to learn, 15% later data to tune, 15% newest data for the final exam.",
                "Tests true future prediction — the model never peeks at tomorrow to predict today.",
            ),
            (
                "Confusion Matrix & F1 Score",
                "Instead of relying on accuracy alone, we checked Precision, Recall, and F1 for every congestion level.",
                "Our best model (XGBoost, 90.0% F1) made zero extreme Low-vs-Severe mistakes across 6,087 test hours.",
            ),
        ], columns=["Topic from class", "What we did in plain English", "What it showed us"])
        st.dataframe(bridge_df, hide_index=True, width="stretch")

    c_clean, c_honest = st.columns(2)
    with c_clean:
        with st.container(border=True):
            st.subheader("How we cleaned the data")
            st.markdown(
                "Before training anything, we checked the raw file for mistakes — and caught **4 real problems**:\n"
                "- **Repeated hours removed:** Combined 7,629 duplicate weather reports into one clean row per hour (`48,204 → 40,575` hours).\n"
                "- **Broken sensor readings fixed:** Removed 10 impossible `0 K` (-273 °C) temperatures and 1 fake `9,831 mm` rain spike.\n"
                "- **Holiday bug fixed:** The raw dataset only marked midnight (`00:00`) as a holiday. We fixed it so the **whole day** counts as a holiday (`53 → 1,203` hours).\n"
                "- **Missing months respected:** Excluded a 307-day gap (2014–2015) so our LSTM only learns from real back-to-back hours."
            )
    with c_honest:
        with st.container(border=True):
            st.subheader("Honest scope & limitations")
            st.markdown(
                "- **Real data over fake data:** We first tested a popular Bangalore Kaggle CSV, spotted synthetic formulas and unrealistic road rankings, and switched to real government sensor data.\n"
                "- **One highway corridor:** This model is trained honestly on **I-94 Westbound (Minneapolis–St. Paul)** — it does not pretend to predict other cities without local data.\n"
                "- **Weather forecast reality:** During training we used past actual weather as a stand-in for short-term forecasts. Sudden unpredicted storms or accidents still cause normal real-world error.\n"
                "- **Fair model comparison:** Track 1 models only see *Date, Time, and Weather*. Track 2 models (including **LSTM**) also see the past 24 hours of traffic — kept separate so the comparison stays fair."
            )

    ec1, ec2, ec3 = st.columns(3)
    with ec1:
        with st.container(border=True):
            st.markdown("**When do rush hours happen?**")
            st.image(os.path.join(OUTPUTS_DIR, "eda_hourly_weekday_weekend.png"), width="stretch")
            st.caption("Weekdays peak twice (7 AM & 4 PM), while weekends rise gently in the afternoon — that curve explains why straight lines underfit.")
    with ec2:
        with st.container(border=True):
            st.markdown("**How do weather & holidays change traffic?**")
            st.image(os.path.join(OUTPUTS_DIR, "eda_weather_holiday_impact.png"), width="stretch")
            st.caption("Holidays drop daytime traffic sharply, and bad weather shifts road volume compared to clear dry days.")
    with ec3:
        with st.container(border=True):
            st.markdown("**How are the 4 congestion tiers defined?**")
            st.image(os.path.join(OUTPUTS_DIR, "eda_traffic_distribution_tiers.png"), width="stretch")
            st.caption("Cutoffs split training traffic into 4 balanced tiers (Low, Moderate, High, Severe) using training data only — chart previews the overall volume spread.")
