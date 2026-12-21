# Traffic Congestion Prediction (Course Project)

4-class traffic congestion classification (**Low / Moderate / High / Severe**) built on the real **UCI Metro Interstate Traffic Volume (#492)** dataset — **I-94 Westbound, ATR Station 301 (Minneapolis–St. Paul, MN)**.

## Quick start

```bash
git clone https://github.com/prasannaannigeri17-debug/traffic-congestion.git
cd traffic-congestion
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tested with **Python 3.12** (pre-trained models in `models/` are included so the dashboard runs immediately after install).

### Reproduce the full ML pipeline

```bash
python src/audit_eda.py
python src/data_prep.py
python src/train_classical.py
python src/train_advanced.py
python src/evaluate_and_plot.py
```

## Project structure

- `app.py` — Interactive Streamlit dashboard (`Date + Time`, **Method A** Open-Meteo auto-weather with archive & seasonal fallback, **Method C** manual what-if override, live scenario comparison, evaluation plots, theory bridge)
- `src/weather_and_predict.py` — Open-Meteo weather client, US/MN holiday detector, feature builder, inference helpers
- `src/audit_eda.py` — Real-data audit & EDA plots
- `src/data_prep.py` — Cleaning (deduplication, `0 K` glitch fix, `9831.3 mm` rain outlier fix, full-day holiday fix), cyclic/weather features, chronological 70/15/15 split, train-only quartile classes
- `src/train_classical.py` — Hour-of-Week baseline, Logistic Regression OvA (+ regularization sweep), Polynomial (deg=2) Logistic Regression, Linear SVM, RBF SVM
- `src/train_advanced.py` — Random Forest, XGBoost, LightGBM, PyTorch MLP (Track 1) + Persistence, Lag-XGBoost, gap-aware PyTorch LSTM (Track 2)
- `src/evaluate_and_plot.py` — Comparison tables, classification reports, confusion matrices, bias–variance curves, feature importances, error analysis
- `models/` — Saved trained models & scalers
- `outputs/` — Summary CSVs, metrics JSONs, EDA & diagnostic PNGs

## Key results (chronological test set)

- **Track 1 (`Date + Time + Weather` only):**
  - Baseline (Hour-of-Week Mode): `0.8801` Macro-F1
  - Logistic Reg OvA (`C=10`): `0.7995` Macro-F1 (classic High Bias)
  - Poly (deg=2) LogReg (`C=10`): `0.8754` Macro-F1 (+7.6% over linear)
  - Linear SVM: `0.7854` · RBF SVM: `0.8710`
  - Random Forest: `0.8939` · LightGBM: `0.8966` · PyTorch MLP: `0.8871`
  - **XGBoost (winner):** **`0.9000` Macro-F1** (`89.9%` accuracy, zero extreme `Low ↔ Severe` errors)
- **Track 2 (`1-hour-ahead` with 24 contiguous hours of prior traffic):**
  - Persistence (`t-1 → t`): `0.7212` Macro-F1
  - **PyTorch LSTM (2-layer):** `0.9138` Macro-F1 (+19.3% over persistence)
  - **Lag-XGBoost (winner):** **`0.9282` Macro-F1** (`92.7%` accuracy)

## Honest scope & limitations

- Trained on a **single real highway corridor (I-94 Westbound)**. Deploying to another city/road requires retraining on local corridor data to avoid domain shift.
- Historical actual weather serves as a proxy for short-term 1-hour forecasts during training; unexpected rainstorms/snowstorms or accidents introduce irreducible prediction error.
