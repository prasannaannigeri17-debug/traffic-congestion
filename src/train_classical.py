"""
Step 3: Track 1 — Baseline & Classical ML Models (Direct Bridge to ml_unit2.pdf)
Features: Date + Time + Weather ONLY (matches live Method A + C inference 1-to-1)

Models:
  0. Hour-of-Week Mode Baseline (sanity check)
  1. Logistic Regression (One-vs-Rest, L2 regularized) — ml_unit2.pdf pp. 11-14, 18
     + Validation sweep across C (= 1/lambda) to demonstrate Bias vs Variance
  2. Polynomial (deg=2) + Logistic Regression (L2) — ml_unit2.pdf pp. 8-9
  3. Linear SVM (LinearSVC) — ml_unit2.pdf pp. 14-16
  4. RBF-Kernel SVM (SVC) — non-linear extension of SVM
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

with open(os.path.join(PROCESSED_DIR, "metadata.json")) as f:
    META = json.load(f)

FEATURES = META["tabular_features"]
CLASS_NAMES = META["class_names"]

train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

X_train, y_train = train_df[FEATURES].values, train_df["congestion_class"].values
X_val, y_val = val_df[FEATURES].values, val_df["congestion_class"].values
X_test, y_test = test_df[FEATURES].values, test_df["congestion_class"].values


def eval_metrics(name, y_tr, p_tr, y_va, p_va, y_te, p_te, train_sec=0.0, extra=None):
    res = {
        "model": name,
        "track": "Track 1 (Date+Time+Weather)",
        "train_acc": round(float(accuracy_score(y_tr, p_tr)), 4),
        "val_acc": round(float(accuracy_score(y_va, p_va)), 4),
        "test_acc": round(float(accuracy_score(y_te, p_te)), 4),
        "train_macro_f1": round(float(f1_score(y_tr, p_tr, average="macro")), 4),
        "val_macro_f1": round(float(f1_score(y_va, p_va, average="macro")), 4),
        "test_macro_f1": round(float(f1_score(y_te, p_te, average="macro")), 4),
        "train_sec": round(float(train_sec), 2),
    }
    if extra:
        res.update(extra)
    print(f"{name:34s} | Train F1={res['train_macro_f1']:.4f} | Val F1={res['val_macro_f1']:.4f} | "
          f"Test Acc={res['test_acc']:.4f} | Test F1={res['test_macro_f1']:.4f} ({train_sec:.1f}s)")
    return res


results = []
preds_test = {}

# ------------------------------------------------------------------
# 0. Sanity Baseline: Hour-of-Week Majority Class (learned on TRAIN)
# ------------------------------------------------------------------
t0 = time.time()
how_mode = (
    train_df.groupby(["dow", "hour"])["congestion_class"]
    .agg(lambda s: s.value_counts().index[0])
    .to_dict()
)
global_mode = int(pd.Series(y_train).mode().iloc[0])

def predict_how(df):
    return np.array([how_mode.get((d, h), global_mode) for d, h in zip(df["dow"], df["hour"])])

p_tr, p_va, p_te = predict_how(train_df), predict_how(val_df), predict_how(test_df)
results.append(eval_metrics("0. Baseline (Hour-of-Week Mode)", y_train, p_tr, y_val, p_va, y_test, p_te, time.time() - t0))
preds_test["baseline_how"] = p_te.tolist()

# ------------------------------------------------------------------
# 1. Logistic Regression (One-vs-Rest, L2) + C (= 1/lambda) Sweep
# ------------------------------------------------------------------
print("\n--- Regularization Sweep: Logistic Regression OvA (C ~ 1/lambda) ---")
c_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
sweep = []
best_c, best_val_f1, best_lr = None, -1.0, None
for c in c_grid:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", OneVsRestClassifier(LogisticRegression(C=c, max_iter=1000, solver="lbfgs"))),
    ])
    pipe.fit(X_train, y_train)
    tr_f1 = f1_score(y_train, pipe.predict(X_train), average="macro")
    va_f1 = f1_score(y_val, pipe.predict(X_val), average="macro")
    tr_ll = log_loss(y_train, pipe.predict_proba(X_train))
    va_ll = log_loss(y_val, pipe.predict_proba(X_val))
    sweep.append({"C": c, "train_f1": tr_f1, "val_f1": va_f1, "train_logloss": tr_ll, "val_logloss": va_ll})
    print(f"  C={c:<7} | train_logloss={tr_ll:.4f} | val_logloss={va_ll:.4f} | train_F1={tr_f1:.4f} | val_F1={va_f1:.4f}")
    if va_f1 > best_val_f1:
        best_val_f1, best_c, best_lr = va_f1, c, pipe

with open(os.path.join(OUTPUTS_DIR, "logreg_reg_sweep.json"), "w") as f:
    json.dump(sweep, f, indent=2)

t0 = time.time()
best_lr.fit(X_train, y_train)
dt = time.time() - t0
p_tr, p_va, p_te = best_lr.predict(X_train), best_lr.predict(X_val), best_lr.predict(X_test)
print()
results.append(eval_metrics(f"1A. Logistic Reg OvA (C={best_c})", y_train, p_tr, y_val, p_va, y_test, p_te, dt))
preds_test["logreg_ova"] = p_te.tolist()
joblib.dump(best_lr, os.path.join(MODELS_DIR, "logreg_ova.joblib"))

# ------------------------------------------------------------------
# 2. Polynomial (deg=2) + Logistic Regression (L2)
#    Directly tests ml_unit2.pdf pp. 8-9: curvy features + L2 reg!
# ------------------------------------------------------------------
poly_core_cols = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "is_holiday", "is_morning_rush", "is_evening_rush",
    "temp_c", "clouds_all", "rain_log1p", "snow_log1p",
]
wx_cols = [f"wx_{c}" for c in META["weather_categories"]]
X_tr_core, X_va_core, X_te_core = train_df[poly_core_cols].values, val_df[poly_core_cols].values, test_df[poly_core_cols].values
X_tr_wx, X_va_wx, X_te_wx = train_df[wx_cols].values, val_df[wx_cols].values, test_df[wx_cols].values

t0 = time.time()
scaler_poly_in = StandardScaler()
poly = PolynomialFeatures(degree=2, include_bias=False)
X_tr_p = np.hstack([poly.fit_transform(scaler_poly_in.fit_transform(X_tr_core)), X_tr_wx])
X_va_p = np.hstack([poly.transform(scaler_poly_in.transform(X_va_core)), X_va_wx])
X_te_p = np.hstack([poly.transform(scaler_poly_in.transform(X_te_core)), X_te_wx])

scaler_poly_out = StandardScaler()
X_tr_ps = scaler_poly_out.fit_transform(X_tr_p)
X_va_ps = scaler_poly_out.transform(X_va_p)
X_te_ps = scaler_poly_out.transform(X_te_p)

best_poly_c, best_poly_f1, best_poly_clf = None, -1.0, None
for c in [0.01, 0.1, 1.0, 10.0]:
    clf = LogisticRegression(C=c, max_iter=1500, solver="lbfgs")
    clf.fit(X_tr_ps, y_train)
    vf1 = f1_score(y_val, clf.predict(X_va_ps), average="macro")
    if vf1 > best_poly_f1:
        best_poly_f1, best_poly_c, best_poly_clf = vf1, c, clf
dt = time.time() - t0
p_tr, p_va, p_te = best_poly_clf.predict(X_tr_ps), best_poly_clf.predict(X_va_ps), best_poly_clf.predict(X_te_ps)
results.append(eval_metrics(f"1B. Poly(deg=2) LogReg (C={best_poly_c})", y_train, p_tr, y_val, p_va, y_test, p_te, dt,
                            extra={"n_features": int(X_tr_ps.shape[1])}))
preds_test["poly_logreg"] = p_te.tolist()

# ------------------------------------------------------------------
# 3. Linear SVM (LinearSVC)
# ------------------------------------------------------------------
t0 = time.time()
lsvm = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LinearSVC(C=0.5, dual="auto", max_iter=3000, random_state=42)),
])
lsvm.fit(X_train, y_train)
dt = time.time() - t0
p_tr, p_va, p_te = lsvm.predict(X_train), lsvm.predict(X_val), lsvm.predict(X_test)
results.append(eval_metrics("1C. Linear SVM (LinearSVC)", y_train, p_tr, y_val, p_va, y_test, p_te, dt))
preds_test["linear_svm"] = p_te.tolist()
joblib.dump(lsvm, os.path.join(MODELS_DIR, "linear_svm.joblib"))

# ------------------------------------------------------------------
# 4. RBF-Kernel SVM (SVC) — non-linear margin classifier
#    Using full 28k rows with cache_size=1024; fast enough on modern CPU
# ------------------------------------------------------------------
t0 = time.time()
rbf_svm = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(C=2.0, kernel="rbf", gamma="scale", cache_size=1024, random_state=42)),
])
rbf_svm.fit(X_train, y_train)
dt = time.time() - t0
p_tr, p_va, p_te = rbf_svm.predict(X_train), rbf_svm.predict(X_val), rbf_svm.predict(X_test)
results.append(eval_metrics("1D. RBF-Kernel SVM (C=2.0)", y_train, p_tr, y_val, p_va, y_test, p_te, dt))
preds_test["rbf_svm"] = p_te.tolist()
joblib.dump(rbf_svm, os.path.join(MODELS_DIR, "rbf_svm.joblib"))

with open(os.path.join(OUTPUTS_DIR, "results_classical.json"), "w") as f:
    json.dump(results, f, indent=2)
with open(os.path.join(OUTPUTS_DIR, "preds_classical_test.json"), "w") as f:
    json.dump(preds_test, f)

print("\nSaved classical results -> outputs/results_classical.json")
