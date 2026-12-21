"""
Step 5: Model Evaluation, Comparison Tables & Viva-Ready Diagnostic Plots

Generates:
  - outputs/model_comparison_summary.csv (all Track 1 + Track 2 models side by side)
  - outputs/eval_model_comparison.png (bar chart of Test Macro-F1 across both tracks)
  - outputs/eval_confusion_matrices.png (Track 1 best vs Track 2 best + Logistic OvA)
  - outputs/eval_bias_variance_curves.png (LogReg C sweep + XGBoost/MLP/LSTM loss curves!)
  - outputs/eval_feature_importance.png (top XGBoost features driving congestion)
  - outputs/eval_error_by_hour.png (where the best Track 1 model makes errors — real error analysis!)
  - Prints full classification reports (Precision, Recall, F1 — ml_unit2.pdf p. 20!)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score

sns.set_theme(style="whitegrid", font_scale=1.0)
PROCESSED_DIR = "data/processed"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

with open(os.path.join(PROCESSED_DIR, "metadata.json")) as f:
    META = json.load(f)
CLASS_NAMES = META["class_names"]

test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
y_test_t1 = test_df["congestion_class"].values

with open(os.path.join(OUTPUTS_DIR, "results_classical.json")) as f:
    res_c = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "results_advanced_t1.json")) as f:
    res_a = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "results_track2.json")) as f:
    res_t2 = json.load(f)

with open(os.path.join(OUTPUTS_DIR, "preds_classical_test.json")) as f:
    preds_c = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "preds_advanced_t1_test.json")) as f:
    preds_a = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "preds_track2_test.json")) as f:
    t2_bundle = json.load(f)
y_test_t2 = np.array(t2_bundle["y_test"])
preds_t2 = t2_bundle["preds"]

all_res = pd.DataFrame(res_c + res_a + res_t2)
all_res.to_csv(os.path.join(OUTPUTS_DIR, "model_comparison_summary.csv"), index=False)

print("=" * 95)
print("FINAL MODEL COMPARISON SUMMARY (Chronological Test Set)")
print("=" * 95)
print(all_res[["track", "model", "train_macro_f1", "val_macro_f1", "test_acc", "test_macro_f1", "train_sec"]].to_string(index=False))

# Identify best Track 1 & Track 2 models by VAL Macro-F1 (proper model selection!)
t1_df = pd.DataFrame(res_c + res_a)
best_t1_row = t1_df.loc[t1_df["val_macro_f1"].idxmax()]
t2_df = pd.DataFrame(res_t2)
best_t2_row = t2_df.loc[t2_df["val_macro_f1"].idxmax()]

print("\n>>> Selected Best Track 1 Model (by VAL Macro-F1):", best_t1_row["model"],
      f"| Test Macro-F1 = {best_t1_row['test_macro_f1']:.4f}")
print(">>> Selected Best Track 2 Model (by VAL Macro-F1):", best_t2_row["model"],
      f"| Test Macro-F1 = {best_t2_row['test_macro_f1']:.4f}")

# Map model display name -> prediction key
t1_pred_map = {
    "0. Baseline": preds_c["baseline_how"],
    "1A. Logistic": preds_c["logreg_ova"],
    "1B. Poly": preds_c["poly_logreg"],
    "1C. Linear SVM": preds_c["linear_svm"],
    "1D. RBF-Kernel": preds_c["rbf_svm"],
    "2A. Random Forest": preds_a["random_forest"],
    "2B. XGBoost": preds_a["xgboost"],
    "2C. LightGBM": preds_a["lightgbm"],
    "3A. PyTorch MLP": preds_a["mlp"],
}

def find_t1_pred(name):
    for prefix, arr in t1_pred_map.items():
        if name.startswith(prefix):
            return np.array(arr)
    raise KeyError(name)

best_t1_pred = find_t1_pred(best_t1_row["model"])
logreg_pred = np.array(preds_c["logreg_ova"])

t2_pred_map = {
    "T2-0.": preds_t2["persistence"],
    "T2-1.": preds_t2["lag_xgboost"],
    "T2-2.": preds_t2["lstm"],
}
def find_t2_pred(name):
    for prefix, arr in t2_pred_map.items():
        if name.startswith(prefix):
            return np.array(arr)
    raise KeyError(name)
best_t2_pred = find_t2_pred(best_t2_row["model"])

print("\n--- Classification Report: Track 1 Logistic Regression OvA (ml_unit2.pdf p. 20) ---")
print(classification_report(y_test_t1, logreg_pred, target_names=CLASS_NAMES, digits=3))

print(f"--- Classification Report: Track 1 Winner ({best_t1_row['model']}) ---")
print(classification_report(y_test_t1, best_t1_pred, target_names=CLASS_NAMES, digits=3))

print(f"--- Classification Report: Track 2 Winner ({best_t2_row['model']}) ---")
print(classification_report(y_test_t2, best_t2_pred, target_names=CLASS_NAMES, digits=3))

# --- Plot 1: Overall Test Macro-F1 Comparison ---
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [2.2, 1.1]})
t1_plot = t1_df.sort_values("test_macro_f1")
colors_t1 = ["#999999" if "Baseline" in m else ("#4c78a8" if m.startswith("1") else ("#e45756" if "PyTorch" in m else "#54a24b"))
             for m in t1_plot["model"]]
axes[0].barh(t1_plot["model"], t1_plot["test_macro_f1"], color=colors_t1)
axes[0].set_title("Track 1: Date + Time + Weather ONLY\n(Test Macro-F1, exact live-app inputs)", fontweight="bold")
axes[0].set_xlabel("Test Macro-F1 Score")
axes[0].set_xlim(0.5, 0.92)
for i, v in enumerate(t1_plot["test_macro_f1"]):
    axes[0].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

t2_plot = t2_df.sort_values("test_macro_f1")
colors_t2 = ["#999999" if "Persistence" in m else ("#54a24b" if "XGBoost" in m else "#e45756")
             for m in t2_plot["model"]]
axes[1].barh(t2_plot["model"], t2_plot["test_macro_f1"], color=colors_t2)
axes[1].set_title("Track 2: +24h Traffic History\n(1-Hour-Ahead Forecasting)", fontweight="bold")
axes[1].set_xlabel("Test Macro-F1 Score")
axes[1].set_xlim(0.5, 0.96)
for i, v in enumerate(t2_plot["test_macro_f1"]):
    axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "eval_model_comparison.png"), dpi=150)
plt.close()

# --- Plot 2: Confusion Matrices (Row-normalized % + counts) ---
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
cm_specs = [
    (y_test_t1, logreg_pred, "Track 1: Logistic OvA\n(ml_unit2.pdf Bridge)"),
    (y_test_t1, best_t1_pred, f"Track 1 Best:\n{best_t1_row['model']}"),
    (y_test_t2, best_t2_pred, f"Track 2 Best:\n{best_t2_row['model']}"),
]
for ax, (yt, yp, title) in zip(axes, cm_specs):
    cm = confusion_matrix(yt, yp)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels = np.array([[f"{cm[i,j]}\n({cm_pct[i,j]:.0f}%)" for j in range(len(CLASS_NAMES))] for i in range(len(CLASS_NAMES))])
    sns.heatmap(cm_pct, annot=labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, vmin=0, vmax=100)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "eval_confusion_matrices.png"), dpi=150)
plt.close()

# --- Plot 3: Bias-Variance & Learning Curves ---
with open(os.path.join(OUTPUTS_DIR, "logreg_reg_sweep.json")) as f:
    lr_sweep = pd.DataFrame(json.load(f))
with open(os.path.join(OUTPUTS_DIR, "xgb_t1_curve.json")) as f:
    xgb_curve = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "mlp_t1_curve.json")) as f:
    mlp_curve = json.load(f)
with open(os.path.join(OUTPUTS_DIR, "lstm_t2_curve.json")) as f:
    lstm_curve = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
axes[0, 0].semilogx(lr_sweep["C"], lr_sweep["train_logloss"], "o-", label="Train Log-Loss (J_train)")
axes[0, 0].semilogx(lr_sweep["C"], lr_sweep["val_logloss"], "s-", label="Val Log-Loss (J_cv)")
axes[0, 0].set_title("Logistic OvA: Regularization Sweep (C ≈ 1/λ)", fontweight="bold")
axes[0, 0].set_xlabel("C (left = strong λ, right = weak λ)")
axes[0, 0].set_ylabel("Log-Loss")
axes[0, 0].legend()

axes[0, 1].plot(xgb_curve["train_mlogloss"], label="Train mlogloss")
axes[0, 1].plot(xgb_curve["val_mlogloss"], label="Val mlogloss")
axes[0, 1].axvline(xgb_curve["best_iteration"], color="red", linestyle="--", label=f"Best iter={xgb_curve['best_iteration']}")
axes[0, 1].set_title("Track 1 XGBoost: Early Stopping Curve", fontweight="bold")
axes[0, 1].set_xlabel("Boosting Round")
axes[0, 1].set_ylabel("Multi-class Log-Loss")
axes[0, 1].legend()

axes[1, 0].plot(range(1, len(mlp_curve["train_loss"]) + 1), mlp_curve["train_loss"], label="Train Cross-Entropy")
axes[1, 0].plot(range(1, len(mlp_curve["val_loss"]) + 1), mlp_curve["val_loss"], label="Val Cross-Entropy")
axes[1, 0].set_title("Track 1 PyTorch MLP: Epoch Loss Curve", fontweight="bold")
axes[1, 0].set_xlabel("Epoch")
axes[1, 0].set_ylabel("Cross-Entropy Loss")
axes[1, 0].legend()

axes[1, 1].plot(range(1, len(lstm_curve["train_loss"]) + 1), lstm_curve["train_loss"], label="Train Cross-Entropy")
axes[1, 1].plot(range(1, len(lstm_curve["val_loss"]) + 1), lstm_curve["val_loss"], label="Val Cross-Entropy")
axes[1, 1].set_title("Track 2 PyTorch LSTM: Epoch Loss Curve", fontweight="bold")
axes[1, 1].set_xlabel("Epoch")
axes[1, 1].set_ylabel("Cross-Entropy Loss")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "eval_bias_variance_curves.png"), dpi=150)
plt.close()

# --- Plot 4: XGBoost Feature Importance ---
imp_df = pd.read_csv(os.path.join(OUTPUTS_DIR, "xgb_t1_feature_importance.csv")).head(15).sort_values("importance")
fig, ax = plt.subplots(figsize=(8.8, 5.2))
ax.barh(imp_df["feature"], imp_df["importance"], color="#4c78a8")
ax.set_title("Track 1 XGBoost: Top 15 Feature Importances (Gain)", fontweight="bold")
ax.set_xlabel("Relative Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "eval_feature_importance.png"), dpi=150)
plt.close()

# --- Plot 5: Error Analysis by Hour & Weather (Track 1 Winner) ---
err_df = test_df.copy()
err_df["pred"] = best_t1_pred
err_df["correct"] = (err_df["pred"] == err_df["congestion_class"]).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
hr_acc = err_df.groupby("hour")["correct"].mean() * 100
axes[0].bar(hr_acc.index, hr_acc.values, color="#4c78a8")
axes[0].axhline(err_df["correct"].mean() * 100, color="red", linestyle="--", label=f"Overall={err_df['correct'].mean()*100:.1f}%")
axes[0].set_title(f"Test Accuracy by Hour ({best_t1_row['model']})", fontweight="bold")
axes[0].set_xlabel("Hour of Day (0-23)")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(40, 102)
axes[0].legend()

wx_acc = err_df.groupby("weather_group")["correct"].agg(["count", "mean"])
wx_acc = wx_acc[wx_acc["count"] >= 30].sort_values("mean")
axes[1].barh(wx_acc.index, wx_acc["mean"] * 100, color="#54a24b")
axes[1].set_title("Test Accuracy by Weather Group (n >= 30)", fontweight="bold")
axes[1].set_xlabel("Accuracy (%)")
axes[1].set_xlim(40, 102)
for i, (idx, row) in enumerate(wx_acc.iterrows()):
    axes[1].text(row["mean"] * 100 + 0.8, i, f"{row['mean']*100:.1f}% (n={int(row['count'])})", va="center", fontsize=8.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "eval_error_by_hour.png"), dpi=150)
plt.close()

print("\nSaved all evaluation tables & plots -> outputs/")
