"""
Step 4: Advanced Tabular Models (Track 1) + Sequence Forecasting / LSTM (Track 2)

TRACK 1 (Date + Time + Weather ONLY — exact apples-to-apples with classical models):
  2A. Random Forest Classifier
  2B. XGBoost Classifier (early stopping on VAL)
  2C. LightGBM Classifier (early stopping on VAL)
  3A. PyTorch MLP (Feedforward Neural Network, Adam + CrossEntropy + early stopping)

TRACK 2 (1-Hour-Ahead WITH past 24 contiguous hours of traffic history):
  T2-0. Persistence Baseline (class[t] = class[t-1])
  T2-1. Lag-XGBoost (uses traffic lag features t-1,t-2,t-3,t-24 + calendar + weather)
  T2-2. PyTorch LSTM (reads full 24-step contiguous sequences)

All scalers & early-stopping checks use TRAIN / VAL only — zero TEST leakage!
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb
import lightgbm as lgb

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

with open(os.path.join(PROCESSED_DIR, "metadata.json")) as f:
    META = json.load(f)

FEATURES = META["tabular_features"]
CLASS_NAMES = META["class_names"]
NUM_CLASSES = len(CLASS_NAMES)

train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
full_df = pd.read_csv(os.path.join(PROCESSED_DIR, "full_clean.csv"))
full_df["date_time"] = pd.to_datetime(full_df["date_time"])

X_train = train_df[FEATURES].values.astype(np.float32)
y_train = train_df["congestion_class"].values.astype(np.int64)
X_val = val_df[FEATURES].values.astype(np.float32)
y_val = val_df["congestion_class"].values.astype(np.int64)
X_test = test_df[FEATURES].values.astype(np.float32)
y_test = test_df["congestion_class"].values.astype(np.int64)


def record(name, track, y_tr, p_tr, y_va, p_va, y_te, p_te, sec):
    res = {
        "model": name,
        "track": track,
        "train_acc": round(float(accuracy_score(y_tr, p_tr)), 4),
        "val_acc": round(float(accuracy_score(y_va, p_va)), 4),
        "test_acc": round(float(accuracy_score(y_te, p_te)), 4),
        "train_macro_f1": round(float(f1_score(y_tr, p_tr, average="macro")), 4),
        "val_macro_f1": round(float(f1_score(y_va, p_va, average="macro")), 4),
        "test_macro_f1": round(float(f1_score(y_te, p_te, average="macro")), 4),
        "train_sec": round(float(sec), 2),
    }
    print(f"{name:34s} | Train F1={res['train_macro_f1']:.4f} | Val F1={res['val_macro_f1']:.4f} | "
          f"Test Acc={res['test_acc']:.4f} | Test F1={res['test_macro_f1']:.4f} ({sec:.1f}s)")
    return res


results = []
preds_t1 = {}

print(f"=== TRACK 1: ADVANCED TABULAR & NEURAL MODELS (device={DEVICE}) ===")

# ------------------------------------------------------------------
# 2A. Random Forest (no scaling needed — trees split on thresholds)
# ------------------------------------------------------------------
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=16,
    min_samples_leaf=5,
    random_state=SEED,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
dt = time.time() - t0
results.append(record(
    "2A. Random Forest (depth=16)", "Track 1 (Date+Time+Weather)",
    y_train, rf.predict(X_train),
    y_val, rf.predict(X_val),
    y_test, rf.predict(X_test),
    dt,
))
preds_t1["random_forest"] = rf.predict(X_test).tolist()
joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest.joblib"))

# ------------------------------------------------------------------
# 2B. XGBoost (early stopping on VAL log-loss)
# ------------------------------------------------------------------
t0 = time.time()
xgb_clf = xgb.XGBClassifier(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    objective="multi:softprob",
    num_class=NUM_CLASSES,
    eval_metric="mlogloss",
    early_stopping_rounds=40,
    random_state=SEED,
    n_jobs=-1,
    tree_method="hist",
)
xgb_clf.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False,
)
dt = time.time() - t0
p_te_xgb = xgb_clf.predict(X_test)
results.append(record(
    f"2B. XGBoost (best_it={xgb_clf.best_iteration})", "Track 1 (Date+Time+Weather)",
    y_train, xgb_clf.predict(X_train),
    y_val, xgb_clf.predict(X_val),
    y_test, p_te_xgb,
    dt,
))
preds_t1["xgboost"] = p_te_xgb.tolist()
joblib.dump(xgb_clf, os.path.join(MODELS_DIR, "xgboost_track1.joblib"))

# Save XGBoost feature importances & learning curve
xgb_evals = xgb_clf.evals_result()
with open(os.path.join(OUTPUTS_DIR, "xgb_t1_curve.json"), "w") as f:
    json.dump({
        "train_mlogloss": xgb_evals["validation_0"]["mlogloss"],
        "val_mlogloss": xgb_evals["validation_1"]["mlogloss"],
        "best_iteration": int(xgb_clf.best_iteration),
    }, f)

imp_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": xgb_clf.feature_importances_,
}).sort_values("importance", ascending=False)
imp_df.to_csv(os.path.join(OUTPUTS_DIR, "xgb_t1_feature_importance.csv"), index=False)

# ------------------------------------------------------------------
# 2C. LightGBM (early stopping on VAL log-loss)
# ------------------------------------------------------------------
t0 = time.time()
lgb_clf = lgb.LGBMClassifier(
    n_estimators=800,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    objective="multiclass",
    num_class=NUM_CLASSES,
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)
lgb_clf.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
)
dt = time.time() - t0
p_te_lgb = lgb_clf.predict(X_test)
results.append(record(
    f"2C. LightGBM (best_it={lgb_clf.best_iteration_})", "Track 1 (Date+Time+Weather)",
    y_train, lgb_clf.predict(X_train),
    y_val, lgb_clf.predict(X_val),
    y_test, p_te_lgb,
    dt,
))
preds_t1["lightgbm"] = p_te_lgb.tolist()
joblib.dump(lgb_clf, os.path.join(MODELS_DIR, "lightgbm_track1.joblib"))

# ------------------------------------------------------------------
# 3A. PyTorch MLP (Tabular Feedforward Neural Network)
# ------------------------------------------------------------------
scaler_mlp = StandardScaler()
X_tr_s = scaler_mlp.fit_transform(X_train).astype(np.float32)
X_va_s = scaler_mlp.transform(X_val).astype(np.float32)
X_te_s = scaler_mlp.transform(X_test).astype(np.float32)

class TrafficMLP(nn.Module):
    def __init__(self, in_dim, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)

t0 = time.time()
mlp = TrafficMLP(X_tr_s.shape[1], NUM_CLASSES).to(DEVICE)
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_train)),
    batch_size=256, shuffle=True,
)
X_va_t, y_va_t = torch.from_numpy(X_va_s).to(DEVICE), torch.from_numpy(y_val).to(DEVICE)
X_tr_t = torch.from_numpy(X_tr_s).to(DEVICE)
X_te_t = torch.from_numpy(X_te_s).to(DEVICE)

best_val_loss, best_state, patience, wait = float("inf"), None, 8, 0
mlp_hist = {"train_loss": [], "val_loss": []}

for epoch in range(1, 51):
    mlp.train()
    ep_loss, n_seen = 0.0, 0
    for bx, by in train_loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad()
        loss = crit(mlp(bx), by)
        loss.backward()
        opt.step()
        ep_loss += loss.item() * len(bx)
        n_seen += len(bx)
    tr_loss = ep_loss / n_seen

    mlp.eval()
    with torch.no_grad():
        va_loss = crit(mlp(X_va_t), y_va_t).item()
    mlp_hist["train_loss"].append(tr_loss)
    mlp_hist["val_loss"].append(va_loss)

    if va_loss < best_val_loss - 1e-4:
        best_val_loss = va_loss
        best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break

mlp.load_state_dict(best_state)
mlp.eval()
with torch.no_grad():
    p_tr_mlp = mlp(X_tr_t).argmax(dim=1).cpu().numpy()
    p_va_mlp = mlp(X_va_t).argmax(dim=1).cpu().numpy()
    p_te_mlp = mlp(X_te_t).argmax(dim=1).cpu().numpy()
dt = time.time() - t0
results.append(record(
    f"3A. PyTorch MLP (ep={len(mlp_hist['train_loss'])})", "Track 1 (Date+Time+Weather)",
    y_train, p_tr_mlp, y_val, p_va_mlp, y_test, p_te_mlp, dt,
))
preds_t1["mlp"] = p_te_mlp.tolist()
torch.save(best_state, os.path.join(MODELS_DIR, "mlp_track1.pt"))
joblib.dump(scaler_mlp, os.path.join(MODELS_DIR, "scaler_mlp_track1.joblib"))
with open(os.path.join(OUTPUTS_DIR, "mlp_t1_curve.json"), "w") as f:
    json.dump(mlp_hist, f)

# Save Track 1 results & predictions
with open(os.path.join(OUTPUTS_DIR, "results_advanced_t1.json"), "w") as f:
    json.dump(results, f, indent=2)
with open(os.path.join(OUTPUTS_DIR, "preds_advanced_t1_test.json"), "w") as f:
    json.dump(preds_t1, f)

# ==================================================================
# TRACK 2: 1-HOUR-AHEAD WITH PAST 24 CONTIGUOUS HOURS OF TRAFFIC
# ==================================================================
print("\n=== TRACK 2: GAP-AWARE SEQUENCE FORECASTING (24h History -> t) ===")
SEQ_LEN = 24
SEQ_FEATURES = [
    "traffic_volume", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_weekend", "is_holiday", "temp_c", "clouds_all", "rain_log1p", "snow_log1p",
]

# Fit scaler strictly on TRAIN rows for Track 2
train_mask_full = (full_df["split"] == "train").values
scaler_seq = StandardScaler()
scaler_seq.fit(full_df.loc[train_mask_full, SEQ_FEATURES].values.astype(np.float32))
feat_scaled_all = scaler_seq.transform(full_df[SEQ_FEATURES].values.astype(np.float32))

# Build strictly contiguous (gap-free!) 24-hour windows: [t-24 .. t-1] -> target y[t]
contig = full_df["is_contiguous"].values
# Prefix sum trick: window ending at t has NO gap iff contig[t-23..t] are ALL 1 (sum == 24)
# Including t itself ensures t is exactly +1h after t-1!
contig_cs = np.concatenate([[0], np.cumsum(contig)])
y_all = full_df["congestion_class"].values.astype(np.int64)
vol_all = full_df["traffic_volume"].values.astype(np.float32)
splits_all = full_df["split"].values
cal_wx_all = full_df[FEATURES].values.astype(np.float32)

valid_targets = []
for t in range(SEQ_LEN, len(full_df)):
    # contig indices [t-SEQ_LEN+1 .. t] must all be 1
    if (contig_cs[t + 1] - contig_cs[t - SEQ_LEN + 1]) == SEQ_LEN:
        valid_targets.append(t)

valid_targets = np.array(valid_targets)
print(f"Total strictly contiguous 24h windows (gap-free): {len(valid_targets)} / {len(full_df) - SEQ_LEN}")

def get_split_windows(split_name):
    idxs = valid_targets[splits_all[valid_targets] == split_name]
    X_seq = np.stack([feat_scaled_all[t - SEQ_LEN:t] for t in idxs], axis=0).astype(np.float32)
    y = y_all[idxs]
    y_prev = y_all[idxs - 1]  # persistence baseline
    # Lag features for fair Lag-XGBoost comparison (past volumes ONLY + target-hour calendar/weather)
    lag1 = vol_all[idxs - 1]
    lag2 = vol_all[idxs - 2]
    lag3 = vol_all[idxs - 3]
    lag24 = vol_all[idxs - 24]
    roll3_mean = (lag1 + lag2 + lag3) / 3.0
    roll24_mean = np.array([vol_all[t - 24:t].mean() for t in idxs], dtype=np.float32)
    diff_1_2 = lag1 - lag2
    X_lag = np.hstack([
        cal_wx_all[idxs],
        np.column_stack([lag1, lag2, lag3, lag24, roll3_mean, roll24_mean, diff_1_2]),
    ]).astype(np.float32)
    return X_seq, X_lag, y, y_prev, idxs

Xseq_tr, Xlag_tr, yseq_tr, prev_tr, idx_tr = get_split_windows("train")
Xseq_va, Xlag_va, yseq_va, prev_va, idx_va = get_split_windows("val")
Xseq_te, Xlag_te, yseq_te, prev_te, idx_te = get_split_windows("test")

print(f"  Track 2 windows -> Train={len(yseq_tr)}, Val={len(yseq_va)}, Test={len(yseq_te)}")

t2_results = []
t2_preds = {}

# T2-0. Persistence Baseline
t2_results.append(record(
    "T2-0. Persistence (t-1 -> t)", "Track 2 (24h History -> t+1h)",
    yseq_tr, prev_tr, yseq_va, prev_va, yseq_te, prev_te, 0.0,
))
t2_preds["persistence"] = prev_te.tolist()

# T2-1. Lag-XGBoost
t0 = time.time()
xgb_lag = xgb.XGBClassifier(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    objective="multi:softprob",
    num_class=NUM_CLASSES,
    eval_metric="mlogloss",
    early_stopping_rounds=40,
    random_state=SEED,
    n_jobs=-1,
    tree_method="hist",
)
xgb_lag.fit(Xlag_tr, yseq_tr, eval_set=[(Xlag_va, yseq_va)], verbose=False)
dt = time.time() - t0
p_te_lag = xgb_lag.predict(Xlag_te)
t2_results.append(record(
    f"T2-1. Lag-XGBoost (it={xgb_lag.best_iteration})", "Track 2 (24h History -> t+1h)",
    yseq_tr, xgb_lag.predict(Xlag_tr),
    yseq_va, xgb_lag.predict(Xlag_va),
    yseq_te, p_te_lag,
    dt,
))
t2_preds["lag_xgboost"] = p_te_lag.tolist()
joblib.dump(xgb_lag, os.path.join(MODELS_DIR, "xgboost_lag_track2.joblib"))

# T2-2. PyTorch LSTM
class TrafficLSTM(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, num_layers=2, num_classes=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)

t0 = time.time()
lstm = TrafficLSTM(len(SEQ_FEATURES), hidden_dim=64, num_layers=2, num_classes=NUM_CLASSES).to(DEVICE)
opt = torch.optim.Adam(lstm.parameters(), lr=1e-3, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
seq_loader = DataLoader(
    TensorDataset(torch.from_numpy(Xseq_tr), torch.from_numpy(yseq_tr)),
    batch_size=256, shuffle=True,
)
Xva_sq = torch.from_numpy(Xseq_va).to(DEVICE)
yva_sq = torch.from_numpy(yseq_va).to(DEVICE)
Xte_sq = torch.from_numpy(Xseq_te).to(DEVICE)
Xtr_sq = torch.from_numpy(Xseq_tr).to(DEVICE)

best_vl, best_lstm_state, patience, wait = float("inf"), None, 6, 0
lstm_hist = {"train_loss": [], "val_loss": []}

for epoch in range(1, 31):
    lstm.train()
    ep_loss, n_seen = 0.0, 0
    for bx, by in seq_loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad()
        loss = crit(lstm(bx), by)
        loss.backward()
        nn.utils.clip_grad_norm_(lstm.parameters(), 1.0)
        opt.step()
        ep_loss += loss.item() * len(bx)
        n_seen += len(bx)
    tr_l = ep_loss / n_seen

    lstm.eval()
    with torch.no_grad():
        va_l = crit(lstm(Xva_sq), yva_sq).item()
    lstm_hist["train_loss"].append(tr_l)
    lstm_hist["val_loss"].append(va_l)
    print(f"    LSTM ep {epoch:2d} | train_loss={tr_l:.4f} | val_loss={va_l:.4f}")

    if va_l < best_vl - 1e-4:
        best_vl = va_l
        best_lstm_state = {k: v.cpu().clone() for k, v in lstm.state_dict().items()}
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break

lstm.load_state_dict(best_lstm_state)
lstm.eval()
with torch.no_grad():
    p_tr_lstm = lstm(Xtr_sq).argmax(dim=1).cpu().numpy()
    p_va_lstm = lstm(Xva_sq).argmax(dim=1).cpu().numpy()
    p_te_lstm = lstm(Xte_sq).argmax(dim=1).cpu().numpy()
dt = time.time() - t0
t2_results.append(record(
    f"T2-2. PyTorch LSTM (ep={len(lstm_hist['train_loss'])})", "Track 2 (24h History -> t+1h)",
    yseq_tr, p_tr_lstm, yseq_va, p_va_lstm, yseq_te, p_te_lstm, dt,
))
t2_preds["lstm"] = p_te_lstm.tolist()
torch.save(best_lstm_state, os.path.join(MODELS_DIR, "lstm_track2.pt"))
joblib.dump(scaler_seq, os.path.join(MODELS_DIR, "scaler_seq_track2.joblib"))
with open(os.path.join(OUTPUTS_DIR, "lstm_t2_curve.json"), "w") as f:
    json.dump(lstm_hist, f)

with open(os.path.join(OUTPUTS_DIR, "results_track2.json"), "w") as f:
    json.dump(t2_results, f, indent=2)
with open(os.path.join(OUTPUTS_DIR, "preds_track2_test.json"), "w") as f:
    json.dump({"y_test": yseq_te.tolist(), "preds": t2_preds}, f)

print("\nSaved advanced Track 1 & Track 2 results -> outputs/")
