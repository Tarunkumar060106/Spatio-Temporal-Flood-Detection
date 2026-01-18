import pandas as pd
import numpy as np
import os

# -----------------------------
# CONFIG
# -----------------------------
IN_FILE = "data/processed/persiann_2020_2024_labeled.csv"
OUT_DIR = "data/processed/lstm"

TIME_STEPS = 7

FEATURE_COLS = [
    "rainfall_mm",
    "rain_3d_sum",
    "rain_7d_sum",
    "rain_14d_sum",
    "rain_3d_mean",
    "rain_7d_mean"
]

TARGET_COL = "flood"

# -----------------------------
# LOAD DATA
# -----------------------------
print("Loading labeled data...")
df = pd.read_csv(IN_FILE, parse_dates=["date"])

df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

print("Data shape:", df.shape)

# -----------------------------
# BUILD LSTM TENSORS
# -----------------------------
X_list = []
y_list = []

print("Building LSTM sequences...")

for grid_id, g in df.groupby("grid_id"):
    g = g.reset_index(drop=True)

    X_vals = g[FEATURE_COLS].values
    y_vals = g[TARGET_COL].values

    for i in range(TIME_STEPS, len(g)):
        X_seq = X_vals[i - TIME_STEPS : i]
        y_seq = y_vals[i]

        X_list.append(X_seq)
        y_list.append(y_seq)

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int64)

print("\nLSTM tensor shapes:")
print("X:", X.shape)
print("y:", y.shape)

# -----------------------------
# SAVE
# -----------------------------
os.makedirs(OUT_DIR, exist_ok=True)

np.save(os.path.join(OUT_DIR, "X.npy"), X)
np.save(os.path.join(OUT_DIR, "y.npy"), y)

print("\nDONE ✅")
print("Saved tensors to:", OUT_DIR)
