import pandas as pd
import os

# -----------------------------
# CONFIG
# -----------------------------
IN_FILE = "data/processed/persiann_2020_2024.csv"
OUT_FILE = "data/processed/persiann_2020_2024_features.csv"

# -----------------------------
# 1. LOAD DATA
# -----------------------------
print("Loading data...")
df = pd.read_csv(IN_FILE, parse_dates=["date"])

print("Initial shape:", df.shape)
print(df.head())

# -----------------------------
# 2. SORT (CRITICAL)
# -----------------------------
df = df.sort_values(["grid_id", "date"]).reset_index(drop=True)

# -----------------------------
# 3. GROUP BY GRID
# -----------------------------
g = df.groupby("grid_id", group_keys=False)

# -----------------------------
# 4. ROLLING FEATURES
# -----------------------------
print("Building rolling rainfall features...")

df["rain_3d_sum"] = g["rainfall_mm"].rolling(window=3).sum().reset_index(drop=True)
df["rain_7d_sum"] = g["rainfall_mm"].rolling(window=7).sum().reset_index(drop=True)
df["rain_14d_sum"] = g["rainfall_mm"].rolling(window=14).sum().reset_index(drop=True)

df["rain_3d_mean"] = g["rainfall_mm"].rolling(window=3).mean().reset_index(drop=True)
df["rain_7d_mean"] = g["rainfall_mm"].rolling(window=7).mean().reset_index(drop=True)

# -----------------------------
# 5. DROP NaNs (START OF SERIES)
# -----------------------------
print("Dropping NaNs from rolling windows...")
df = df.dropna().reset_index(drop=True)

# -----------------------------
# 6. SAVE OUTPUT
# -----------------------------
os.makedirs("data/processed", exist_ok=True)

df.to_csv(OUT_FILE, index=False)

# -----------------------------
# 7. FINAL CHECKS
# -----------------------------
print("\nDONE ✅")
print("Final shape:", df.shape)
print("Saved to:", OUT_FILE)

print("\nColumns:")
print(df.columns.tolist())

print("\nNaN check:")
print(df.isna().sum())

print("\nRows per grid (summary):")
print(df.groupby("grid_id").size().describe())
