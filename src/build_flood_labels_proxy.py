import pandas as pd
import os

# -----------------------------
# CONFIG
# -----------------------------
IN_FILE  = "data/processed/persiann_2020_2024_features.csv"
OUT_FILE = "data/processed/persiann_2020_2024_labeled.csv"

# Rainfall threshold (mm)
FLOOD_THRESHOLD_MM = 200.0   # ← you can tune this

# -----------------------------
# LOAD DATA
# -----------------------------
print("Loading feature data...")
df = pd.read_csv(IN_FILE, parse_dates=["date"])

print("Initial shape:", df.shape)

# -----------------------------
# CREATE FLOOD LABEL
# -----------------------------
print(f"Creating flood labels using {FLOOD_THRESHOLD_MM} mm threshold...")

df["flood"] = (df["rain_7d_sum"] >= FLOOD_THRESHOLD_MM).astype(int)

# -----------------------------
# SANITY CHECKS
# -----------------------------
print("\nFlood label distribution:")
print(df["flood"].value_counts(normalize=True))

print("\nExample flooded rows:")
print(df[df["flood"] == 1].head())

# -----------------------------
# SAVE
# -----------------------------
os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUT_FILE, index=False)

print("\nDONE ✅")
print("Saved labeled dataset to:", OUT_FILE)
