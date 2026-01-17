import os
import xarray as xr
import pandas as pd
from tqdm import tqdm

RAW_ROOT = "data/raw/D1_meteorological/persiann_cdr"
OUT_FILE = "data/processed/persiann_2017_2024.csv"

REGION = {
    "lon_min": 72,
    "lon_max": 88,
    "lat_max": 24,
    "lat_min": 8
}

all_days = []

# Loop over years
for year in range(2017, 2025):
    year_dir = os.path.join(RAW_ROOT, str(year))
    files = sorted(
        f for f in os.listdir(year_dir) if f.endswith(".nc")
    )

    print(f"Processing {year}, {len(files)} files")

    for fname in tqdm(files):
        fpath = os.path.join(year_dir, fname)

        # Extract date from filename
        date_str = fname.split("_")[3][:8]
        date = pd.to_datetime(date_str)

        ds = xr.open_dataset(fpath)

        # Normalize dimension order
        ds = ds.transpose("time", "lat", "lon")

        rain = ds["precipitation"]

        # Crop to region
        rain = rain.sel(
            lon=slice(REGION["lon_min"], REGION["lon_max"]),
            lat=slice(REGION["lat_max"], REGION["lat_min"])
        )

        # Convert to table
        df = rain.to_dataframe().reset_index()

        df = df[["lat", "lon", "precipitation"]]
        df.rename(columns={"precipitation": "rainfall_mm"}, inplace=True)

        df["date"] = date

        # Create grid_id
        df["grid_id"] = (
            df["lat"].round(2).astype(str) + "_" +
            df["lon"].round(2).astype(str)
        )

        all_days.append(df)

# Combine everything
final_df = pd.concat(all_days, ignore_index=True)

# Save
os.makedirs("data/processed", exist_ok=True)
final_df.to_csv(OUT_FILE, index=False)

print("Saved:", OUT_FILE)
print(final_df.head())
