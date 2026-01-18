import os
import xarray as xr
import pandas as pd
from tqdm import tqdm

RAW_ROOT = "./data/raw/D1_meteorological/persiann_cdr"
OUT_FILE = "./data/processed/persiann_2017_2024.csv"

REGION = {
    "lon_min": 72,
    "lon_max": 88,
    "lat_max": 24,
    "lat_min": 8
}

all_days = []
bad_files = []
# Loop over years
for year in range(2020, 2025):
    year_dir = os.path.join(RAW_ROOT, str(year))
    files = sorted(
        f for f in os.listdir(year_dir) if f.endswith(".nc")
    )

    print(f"Processing {year}, {len(files)} files")

    for fname in tqdm(files):
        fpath = os.path.join(year_dir, fname)

        # Parse date safely
        try:
            date_str = fname.split("_")[2]
            date = pd.to_datetime(date_str, format="%Y%m%d")
        except Exception:
            print("⚠️ Bad filename, skipping:", fname)
            continue

        # Open dataset safely
        try:
            ds = xr.open_dataset(fpath, engine="netcdf4")
        except Exception as e:
            print(f"⚠️ Corrupted NetCDF, skipping: {fname}")
            bad_files.append(fpath)
            continue

        try:
            rain = ds["precipitation"].transpose("time", "lat", "lon")

            rain = rain.sel(
                lon=slice(REGION["lon_min"], REGION["lon_max"]),
                lat=slice(REGION["lat_max"], REGION["lat_min"])
            )

            df = rain.to_dataframe().reset_index()
            df = df[["lat", "lon", "precipitation"]]
            df.rename(columns={"precipitation": "rainfall_mm"}, inplace=True)

            df["date"] = date
            df["grid_id"] = (
                df["lat"].round(2).astype(str) + "_" +
                df["lon"].round(2).astype(str)
            )

            all_days.append(df)

        finally:
            ds.close()

# Combine everything
final_df = pd.concat(all_days, ignore_index=True)

# Save
os.makedirs("data/processed", exist_ok=True)
final_df.to_csv(OUT_FILE, index=False)

print("Saved:", OUT_FILE)
print(final_df.head())
