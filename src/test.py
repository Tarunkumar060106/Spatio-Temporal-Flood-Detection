import xarray as xr

ds = xr.open_dataset(
    "data/raw/D1_meteorological/persiann_cdr/2017/"
    "PERSIANN-CDR_v01r01_20170101_c20170930.nc"
)

print(ds)