import os
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.ncei.noaa.gov/data/precipitation-persiann/access"
OUT_ROOT = "data/raw/D1_meteorological/persiann_cdr"

START_YEAR = 2023
END_YEAR   = 2024   # change later (e.g. 1983–2024)

os.makedirs(OUT_ROOT, exist_ok=True)

for year in range(START_YEAR, END_YEAR + 1):
    year_url = f"{BASE_URL}/{year}/"
    year_dir = os.path.join(OUT_ROOT, str(year))
    os.makedirs(year_dir, exist_ok=True)

    print(f"\nFetching file list for {year}...")

    r = requests.get(year_url)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")
    links = [a["href"] for a in soup.find_all("a") if a["href"].endswith(".nc")]

    for fname in links:
        out_path = os.path.join(year_dir, fname)
        if os.path.exists(out_path):
            continue

        file_url = f"{year_url}{fname}"
        print("Downloading:", fname)

        with requests.get(file_url, stream=True) as resp:
            resp.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
