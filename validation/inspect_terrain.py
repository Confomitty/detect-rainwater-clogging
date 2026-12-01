
from pathlib import Path
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent

AREAS = ["silk_board", "bellandur", "nayandahalli"]

for area in AREAS:

    print(f"\n========== {area.upper()} ==========")

    for raster_name in ["slope.tif", "elevation.tif"]:

        path = ROOT / "data" / area / "raw" / "terrain" / raster_name

        if not path.exists():
            print(f"{raster_name}: FILE NOT FOUND -> {path}")
            continue

        with rasterio.open(path) as src:

            data = src.read(1, masked=True)
            values = data.compressed()

            print(f"\n{raster_name}")
            print("CRS:", src.crs)
            print("Resolution:", src.res)
            print("Valid pixels:", len(values))

            if len(values):
                print("Minimum:", float(np.min(values)))
                print("Maximum:", float(np.max(values)))
                print("Mean:", float(np.mean(values)))
                print("Unique values (sample):",
                      np.unique(values)[:10])
