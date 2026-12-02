import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "final" / "train.csv"

df = pd.read_csv(TRAIN_FILE)

road_features = [
    "road_id",
    "study_area",
    "latitude",
    "longitude",
    "bbmp_distance_m",
    "bbmp_flood_prone_distance_m",
    "elevation_max_m",
    "bbmp_vulnerable_distance_m",
    "builtup_percentage",
    "elevation_mean_m",
    "elevation_min_m",
    "vegetation_percentage",
    "soil_moisture_0_to_7cm_mean",
    "bbmp_low_lying_distance_m",
    "soil_moisture_7_to_28cm_mean",
    "bbmp_within_100m"
]

roads = df[road_features].drop_duplicates(
    subset=["road_id"]
)

print("\n========== ROAD DATA INSPECTION ==========")

print("\nUnique roads by study area:")
print(roads.groupby("study_area")["road_id"].nunique())

print("\nTotal unique roads:", roads["road_id"].nunique())

print("\nMissing values in road features:")
print(roads[road_features].isna().sum())

print("\nDuplicate road IDs:", roads["road_id"].duplicated().sum())

print("\nSample road records:")
print(roads.head(5).to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")
