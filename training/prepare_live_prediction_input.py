import pandas as pd
import joblib
from pathlib import Path


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "final"
LIVE_DIR = ROOT / "data" / "live_data_collection"
MODEL_FILE = ROOT / "models" / "random_forest_tuned.joblib"

ROAD_FILE = DATA_DIR / "final_training_dataset.csv"
LIVE_FILE = LIVE_DIR / "live_rainfall_features.csv"

OUTPUT_FILE = LIVE_DIR / "live_prediction_inputs.csv"


# ==================================================
# 2. MODEL FEATURES
# ==================================================

model = joblib.load(MODEL_FILE)

MODEL_FEATURES = list(model.feature_names_in_)

ROAD_FEATURES = [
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

RAIN_FEATURES = [
    "event_max_rolling_3h_mm",
    "event_max_rolling_6h_mm",
    "event_total_precipitation_mm",
    "event_peak_hourly_precipitation_mm",
    "event_antecedent_24h_rainfall_mm"
]


# ==================================================
# 3. LOAD ROAD DATA
# ==================================================

# ==================================================
# 3. LOAD AND REPAIR ROAD DATA
# ==================================================

import csv

print("\n========== PREPARING LIVE MODEL INPUTS ==========")

EXPECTED_COLUMNS = 51

rows = []

with open(
    ROAD_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.reader(file)
    header = [x.strip() for x in next(reader)]

    if len(header) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_COLUMNS} columns, "
            f"found {len(header)}."
        )

    for line_number, row in enumerate(reader, start=2):

        if len(row) > EXPECTED_COLUMNS:

            extra = len(row) - EXPECTED_COLUMNS

            road_name_parts = row[1:2 + extra]
            road_name = ",".join(road_name_parts)

            row = [row[0], road_name] + row[2 + extra:]

        if len(row) != EXPECTED_COLUMNS:
            raise ValueError(
                f"Cannot repair CSV row {line_number}: "
                f"{len(row)} fields found."
            )

        rows.append([value.strip() for value in row])

roads_df = pd.DataFrame(rows, columns=header)
roads_df["study_area"] = (
    roads_df["study_area"].astype("string").str.strip().str.lower()
)

print(f"Repaired and loaded {len(roads_df)} records.")

roads = roads_df[ROAD_FEATURES].drop_duplicates(
    subset=["road_id"]
).copy()

print(f"Unique roads loaded: {len(roads)}")


# ==================================================
# 4. LOAD LATEST COMPLETED RAINFALL FEATURES
# ==================================================

live_df = pd.read_csv(LIVE_FILE)
live_df["study_area"] = (
    live_df["study_area"].astype("string").str.strip().str.lower()
)

live_df["timestamp"] = pd.to_datetime(
    live_df["timestamp"]
)

latest_rainfall = (
    live_df.sort_values("timestamp")
    .groupby("study_area")
    .tail(1)
    .copy()
)

if len(latest_rainfall) != 3:
    raise ValueError(
        "Expected latest rainfall features for all 3 study areas."
    )

print("\nLatest rainfall timestamps:")

print(
    latest_rainfall[
        ["study_area", "timestamp"]
    ].to_string(index=False)
)


# ==================================================
# 5. COMBINE ROAD AND RAINFALL DATA
# ==================================================

combined = roads.merge(
    latest_rainfall[
        ["study_area"] + RAIN_FEATURES
    ],
    on="study_area",
    how="left",
    validate="many_to_one"
)


# ==================================================
# 6. VALIDATE MODEL INPUTS
# ==================================================

missing_features = [
    feature
    for feature in MODEL_FEATURES
    if feature not in combined.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

prediction_inputs = combined[
    ["road_id"] + MODEL_FEATURES
].copy()

if len(prediction_inputs) != 1800:
    raise ValueError(
        f"Expected 1800 roads, got {len(prediction_inputs)}"
    )

if prediction_inputs["road_id"].duplicated().any():
    raise ValueError("Duplicate road IDs found.")

print("\nRoads by study area:")
print(
    prediction_inputs.groupby("study_area")["road_id"]
    .count()
)

print("\nMissing values in model inputs:")
print(
    prediction_inputs[MODEL_FEATURES]
    .isna()
    .sum()
)

# Save prepared inputs.
prediction_inputs.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========== PREPARATION COMPLETE ==========")
print(f"Prepared road records: {len(prediction_inputs)}")
print(f"Model features per road: {len(MODEL_FEATURES)}")
print(f"Saved to: {OUTPUT_FILE}")
