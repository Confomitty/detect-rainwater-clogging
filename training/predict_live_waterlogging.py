import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ==================================================
# 1. PATHS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "random_forest_tuned.joblib"

INPUT_FILE = (
    ROOT / "data" / "live_data_collection"
    / "live_prediction_inputs.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "live_data_collection"
    / "live_waterlogging_predictions.csv"
)


# ==================================================
# 2. LOAD MODEL AND INPUT DATA
# ==================================================

print("\n========== LIVE WATERLOGGING PREDICTION ==========")

model = joblib.load(MODEL_FILE)

df = pd.read_csv(INPUT_FILE)

# Remove extra spaces from CSV column names.
df.columns = df.columns.str.strip()

print(f"\nRoad records loaded: {len(df)}")


# ==================================================
# 3. PREPARE MODEL INPUTS
# ==================================================

model_features = [
    "event_max_rolling_3h_mm",
    "event_max_rolling_6h_mm",
    "bbmp_distance_m",
    "bbmp_flood_prone_distance_m",
    "elevation_max_m",
    "event_total_precipitation_mm",
    "event_peak_hourly_precipitation_mm",
    "bbmp_vulnerable_distance_m",
    "builtup_percentage",
    "elevation_mean_m",
    "elevation_min_m",
    "vegetation_percentage",
    "latitude",
    "event_antecedent_24h_rainfall_mm",
    "soil_moisture_0_to_7cm_mean",
    "study_area",
    "bbmp_low_lying_distance_m",
    "longitude",
    "soil_moisture_7_to_28cm_mean",
    "bbmp_within_100m"
]

missing_features = [
    col for col in model_features
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X = df[model_features].copy()

# Convert whitespace-only cells to missing values.
X = X.replace(r"^\s*$", np.nan, regex=True)

print(f"Model features: {len(model_features)}")


# ==================================================
# 4. GENERATE PREDICTIONS
# ==================================================

predictions = model.predict(X)

probabilities = model.predict_proba(X)

positive_class_index = list(model.classes_).index(1)

risk_probability = probabilities[:, positive_class_index]

df["predicted_waterlogged"] = predictions

df["waterlogging_risk_probability"] = risk_probability

df["waterlogging_risk_percentage"] = (
    risk_probability * 100
).round(2)


# ==================================================
# 5. CLASSIFY RISK LEVELS
# ==================================================

def classify_risk(probability):

    if probability < 0.30:
        return "Low"

    elif probability < 0.60:
        return "Medium"

    else:
        return "High"


df["risk_level"] = df[
    "waterlogging_risk_probability"
].apply(classify_risk)


# ==================================================
# 6. SAVE PREDICTIONS
# ==================================================

output_columns = [
    "road_id",
    "study_area",
    "latitude",
    "longitude",
    "predicted_waterlogged",
    "waterlogging_risk_probability",
    "waterlogging_risk_percentage",
    "risk_level"
]

results = df[output_columns].copy()

results.to_csv(OUTPUT_FILE, index=False)


# ==================================================
# 7. DISPLAY RESULTS
# ==================================================

print("\n========== RISK DISTRIBUTION ==========")

print(
    results["risk_level"]
    .value_counts()
    .reindex(["Low", "Medium", "High"], fill_value=0)
)

print("\n========== AREA-WISE RISK DISTRIBUTION ==========")

print(
    pd.crosstab(
        results["study_area"],
        results["risk_level"]
    )
)

print("\n========== HIGHEST RISK ROADS ==========")

print(
    results.sort_values(
        "waterlogging_risk_probability",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n========== PREDICTION SUMMARY ==========")

print(f"Total roads predicted: {len(results)}")

print(
    "Predicted waterlogged:",
    int(results["predicted_waterlogged"].sum())
)

print(
    "Average risk probability:",
    round(results["waterlogging_risk_probability"].mean() * 100, 2),
    "%"
)

print(f"\nSaved predictions to:\n{OUTPUT_FILE}")

print("\nLIVE PREDICTION COMPLETED!")
