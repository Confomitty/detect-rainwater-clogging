import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "final" / "train.csv"

LIVE_FILE = (
    ROOT / "data" / "live_data_collection"
    / "live_prediction_inputs.csv"
)

PREDICTION_FILE = (
    ROOT / "data" / "live_data_collection"
    / "live_waterlogging_predictions.csv"
)

RAIN_FEATURES = [
    "event_max_rolling_3h_mm",
    "event_max_rolling_6h_mm",
    "event_total_precipitation_mm",
    "event_peak_hourly_precipitation_mm",
    "event_antecedent_24h_rainfall_mm"
]

train = pd.read_csv(TRAIN_FILE)
live = pd.read_csv(LIVE_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

train.columns = train.columns.str.strip()
live.columns = live.columns.str.strip()
predictions.columns = predictions.columns.str.strip()

for df in [train, live, predictions]:
    df["study_area"] = (
        df["study_area"].astype("string").str.strip().str.lower()
    )

for name, df in [("historical", train), ("live", live)]:
    for feature in RAIN_FEATURES:
        if feature not in df.columns:
            raise ValueError(f"{name} data is missing {feature}.")

        original_missing = int(df[feature].isna().sum())
        original_dtype = df[feature].dtype
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
        converted_missing = int(df[feature].isna().sum())
        invalid_values = converted_missing - original_missing

        print(
            f"{name} {feature}: dtype {original_dtype} -> "
            f"{df[feature].dtype}; missing={converted_missing}; "
            f"invalid numeric values={invalid_values}"
        )

unmatched_areas = set(live["study_area"]) - set(train["study_area"])
if unmatched_areas:
    raise ValueError(
        f"Live study areas are missing from historical data: "
        f"{sorted(unmatched_areas)}"
    )

print("\n========== HISTORICAL LABEL DISTRIBUTION ==========")

print(
    train.groupby("study_area")["waterlogged"]
    .agg(["count", "mean"])
)

print("\n========== LIVE RAINFALL VS HISTORICAL DATA ==========")

for area in sorted(live["study_area"].unique()):

    historical = train[train["study_area"] == area]
    current = live[live["study_area"] == area].iloc[0]

    print(f"\n--- {area.upper()} ---")

    for feature in RAIN_FEATURES:

        print(
            f"{feature}: "
            f"Live={current[feature]:.3f} | "
            f"Historical median={historical[feature].median():.3f} | "
            f"Historical 90th percentile="
            f"{historical[feature].quantile(0.90):.3f}"
        )

print("\n========== PREDICTION PROBABILITIES ==========")

print(
    predictions.groupby("study_area")
    ["waterlogging_risk_probability"]
    .agg(["min", "mean", "median", "max"])
)

print("\n========== PREDICTED POSITIVE COUNTS ==========")

print(
    predictions.groupby("study_area")
    ["predicted_waterlogged"]
    .sum()
)

print("\nDIAGNOSTIC COMPLETED!")
