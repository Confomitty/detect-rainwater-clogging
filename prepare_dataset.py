from pathlib import Path
import csv
import json
import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "final"

INPUT_FILE = DATA_DIR / "final_training_dataset.csv"
CLEAN_FILE = DATA_DIR / "cleaned_dataset.csv"

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"

REPORT_FILE = DATA_DIR / "preparation_report.json"
FEATURE_FILE = DATA_DIR / "model_feature_columns.json"

SEED = 42
EXPECTED_COLUMNS = 51


# --------------------------------------------------
# 1. REPAIR AND LOAD CSV
# --------------------------------------------------

def load_and_repair_csv():
    print("Reading and checking original CSV...")

    rows = []

    with open(INPUT_FILE, "r", encoding="utf-8-sig",
              newline="") as file:

        reader = csv.reader(file)
        header = [x.strip() for x in next(reader)]

        if len(header) != EXPECTED_COLUMNS:
            raise ValueError(
                f"Expected {EXPECTED_COLUMNS} columns, "
                f"found {len(header)}."
            )

        for line_number, row in enumerate(reader, start=2):

            if len(row) > EXPECTED_COLUMNS:
                # Extra comma-separated fields are treated
                # as part of the road_name column.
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

    df = pd.DataFrame(rows, columns=header)

    print(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
    return df


# --------------------------------------------------
# 2. CLEAN DATA TYPES
# --------------------------------------------------

def clean_data_types(df):

    print("Cleaning column names and data types...")

    df.columns = df.columns.str.strip()

    # Convert date columns.
    for column in ["event_start", "event_end"]:
        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column], errors="coerce"
            )

    # Columns that should remain categorical/text.
    text_columns = {
        "road_id",
        "road_name",
        "road_type",
        "lanes",
        "maxspeed",
        "oneway",
        "reversed",
        "event_id",
        "study_area"
    }

    for column in df.columns:

        if column in text_columns:
            df[column] = df[column].replace("", np.nan)
            continue

        if column in ["event_start", "event_end"]:
            continue

        df[column] = pd.to_numeric(
            df[column].replace("", np.nan),
            errors="coerce"
        )

    # Validate target.
    df["waterlogged"] = pd.to_numeric(
        df["waterlogged"], errors="raise"
    ).astype("int8")

    if not set(df["waterlogged"].unique()).issubset({0, 1}):
        raise ValueError("Target contains values other than 0 and 1.")

    # Risk score must remain between 0 and 1.
    df["waterlogging_risk_score"] = pd.to_numeric(
        df["waterlogging_risk_score"], errors="raise"
    )

    if not df["waterlogging_risk_score"].between(0, 1).all():
        raise ValueError("Invalid waterlogging risk scores.")

    return df


# --------------------------------------------------
# 3. CHECK DATA QUALITY
# --------------------------------------------------

def check_data_quality(df):

    print("Checking missing values and duplicates...")

    duplicates = int(
        df.duplicated(
            subset=["study_area", "road_id", "event_id"]
        ).sum()
    )

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate road-event combinations."
        )

    missing = df.isna().sum()
    missing = missing[missing > 0].to_dict()

    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=True) <= 1
    ]

    print("\nMissing-value columns:")
    for col, count in missing.items():
        print(f"{col}: {count}")

    print("\nConstant columns:")
    print(constant_columns)

    print("\nClass distribution:")
    print(df["waterlogged"].value_counts())

    return missing, constant_columns


# --------------------------------------------------
# 4. DEFINE MODEL PREDICTORS
# --------------------------------------------------


def get_model_features(df):

    excluded = {
        "waterlogged",
        "waterlogging_risk_score",
        "road_id",
        "event_id",
        "road_name",
        "event_start",
        "event_end",
        "observation_id",
        "total_valid_landcover_pixels"
    }

    features = []

    for col in df.columns:

        if col in excluded:
            continue

        # Exclude nearest-location IDs and other identifiers.
        if col.endswith("_nearest_location_id"):
            continue

        # Exclude entirely missing or constant columns.
        if df[col].nunique(dropna=True) <= 1:
            continue

        features.append(col)

    print(f"\nSelected {len(features)} model predictors:")
    for feature in features:
        print(" -", feature)

    return features

# --------------------------------------------------
# 5. SPLIT BY RAINFALL EVENT
# --------------------------------------------------

def split_dataset(df):

    print("\nSplitting by rainfall event...")

    # Event IDs are grouped within their study area.
    groups = (
        df["study_area"].astype(str)
        + "_"
        + df["event_id"].astype(str)
    )

    # 70% training, 30% temporary.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=SEED
    )

    train_idx, temp_idx = next(
        first_split.split(df, groups=groups)
    )

    train = df.iloc[train_idx].copy()
    temp = df.iloc[temp_idx].copy()

    # Split temporary data equally:
    # approximately 15% validation and 15% test.
    second_groups = groups.iloc[temp_idx]

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEED
    )

    val_idx, test_idx = next(
        second_split.split(temp, groups=second_groups)
    )

    validation = temp.iloc[val_idx].copy()
    test = temp.iloc[test_idx].copy()

    # Verify no rainfall event occurs in multiple splits.
    train_groups = set(groups.iloc[train_idx])
    val_groups = set(second_groups.iloc[val_idx])
    test_groups = set(second_groups.iloc[test_idx])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    return train, validation, test


# --------------------------------------------------
# 6. SAVE OUTPUTS AND REPORT
# --------------------------------------------------

def save_outputs(df, train, validation, test,
                 missing, constant_columns, features):

    df.to_csv(CLEAN_FILE, index=False)
    train.to_csv(TRAIN_FILE, index=False)
    validation.to_csv(VAL_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    with open(FEATURE_FILE, "w", encoding="utf-8") as file:
        json.dump(features, file, indent=2)

    report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "class_distribution": {
            str(k): int(v)
            for k, v in df["waterlogged"].value_counts().items()
        },
        "missing_values": {
            k: int(v) for k, v in missing.items()
        },
        "constant_columns": constant_columns,
        "predictor_count": len(features),
        "predictors": features,
        "excluded_predictors": [
            "waterlogged",
            "waterlogging_risk_score",
            "road_id",
            "event_id",
            "road_name",
            "event_start",
            "event_end"
        ],
        "split_method": "GroupShuffleSplit by study_area + event_id",
        "random_seed": SEED
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=str)

    print("\n========== FINAL REPORT ==========")
    print(f"Total records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(test)}")
    print(f"Predictors: {len(features)}")
    print("\nFiles saved in:", DATA_DIR)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    logging.basicConfig(level=logging.INFO)

    df = load_and_repair_csv()
    df = clean_data_types(df)

    missing, constant_columns = check_data_quality(df)

    features = get_model_features(df)

    train, validation, test = split_dataset(df)

    save_outputs(
        df, train, validation, test,
        missing, constant_columns, features
    )


if __name__ == "__main__":
    main()
