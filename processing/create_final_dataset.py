"""
Create a reproducible road-event waterlogging risk-index dataset.

This script calculates a transparent weighted risk index and threshold-derived
class. It does not train a model or claim the risk classes are observed labels.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


SEED = 42
TARGET_ROWS = 20000
AREAS = ("silk_board", "bellandur", "nayandahalli")
RISK_THRESHOLD_PERCENTILE = 0.80

RISK_WEIGHTS = {
    "group_weights": {
        "rainfall": 0.35,
        "terrain": 0.20,
        "land_cover": 0.15,
        "bbmp_vulnerability": 0.30,
    },
    "feature_weights": {
        "event_total_precipitation_mm": 0.09,
        "event_peak_hourly_precipitation_mm": 0.07,
        "event_max_rolling_3h_mm": 0.06,
        "event_max_rolling_6h_mm": 0.05,
        "event_antecedent_24h_rainfall_mm": 0.04,
        "event_duration_hours": 0.02,
        "soil_moisture_0_to_7cm_mean": 0.01,
        "soil_moisture_7_to_28cm_mean": 0.01,
        "elevation_mean_m": 0.07,
        "elevation_min_m": 0.03,
        "elevation_max_m": 0.02,
        "slope_mean_deg": 0.06,
        "slope_min_deg": 0.01,
        "slope_max_deg": 0.01,
        "builtup_percentage": 0.07,
        "vegetation_percentage": 0.05,
        "water_percentage": 0.02,
        "cropland_percentage": 0.01,
        "bbmp_vulnerable_distance_m": 0.08,
        "bbmp_flood_prone_distance_m": 0.06,
        "bbmp_low_lying_distance_m": 0.06,
        "bbmp_distance_m": 0.08,
        "bbmp_within_50m": 0.005,
        "bbmp_within_100m": 0.005,
        "bbmp_vulnerable_within_50m": 0.005,
        "bbmp_vulnerable_within_100m": 0.005,
    },
    "risk_direction": {
        "event_total_precipitation_mm": "higher_is_higher_risk",
        "event_peak_hourly_precipitation_mm": "higher_is_higher_risk",
        "event_max_rolling_3h_mm": "higher_is_higher_risk",
        "event_max_rolling_6h_mm": "higher_is_higher_risk",
        "event_antecedent_24h_rainfall_mm": "higher_is_higher_risk",
        "event_duration_hours": "higher_is_higher_risk",
        "soil_moisture_0_to_7cm_mean": "higher_is_higher_risk",
        "soil_moisture_7_to_28cm_mean": "higher_is_higher_risk",
        "elevation_mean_m": "lower_is_higher_risk",
        "elevation_min_m": "lower_is_higher_risk",
        "elevation_max_m": "lower_is_higher_risk",
        "slope_mean_deg": "lower_is_higher_risk",
        "slope_min_deg": "lower_is_higher_risk",
        "slope_max_deg": "lower_is_higher_risk",
        "builtup_percentage": "higher_is_higher_risk",
        "vegetation_percentage": "lower_is_higher_risk",
        "water_percentage": "higher_is_higher_risk",
        "cropland_percentage": "higher_is_higher_risk",
        "bbmp_vulnerable_distance_m": "closer_is_higher_risk",
        "bbmp_flood_prone_distance_m": "closer_is_higher_risk",
        "bbmp_low_lying_distance_m": "closer_is_higher_risk",
        "bbmp_distance_m": "closer_is_higher_risk",
        "bbmp_within_50m": "1_is_higher_risk",
        "bbmp_within_100m": "1_is_higher_risk",
        "bbmp_vulnerable_within_50m": "1_is_higher_risk",
        "bbmp_vulnerable_within_100m": "1_is_higher_risk",
    },
}

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "final"
RAIN_THRESHOLDS = {"high_peak_mm": 10.0, "high_total_mm": 25.0, "dry_total_mm": 2.0}


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_area_inputs(area: str) -> Dict[str, object]:
    """Load and validate road, rainfall-event, and hourly rainfall inputs."""
    area_dir = DATA_DIR / area
    road_path = area_dir / "processed" / "features" / "road_features_with_bbmp.csv"
    event_path = area_dir / "processed" / "rainfall" / "rainfall_events.csv"
    hourly_path = area_dir / "processed" / "rainfall" / "rainfall_hourly_with_events.csv"

    required = [road_path, event_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required inputs for {area}: " + "; ".join(missing)
        )

    roads = pd.read_csv(road_path)
    events = pd.read_csv(event_path)

    if "road_id" not in roads.columns:
        raise ValueError(f"{road_path} does not contain road_id")
    if "event_id" not in events.columns:
        raise ValueError(f"{event_path} does not contain event_id")

    roads = roads.drop_duplicates(subset=["road_id"], keep="first").copy()
    events = events.drop_duplicates(subset=["event_id"], keep="first").copy()

    hourly = pd.DataFrame()
    if hourly_path.exists():
        hourly = pd.read_csv(hourly_path)
    else:
        logging.warning("Hourly rainfall file missing for %s: %s", area, hourly_path)

    return {
        "roads": roads,
        "events": events,
        "hourly": hourly,
        "road_path": road_path,
        "event_path": event_path,
    }


def add_representative_coordinates(area: str, roads: pd.DataFrame) -> pd.DataFrame:
    """Calculate line centroid coordinates from the area road GeoJSON."""
    geojson_path = DATA_DIR / area / "raw" / "roads" / "road_segments.geojson"
    if not geojson_path.exists():
        logging.warning("Road GeoJSON missing for %s; coordinates will be null", area)
        roads["latitude"] = pd.NA
        roads["longitude"] = pd.NA
        return roads

    with geojson_path.open("r", encoding="utf-8") as handle:
        geojson = json.load(handle)

    coordinates: Dict[str, Tuple[float, float]] = {}
    for feature in geojson.get("features", []):
        properties = feature.get("properties") or {}
        road_id = str(properties.get("road_id", ""))
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates")
        if not road_id or not coords:
            continue
        points = coords if geometry.get("type") == "LineString" else []
        if points:
            valid = [point for point in points if len(point) >= 2]
            if valid:
                xs = [point[0] for point in valid]
                ys = [point[1] for point in valid]
                coordinates[road_id] = (sum(ys) / len(ys), sum(xs) / len(xs))

    roads["latitude"] = roads["road_id"].astype(str).map(
        lambda value: coordinates.get(value, (pd.NA, pd.NA))[0]
    )
    roads["longitude"] = roads["road_id"].astype(str).map(
        lambda value: coordinates.get(value, (pd.NA, pd.NA))[1]
    )
    return roads


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return re.sub(r"[\[\]'\"]", "", text).strip()


def normalize_road_features(area: str, roads: pd.DataFrame) -> pd.DataFrame:
    """Rename and select a consistent road-feature subset."""
    roads = add_representative_coordinates(area, roads)
    frame = pd.DataFrame()
    frame["road_id"] = roads["road_id"].astype(str)
    frame["study_area"] = area
    frame["road_name"] = roads["name"].map(clean_text) if "name" in roads else ""
    frame["latitude"] = roads["latitude"]
    frame["longitude"] = roads["longitude"]
    frame["road_length_m"] = roads["length"] if "length" in roads else pd.NA
    frame["road_type"] = roads["highway"].map(clean_text) if "highway" in roads else pd.NA
    frame["lanes"] = roads["lanes"].map(clean_text) if "lanes" in roads else pd.NA
    frame["maxspeed"] = roads["maxspeed"].map(clean_text) if "maxspeed" in roads else pd.NA
    frame["oneway"] = roads["oneway"] if "oneway" in roads else pd.NA
    frame["reversed"] = roads["reversed"] if "reversed" in roads else pd.NA
    frame["road_width_m"] = roads["width"] if "width" in roads else pd.NA
    frame["estimated_width_m"] = roads["est_width"] if "est_width" in roads else pd.NA
    frame["bridge"] = roads["bridge"] if "bridge" in roads else pd.NA
    frame["tunnel"] = roads["tunnel"] if "tunnel" in roads else pd.NA

    terrain_columns = [
        "elevation_min_m", "elevation_max_m", "elevation_mean_m",
        "slope_min_deg", "slope_max_deg", "slope_mean_deg",
    ]
    for column in terrain_columns:
        frame[column] = roads[column] if column in roads else pd.NA

    land_columns = [
        "tree_percentage", "shrub_percentage", "grass_percentage",
        "cropland_percentage", "builtup_percentage", "bare_percentage",
        "snow_ice_percentage", "water_percentage", "wetland_percentage",
        "mangroves_percentage", "moss_lichen_percentage",
        "vegetation_percentage", "total_valid_landcover_pixels",
    ]
    for column in land_columns:
        frame[column] = roads[column] if column in roads else pd.NA

    bbmp_columns = [
        "bbmp_distance_m", "bbmp_nearest_location_id",
        "bbmp_vulnerable_distance_m", "bbmp_vulnerable_nearest_location_id",
        "bbmp_flood_prone_distance_m", "bbmp_flood_prone_nearest_location_id",
        "bbmp_low_lying_distance_m", "bbmp_low_lying_nearest_location_id",
        "bbmp_within_50m", "bbmp_within_100m",
        "bbmp_vulnerable_within_50m", "bbmp_vulnerable_within_100m",
        "bbmp_flood_prone_within_50m", "bbmp_flood_prone_within_100m",
        "bbmp_low_lying_within_50m", "bbmp_low_lying_within_100m",
    ]
    for column in bbmp_columns:
        frame[column] = roads[column] if column in roads else pd.NA
    return frame


def engineer_hourly_event_features(area: str, events: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Preserve event definitions and add available hourly soil/rainfall aggregates."""
    frame = events.copy()
    frame["event_start"] = pd.to_datetime(frame["event_start"], errors="coerce")
    frame["event_end"] = pd.to_datetime(frame["event_end"], errors="coerce")

    rename = {
        "duration_hours": "event_duration_hours",
        "total_precipitation_mm": "event_total_precipitation_mm",
        "peak_hourly_rainfall_mm": "event_peak_hourly_precipitation_mm",
        "max_3h_rainfall_mm": "event_max_rolling_3h_mm",
        "max_6h_rainfall_mm": "event_max_rolling_6h_mm",
        "antecedent_24h_rainfall_mm": "event_antecedent_24h_rainfall_mm",
    }
    frame = frame.rename(columns=rename)

    if not hourly.empty and "event_id" in hourly.columns:
        hourly = hourly.copy()
        for timestamp_column in ("timestamp",):
            if timestamp_column in hourly:
                hourly[timestamp_column] = pd.to_datetime(hourly[timestamp_column], errors="coerce")
        numeric = [
            "precipitation_mm", "rain_mm",
            "soil_moisture_0_to_7cm", "soil_moisture_7_to_28cm",
            "rainfall_3h_mm", "rainfall_6h_mm", "rainfall_24h_mm",
        ]
        for column in numeric:
            if column in hourly:
                hourly[column] = pd.to_numeric(hourly[column], errors="coerce")

        aggregates = {}
        for column in ("precipitation_mm", "rain_mm", "soil_moisture_0_to_7cm",
                        "soil_moisture_7_to_28cm", "rainfall_3h_mm",
                        "rainfall_6h_mm", "rainfall_24h_mm"):
            if column in hourly:
                grouped = hourly[hourly["event_id"].notna()].groupby("event_id")[column].agg(["mean", "max"])
                for statistic, suffix in (("mean", "mean"), ("max", "max")):
                    aggregates[f"{column}_{suffix}"] = grouped[statistic]

        for column, series in aggregates.items():
            frame[column] = frame["event_id"].map(series)
    frame["study_area"] = area
    return frame


def build_road_event_candidates(
    area: str,
    roads: pd.DataFrame,
    events: pd.DataFrame,
    road_limit: int = 600,
    event_limit: int = 300,
) -> pd.DataFrame:
    """Create an area-local road × event universe from reproducible diverse subsets."""
    roads = roads.sample(n=min(road_limit, len(roads)), random_state=SEED)
    events = events.sample(n=min(event_limit, len(events)), random_state=SEED + 1)
    roads = roads.drop(columns=["study_area"], errors="ignore").copy()
    events = events.drop(columns=["study_area"], errors="ignore").copy()
    roads["_join_key"] = 1
    events["_join_key"] = 1
    candidates = roads.merge(events, on="_join_key", suffixes=("", "_event")).drop(columns="_join_key")
    candidates["study_area"] = area
    return candidates


def standardize_candidate_types(candidates: pd.DataFrame) -> pd.DataFrame:
    """Keep measurement and proximity fields numeric across areas with missing categories."""
    numeric_columns = [
        "latitude", "longitude", "road_length_m",
        "elevation_min_m", "elevation_max_m", "elevation_mean_m",
        "slope_min_deg", "slope_max_deg", "slope_mean_deg",
        "tree_percentage", "shrub_percentage", "grass_percentage",
        "cropland_percentage", "builtup_percentage", "bare_percentage",
        "snow_ice_percentage", "water_percentage", "wetland_percentage",
        "mangroves_percentage", "moss_lichen_percentage",
        "vegetation_percentage", "total_valid_landcover_pixels",
        "bbmp_distance_m", "bbmp_vulnerable_distance_m",
        "bbmp_flood_prone_distance_m", "bbmp_low_lying_distance_m",
        "bbmp_within_50m", "bbmp_within_100m",
        "bbmp_vulnerable_within_50m", "bbmp_vulnerable_within_100m",
        "bbmp_flood_prone_within_50m", "bbmp_flood_prone_within_100m",
        "bbmp_low_lying_within_50m", "bbmp_low_lying_within_100m",
        "event_duration_hours", "wet_hours", "event_total_precipitation_mm",
        "event_peak_hourly_precipitation_mm", "event_max_rolling_3h_mm",
        "event_max_rolling_6h_mm", "event_antecedent_24h_rainfall_mm",
        "soil_moisture_0_to_7cm_mean", "soil_moisture_7_to_28cm_mean",
    ]
    for column in numeric_columns:
        if column in candidates:
            candidates[column] = pd.to_numeric(candidates[column], errors="coerce")
    for column in (
        "road_id", "event_id", "road_name", "road_type", "lanes", "maxspeed",
        "bbmp_nearest_location_id", "bbmp_vulnerable_nearest_location_id",
        "bbmp_flood_prone_nearest_location_id", "bbmp_low_lying_nearest_location_id",
    ):
        if column in candidates:
            candidates[column] = candidates[column].astype("string")
    return candidates


def sample_pilot(candidates: pd.DataFrame, target_rows: int = TARGET_ROWS) -> pd.DataFrame:
    """Sample evenly across events within each area to retain temporal diversity."""
    sampled_areas = []
    base = target_rows // len(AREAS)
    area_remainder = target_rows % len(AREAS)

    for area_index, area in enumerate(AREAS):
        area_candidates = candidates[candidates["study_area"] == area]
        area_target = base + (1 if area_index < area_remainder else 0)
        if area_candidates.empty:
            continue

        event_ids = area_candidates["event_id"].drop_duplicates().to_numpy()
        if len(event_ids) == 0:
            continue
        per_event, remainder = divmod(area_target, len(event_ids))
        rng = np.random.default_rng(SEED + area_index)
        extra_events = set(rng.choice(event_ids, size=min(remainder, len(event_ids)), replace=False))
        event_samples = []
        for event_index, (event_id, group) in enumerate(
            area_candidates.groupby("event_id", sort=True)
        ):
            requested = per_event + (1 if event_id in extra_events else 0)
            count = min(requested, len(group))
            if count:
                event_samples.append(
                    group.sample(
                        n=count,
                        random_state=SEED + area_index * 1000 + event_index,
                    )
                )
        if event_samples:
            sampled_areas.append(pd.concat(event_samples, ignore_index=True))

    if not sampled_areas:
        raise ValueError("No road-event combinations were available for sampling.")
    sampled = pd.concat(sampled_areas, ignore_index=True)
    return sampled.drop_duplicates(subset=["study_area", "road_id", "event_id"], keep="first")


def normalize_features(frame: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Robustly map each risk input to 0–1, preserving missing values."""
    normalized = pd.DataFrame(index=frame.index)
    parameters: Dict[str, Dict[str, float]] = {}
    for feature, weight in RISK_WEIGHTS["feature_weights"].items():
        if feature not in frame.columns or weight <= 0:
            continue
        values = pd.to_numeric(frame[feature], errors="coerce")
        if feature.endswith("_within_50m") or feature.endswith("_within_100m"):
            scaled = values.where(values.isna(), values.clip(0, 1))
            valid = values.dropna()
            low, high = 0.0, 1.0
            constant = valid.nunique() <= 1
            if constant:
                scaled = values.where(values.isna(), np.nan)
        else:
            valid = values.dropna()
            if valid.empty:
                normalized[feature] = np.nan
                parameters[feature] = {
                    "lower_percentile_05": None,
                    "upper_percentile_95": None,
                    "constant_feature": True,
                }
                continue
            low = float(valid.quantile(0.05))
            high = float(valid.quantile(0.95))
            constant = high <= low
            if constant:
                scaled = values.where(values.isna(), np.nan)
            else:
                scaled = ((values.clip(lower=low, upper=high) - low) / (high - low))
        direction = RISK_WEIGHTS["risk_direction"][feature]
        if direction in ("lower_is_higher_risk", "closer_is_higher_risk"):
            scaled = 1.0 - scaled
        normalized[feature] = scaled
        parameters[feature] = {
            "lower_percentile_05": low,
            "upper_percentile_95": high,
            "constant_feature": bool(constant),
        }
    return normalized, parameters


def calculate_feature_contributions(normalized: pd.DataFrame) -> pd.DataFrame:
    """Return weighted per-feature risk contributions."""
    contributions = pd.DataFrame(index=normalized.index)
    for feature, weight in RISK_WEIGHTS["feature_weights"].items():
        if feature in normalized.columns:
            contributions[feature] = normalized[feature] * weight
    return contributions


def calculate_weighted_risk_score(contributions: pd.DataFrame) -> pd.Series:
    """Aggregate features within groups, then aggregate available groups."""
    group_features = {
        "rainfall": [
            "event_total_precipitation_mm", "event_peak_hourly_precipitation_mm",
            "event_max_rolling_3h_mm", "event_max_rolling_6h_mm",
            "event_antecedent_24h_rainfall_mm", "event_duration_hours",
            "soil_moisture_0_to_7cm_mean", "soil_moisture_7_to_28cm_mean",
        ],
        "terrain": [
            "elevation_mean_m", "elevation_min_m", "elevation_max_m",
            "slope_mean_deg", "slope_min_deg", "slope_max_deg",
        ],
        "land_cover": [
            "builtup_percentage", "vegetation_percentage", "water_percentage",
            "cropland_percentage",
        ],
        "bbmp_vulnerability": [
            "bbmp_vulnerable_distance_m", "bbmp_flood_prone_distance_m",
            "bbmp_low_lying_distance_m", "bbmp_distance_m",
            "bbmp_within_50m", "bbmp_within_100m",
            "bbmp_vulnerable_within_50m", "bbmp_vulnerable_within_100m",
        ],
    }

    group_scores = pd.DataFrame(index=contributions.index)
    for group, features in group_features.items():
        present = [feature for feature in features if feature in contributions.columns]
        if not present:
            continue
        weighted_values = contributions[present]
        available_weights = weighted_values.notna().mul(
            pd.Series(RISK_WEIGHTS["feature_weights"])[present], axis="columns"
        ).sum(axis=1)
        group_scores[group] = weighted_values.sum(axis=1, min_count=1).div(
            available_weights.replace(0, np.nan)
        )

    group_weights = pd.Series(RISK_WEIGHTS["group_weights"])
    usable_groups = [group for group in group_scores.columns if group in group_weights]
    weights = group_weights[usable_groups]
    denominator = group_scores[usable_groups].notna().mul(weights, axis="columns").sum(axis=1)
    scores = group_scores[usable_groups].mul(weights, axis="columns").sum(axis=1, min_count=1)
    return scores.div(denominator.replace(0, np.nan)).clip(0, 1)


def classify_risk(scores: pd.Series) -> Tuple[pd.Series, float]:
    """Apply one globally calibrated quantile threshold to rounded scores."""
    valid = scores.dropna()
    if valid.empty:
        raise ValueError("Risk scoring produced no valid values.")
    threshold = round(float(valid.quantile(RISK_THRESHOLD_PERCENTILE)), 3)
    rounded_scores = scores.round(3)
    return (rounded_scores >= threshold).astype("int8"), threshold


def validate_dataset(frame: pd.DataFrame, threshold: float | None = None) -> None:
    """Fail loudly on malformed scores, labels, or duplicate road-event pairs."""
    if frame.empty:
        raise ValueError("No road-event records were produced.")
    if "waterlogging_risk_score" not in frame or "waterlogged" not in frame:
        raise ValueError("Risk score or waterlogged target is missing.")
    if frame.columns.get_loc("waterlogged") != frame.columns.get_loc("waterlogging_risk_score") + 1:
        raise ValueError("waterlogged must immediately follow waterlogging_risk_score.")
    score = pd.to_numeric(frame["waterlogging_risk_score"], errors="coerce")
    if score.isna().any() or not score.between(0, 1).all():
        raise ValueError("Risk scores must be non-missing values between 0 and 1.")
    if not set(frame["waterlogged"].dropna().unique()).issubset({0, 1}):
        raise ValueError("waterlogged contains a value outside {0, 1}")
    if frame["waterlogged"].isna().any():
        raise ValueError("waterlogged contains missing values")
    if threshold is not None and not (
        frame["waterlogged"].astype(int).to_numpy()
        == (score.to_numpy() >= threshold).astype(int)
    ).all():
        raise ValueError("waterlogged does not match the documented risk-score threshold.")
    duplicate_count = frame.duplicated(subset=["study_area", "road_id", "event_id"]).sum()
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate road-event combinations")
    missing_areas = set(AREAS) - set(frame["study_area"].unique())
    if missing_areas:
        logging.warning("Study areas absent from valid pilot data: %s", sorted(missing_areas))


def build_feature_metadata(dataset: pd.DataFrame) -> pd.DataFrame:
    """Describe each output column and mark predictor eligibility."""
    descriptions = {
        "study_area": "Study-area name.",
        "road_id": "Unique road-segment identifier.",
        "road_name": "Road name as supplied by OSM.",
        "latitude": "Representative road-segment centroid latitude in WGS-84.",
        "longitude": "Representative road-segment centroid longitude in WGS-84.",
        "road_length_m": "Road-segment length in metres.",
        "road_type": "OSM highway classification.",
        "lanes": "Reported road lane count or lane string.",
        "maxspeed": "Reported maximum speed.",
        "oneway": "OSM one-way indicator.",
        "reversed": "OSM edge reversal indicator.",
        "road_width_m": "Reported road width in metres.",
        "estimated_width_m": "Estimated road width in metres.",
        "bridge": "Bridge attribute.",
        "tunnel": "Tunnel attribute.",
        "waterlogged": "Binary target: 1 = waterlogged, 0 = not waterlogged.",
        "event_id": "Rainfall-event identifier.",
        "event_start": "Rainfall-event start timestamp.",
        "event_end": "Rainfall-event end timestamp.",
        "event_duration_hours": "Event duration in hours.",
        "wet_hours": "Count of rainfall event hours meeting the existing event-definition rainfall threshold.",
        "event_total_precipitation_mm": "Existing event total precipitation in millimetres.",
        "event_peak_hourly_precipitation_mm": "Maximum hourly precipitation in the event, millimetres.",
        "event_max_rolling_3h_mm": "Maximum existing rolling 3-hour rainfall total.",
        "event_max_rolling_6h_mm": "Maximum existing rolling 6-hour rainfall total.",
        "event_antecedent_24h_rainfall_mm": "Existing preceding 24-hour rainfall total.",
        "soil_moisture_0_to_7cm_mean": "Mean hourly soil moisture in the 0–7 cm layer during the event.",
        "soil_moisture_7_to_28cm_mean": "Mean hourly soil moisture in the 7–28 cm layer during the event.",
        "waterlogging_risk_score": "Weighted environmental risk index, rounded to three decimals.",
        "waterlogged": "Binary class from the global risk-score threshold.",
    }
    identifier_columns = {
        "road_id", "event_id", "bbmp_nearest_location_id",
        "bbmp_vulnerable_nearest_location_id", "bbmp_flood_prone_nearest_location_id",
        "bbmp_low_lying_nearest_location_id",
    }
    excluded_columns = identifier_columns | {"waterlogged", "waterlogging_risk_score"}
    rows = []
    for column in dataset.columns:
        suitable = column not in excluded_columns
        reason = ""
        if column == "waterlogged":
            reason = "Target variable."
        elif column == "waterlogging_risk_score":
            reason = "Deterministically derived from the environmental inputs and used to create the target; exclude to avoid target leakage."
        elif column in identifier_columns:
            reason = "Identifier only; exclude from model predictors."

        if column in identifier_columns:
            data_type = "identifier"
        elif column in ("event_start", "event_end"):
            data_type = "datetime"
        elif pd.api.types.is_bool_dtype(dataset[column]):
            data_type = "boolean"
        elif pd.api.types.is_integer_dtype(dataset[column]):
            data_type = "integer"
        elif pd.api.types.is_numeric_dtype(dataset[column]):
            data_type = "float"
        else:
            data_type = "categorical"

        if column in ("road_id", "road_name", "road_length_m", "road_type", "latitude",
                      "longitude", "lanes", "maxspeed", "oneway", "reversed"):
            feature_group = "Identification and spatial"
        elif "elevation" in column or "slope" in column:
            feature_group = "Terrain"
        elif "percentage" in column or column == "total_valid_landcover_pixels":
            feature_group = "Land cover"
        elif column.startswith("bbmp_"):
            feature_group = "BBMP vulnerability and proximity"
        elif column.startswith("event_") or column.startswith("soil_moisture") or column == "wet_hours":
            feature_group = "Rainfall event"
        elif column in ("waterlogging_risk_score", "waterlogged"):
            feature_group = "Derived risk and target"
        else:
            feature_group = "Identification and spatial"

        rows.append({
            "column_name": column,
            "description": descriptions.get(column, f"Area-specific source field: {column}."),
            "data_type": data_type,
            "feature_group": feature_group,
            "suitable_as_model_predictor": "Yes" if suitable else "No",
            "reason_if_excluded": reason,
        })
    return pd.DataFrame(rows)


def save_outputs(
    dataset: pd.DataFrame,
    summary: Dict[str, object],
    metadata: pd.DataFrame,
    weights: Dict[str, object],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_dataset = dataset.copy()
    csv_dataset["waterlogging_risk_score"] = csv_dataset["waterlogging_risk_score"].map(
        lambda value: f"{float(value):.3f}"
    )
    csv_dataset.to_csv(OUTPUT_DIR / "final_training_dataset.csv", index=False)
    with (OUTPUT_DIR / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    metadata.to_csv(OUTPUT_DIR / "feature_metadata.csv", index=False)
    with (OUTPUT_DIR / "risk_score_weights.json").open("w", encoding="utf-8") as handle:
        json.dump(weights, handle, indent=2)


def main() -> None:
    configure_logging()
    logging.info("Project root: %s", ROOT)
    area_candidates: List[pd.DataFrame] = []

    for area in AREAS:
        logging.info("Loading and validating %s", area)
        inputs = load_area_inputs(area)
        roads = normalize_road_features(area, inputs["roads"])
        events = engineer_hourly_event_features(area, inputs["events"], inputs["hourly"])
        candidates = standardize_candidate_types(
            build_road_event_candidates(area, roads, events)
        )
        area_candidates.append(candidates)
        logging.info(
            "%s: %s sampled roads × %s sampled events = %s candidate pairs",
            area,
            candidates["road_id"].nunique(),
            candidates["event_id"].nunique(),
            len(candidates),
        )

    candidate_columns = list(dict.fromkeys(
        column for area_frame in area_candidates for column in area_frame.columns
    ))
    nonempty_area_candidates = [
        area_frame.drop(columns=area_frame.columns[area_frame.isna().all()])
        for area_frame in area_candidates
    ]
    candidates = pd.concat(nonempty_area_candidates, ignore_index=True).reindex(columns=candidate_columns)
    if candidates.duplicated(subset=["study_area", "road_id", "event_id"]).any():
        raise ValueError("Duplicate road-event combinations exist before pilot sampling.")

    redundant_columns = [
        "road_width_m", "estimated_width_m", "bridge", "tunnel",
        "tree_percentage", "shrub_percentage", "grass_percentage",
        "cropland_percentage", "bare_percentage", "snow_ice_percentage",
        "wetland_percentage", "mangroves_percentage", "moss_lichen_percentage",
        "precipitation_mm_mean", "precipitation_mm_max",
        "rain_mm_mean", "rain_mm_max",
        "soil_moisture_0_to_7cm_max", "soil_moisture_7_to_28cm_max",
        "rainfall_3h_mm_mean", "rainfall_3h_mm_max",
        "rainfall_6h_mm_mean", "rainfall_6h_mm_max",
        "rainfall_24h_mm_mean", "rainfall_24h_mm_max",
    ]
    candidates = candidates.drop(columns=[column for column in redundant_columns if column in candidates.columns])

    logging.info("Normalizing risk inputs and calculating feature contributions")
    normalized, normalization_parameters = normalize_features(candidates)
    contributions = calculate_feature_contributions(normalized)
    candidates["waterlogging_risk_score"] = calculate_weighted_risk_score(contributions).round(3)

    # Sampling uses the completed road-event scores, then one global threshold is fit.
    dataset = sample_pilot(candidates)
    dataset["waterlogged"], threshold = classify_risk(dataset["waterlogging_risk_score"])
    dataset = dataset.drop(columns=[
        "label_source_type", "label_confidence", "observation_id", "label_reason",
    ], errors="ignore")

    # Keep the score and its deterministic binary class adjacent at the end.
    dataset = dataset.drop(columns=["waterlogging_risk_score", "waterlogged"], errors="ignore")
    dataset["waterlogging_risk_score"] = (
        candidates.set_index(["study_area", "road_id", "event_id"])["waterlogging_risk_score"]
        .reindex(pd.MultiIndex.from_frame(dataset[["study_area", "road_id", "event_id"]]))
        .to_numpy()
    )
    dataset["waterlogged"] = (dataset["waterlogging_risk_score"] >= threshold).astype("int8")

    validate_dataset(dataset, threshold)
    metadata = build_feature_metadata(dataset)

    area_counts = dataset.groupby("study_area").size().astype(int).to_dict()
    positive = int((dataset["waterlogged"] == 1).sum())
    negative = int((dataset["waterlogged"] == 0).sum())
    class_by_area = {}
    for area, group in dataset.groupby("study_area"):
        positives = int((group["waterlogged"] == 1).sum())
        class_by_area[area] = {
            "positive": positives,
            "negative": int(len(group) - positives),
            "positive_percent": round(positives / len(group) * 100, 2),
            "negative_percent": round((len(group) - positives) / len(group) * 100, 2),
        }
    risk_description = dataset["waterlogging_risk_score"].describe()

    missing_summary = (
        dataset.isna().sum().sort_values(ascending=False)
        .loc[lambda values: values > 0]
        .to_dict()
    )

    summary = {
        "total_rows": int(len(dataset)),
        "total_columns": int(len(dataset.columns)),
        "rows_per_study_area": area_counts,
        "positive_labels": positive,
        "negative_labels": negative,
        "positive_percent": round(positive / len(dataset) * 100, 2),
        "negative_percent": round(negative / len(dataset) * 100, 2),
        "class_distribution_by_study_area": class_by_area,
        "risk_score_distribution": {
            "minimum": round(float(risk_description["min"]), 3),
            "maximum": round(float(risk_description["max"]), 3),
            "mean": round(float(risk_description["mean"]), 3),
            "median": round(float(risk_description["50%"]), 3),
            "standard_deviation": round(float(risk_description["std"]), 3),
        },
        "classification_threshold": threshold,
        "classification_rule": "waterlogged = 1 when waterlogging_risk_score >= global 80th-percentile threshold; otherwise 0.",
        "unique_road_count": int(dataset[["study_area", "road_id"]].drop_duplicates().shape[0]),
        "unique_rainfall_event_count": int(dataset[["study_area", "event_id"]].drop_duplicates().shape[0]),
        "duplicate_road_event_checks": {
            "duplicate_combinations": int(dataset.duplicated(subset=["study_area", "road_id", "event_id"]).sum()),
            "fully_duplicate_rows": int(dataset.duplicated().sum()),
        },
        "missing_value_summary": missing_summary,
        "sampling_method": "Sample up to 600 roads and 300 events per area, form area-local road-event pairs, then sample approximately equally across events within each area.",
        "sampling_random_seed": SEED,
        "risk_scoring_formula": "For each varying feature, map to [0,1] using clipped 5th/95th percentile min-max normalization (reverse for inverse-risk directions). Constant or missing features are omitted. Within each feature group, compute the available-feature weighted mean; combine available group scores using the configured group weights renormalized to sum to 1. Missing inputs remain missing and are omitted from the weighted denominator.",
        "risk_feature_weights": RISK_WEIGHTS["feature_weights"],
        "risk_group_weights": RISK_WEIGHTS["group_weights"],
        "normalization_parameters": normalization_parameters,
        "data_quality_warnings": [
            "BBMP land-cover water percentage describes mapped water/land-cover class, not observed floodwater.",
            "Gridded rainfall is not claimed to be street-level measurement.",
            "Risk score and binary class are a transparent heuristic index, not observed waterlogging ground truth.",
            "Missing environmental features are omitted and available weights are renormalized; missing source measurements remain null.",
            "Risk inputs with no variation in the source candidate pool are omitted from scoring; see normalization_parameters.",
        ],
        "recommended_future_splitting": (
            "Use GroupKFold or event holdout by event_id and event_start time "
            "(forward-chaining time splits). Also consider spatial grouping by "
            "road_id or road corridor so repeated segments do not leak across splits."
        ),
    }

    weights_document = {
        "feature_groups": RISK_WEIGHTS["group_weights"],
        "individual_feature_weights": RISK_WEIGHTS["feature_weights"],
        "normalization_method": "Per-feature clipped min-max scaling using candidate-pool 5th and 95th percentiles; binary proximity indicators use supplied 0/1 values; constant and missing features are omitted from the applicable weighted denominator.",
        "risk_direction": RISK_WEIGHTS["risk_direction"],
        "classification_threshold": threshold,
        "classification_threshold_method": "Global 80th percentile of sampled risk scores, rounded to three decimals; identical threshold for every study area.",
        "assumptions": [
            "Lower elevation and lower slope can increase accumulation potential.",
            "Higher built-up and mapped-water percentages are treated as increasing risk; vegetation is treated as mitigating risk.",
            "Closer BBMP vulnerability/flood-prone/low-lying locations increase the index.",
            "Unavailable features are not imputed; the remaining available feature weights are renormalized within their group and across available groups.",
            "The risk score is a heuristic index, not an observed flood probability or verified ground-truth label.",
        ],
    }

    save_outputs(dataset, summary, metadata, weights_document)

    reloaded = pd.read_csv(OUTPUT_DIR / "final_training_dataset.csv", low_memory=False)
    validate_dataset(reloaded, threshold)
    if not reloaded["waterlogging_risk_score"].map(
        lambda value: len(f"{float(value):.3f}".split(".")[1]) == 3
    ).all():
        raise ValueError("Risk scores are not serialized to three decimal places.")

    risk = reloaded["waterlogging_risk_score"]
    print("\nFinal dataset report")
    print(f"Rows / columns: {len(reloaded)} / {len(reloaded.columns)}")
    print("Rows per study area:", reloaded.groupby("study_area").size().to_dict())
    print(f"Positive / negative: {int((reloaded['waterlogged'] == 1).sum())} / {int((reloaded['waterlogged'] == 0).sum())}")
    print(f"Positive / negative percent: {summary['positive_percent']}% / {summary['negative_percent']}%")
    print(f"Risk min / max: {risk.min():.3f} / {risk.max():.3f}")
    print(f"Risk mean / median: {risk.mean():.3f} / {risk.median():.3f}")
    print(f"Classification threshold: {threshold:.3f}")
    print(
        "Unique roads / rainfall events:",
        reloaded[["study_area", "road_id"]].drop_duplicates().shape[0],
        "/",
        reloaded[["study_area", "event_id"]].drop_duplicates().shape[0],
    )
    print("Class distribution by study area:", class_by_area)
    print(f"Duplicate road-event combinations: {reloaded.duplicated(['study_area', 'road_id', 'event_id']).sum()}")
    for filename in (
        "final_training_dataset.csv", "dataset_summary.json",
        "feature_metadata.csv", "risk_score_weights.json",
    ):
        print(f"Generated: {OUTPUT_DIR / filename}")


if __name__ == "__main__":
    main()
