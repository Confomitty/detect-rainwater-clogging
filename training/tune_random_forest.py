import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "final"
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading datasets...")

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "validation.csv")

importance = pd.read_csv(MODELS / "feature_importance.csv")

# Select the 20 most important features
features = importance.head(20)["feature"].tolist()

# Safety check: never use target or generated risk score
excluded = {
    "waterlogged",
    "waterlogging_risk_score",
    "road_id",
    "event_id",
    "road_name",
    "event_start",
    "event_end",
}

features = [
    col for col in features
    if col in train.columns and col not in excluded
]

if len(features) != 20:
    raise ValueError(
        f"Expected 20 usable features, found {len(features)}."
    )

print(f"Using {len(features)} features:")
print(features)

X_train = train[features].copy()
y_train = train["waterlogged"].astype(int)

X_val = validation[features].copy()
y_val = validation["waterlogged"].astype(int)


# --------------------------------------------------
# 3. GROUPS FOR CROSS-VALIDATION
# --------------------------------------------------

if not {"study_area", "event_id"}.issubset(train.columns):
    raise ValueError(
        "study_area and event_id are required for grouped CV."
    )

groups = (
    train["study_area"].astype(str)
    + "_"
    + train["event_id"].astype(str)
)

cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = [
    col for col in features
    if col not in numeric_features
]

transformers = []

if numeric_features:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    transformers.append(
        ("numeric", numeric_pipeline, numeric_features)
    )

if categorical_features:
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers.append(
        ("categorical", categorical_pipeline, categorical_features)
    )

preprocessor = ColumnTransformer(transformers=transformers)


# --------------------------------------------------
# 5. RANDOM FOREST PIPELINE
# --------------------------------------------------

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=1
    ))
])


# --------------------------------------------------
# 6. HYPERPARAMETER SEARCH
# --------------------------------------------------

parameter_grid = {
    "classifier__n_estimators": [200, 300, 500, 700],
    "classifier__max_depth": [10, 15, 20, 30, None],
    "classifier__min_samples_split": [2, 5, 10, 15],
    "classifier__min_samples_leaf": [1, 2, 4, 6],
    "classifier__max_features": ["sqrt", 0.5, 0.8],
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=15,
    scoring="average_precision",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=2,
    refit=True
)

print("\n========== HYPERPARAMETER TUNING ==========")
print("15 parameter combinations × 3 CV folds")
print("This may take a few minutes...")

search.fit(X_train, y_train, groups=groups)

best_model = search.best_estimator_


# --------------------------------------------------
# 7. VALIDATION EVALUATION
# --------------------------------------------------

predictions = best_model.predict(X_val)
probabilities = best_model.predict_proba(X_val)[:, 1]

validation_results = {
    "accuracy": float(accuracy_score(y_val, predictions)),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_val, predictions)
    ),
    "precision": float(
        precision_score(y_val, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_val, predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_val, predictions, zero_division=0)
    ),
    "roc_auc": float(roc_auc_score(y_val, probabilities)),
    "pr_auc": float(
        average_precision_score(y_val, probabilities)
    )
}


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== BEST PARAMETERS ==========")
print(search.best_params_)

print(
    "\nBest cross-validation PR-AUC:",
    round(search.best_score_, 4)
)

print("\n========== TUNED VALIDATION RESULTS ==========")

for metric, value in validation_results.items():
    print(f"{metric}: {value:.4f}")


# --------------------------------------------------
# 9. COMPARE WITH PREVIOUS RESULTS
# --------------------------------------------------

with open(MODELS / "model_results.json") as f:
    old_results = json.load(f)

old_baseline = old_results["validation_results"]["Random Forest"]

ablation = pd.read_csv(MODELS / "feature_ablation_results.csv")
top20_result = ablation[
    ablation["experiment"] == "Top 20 Features"
].iloc[0]

print("\n========== VALIDATION COMPARISON ==========")
print(f"Original RF (37 features): PR-AUC {old_baseline['pr_auc']:.4f}")
print(f"Top 20 RF (default settings): PR-AUC {top20_result['pr_auc']:.4f}")
print(f"Tuned Top 20 RF: PR-AUC {validation_results['pr_auc']:.4f}")


# --------------------------------------------------
# 10. SAVE TUNED MODEL AND RESULTS
# --------------------------------------------------

joblib.dump(
    best_model,
    MODELS / "random_forest_tuned.joblib"
)

tuning_results = {
    "features_used": features,
    "best_parameters": search.best_params_,
    "best_cv_pr_auc": float(search.best_score_),
    "validation_results": validation_results,
    "previous_baseline_validation_pr_auc": float(
        old_baseline["pr_auc"]
    ),
    "top20_default_validation_pr_auc": float(
        top20_result["pr_auc"]
    )
}

with open(MODELS / "tuning_results.json", "w") as f:
    json.dump(tuning_results, f, indent=4)

print("\nTuned model saved:")
print(MODELS / "random_forest_tuned.joblib")
print("\nTuning results saved:")
print(MODELS / "tuning_results.json")

print("\nHYPERPARAMETER TUNING COMPLETED!")
