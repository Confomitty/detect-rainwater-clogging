import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "final"
MODEL_DIR = ROOT / "models"

TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEST_PATH = DATA_DIR / "test.csv"

FEATURES_PATH = ROOT / "model_feature_columns.json"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "waterlogged"
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading datasets...")

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
test = pd.read_csv(TEST_PATH)

for name, df in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test),
]:
    if TARGET not in df.columns:
        raise ValueError(f"{TARGET} column missing from {name} dataset.")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df[TARGET].isna().any():
        raise ValueError(f"Missing or invalid target values in {name} dataset.")

    df[TARGET] = df[TARGET].astype(int)

print(f"Training rows: {len(train)}")
print(f"Validation rows: {len(validation)}")
print(f"Test rows: {len(test)}")


# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

excluded_columns = {
    TARGET,
    "waterlogging_risk_score",
    "road_id",
    "event_id",
    "road_name",
    "event_start",
    "event_end",
    "observation_id",
}

if FEATURES_PATH.exists():
    with open(FEATURES_PATH, "r") as f:
        feature_columns = json.load(f)

    # Support either a list or a dictionary containing the list.
    if isinstance(feature_columns, dict):
        feature_columns = feature_columns.get(
            "features",
            feature_columns.get("feature_columns", [])
        )

    feature_columns = [
        col for col in feature_columns
        if col in train.columns and col not in excluded_columns
    ]
else:
    feature_columns = [
        col for col in train.columns
        if col not in excluded_columns
    ]

# Remove columns that are entirely missing or constant in training.
feature_columns = [
    col for col in feature_columns
    if train[col].notna().any()
    and train[col].nunique(dropna=True) > 1
]

if not feature_columns:
    raise ValueError("No usable predictor columns found.")

print(f"\nSelected {len(feature_columns)} predictors:")
print(feature_columns)

X_train = train[feature_columns].copy()
X_val = validation[feature_columns].copy()
X_test = test[feature_columns].copy()

y_train = train[TARGET]
y_val = validation[TARGET]
y_test = test[TARGET]


# --------------------------------------------------
# 4. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = [
    col for col in feature_columns
    if col not in numeric_features
]

print(f"\nNumeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")


# --------------------------------------------------
# 5. PREPROCESSING PIPELINES
# --------------------------------------------------

def create_preprocessor(scale_numeric):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(transformers=transformers)


# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", create_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", create_preprocessor(scale_numeric=False)),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
}


# --------------------------------------------------
# 7. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1_score": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "confusion_matrix": confusion_matrix(y, predictions).tolist(),
        "classification_report": classification_report(
            y, predictions, zero_division=0, output_dict=True
        )
    }


# --------------------------------------------------
# 8. TRAIN AND COMPARE MODELS
# --------------------------------------------------

results = {}
trained_models = {}

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    val_results = evaluate_model(model, X_val, y_val)

    results[name] = {
        "validation": val_results
    }

    trained_models[name] = model

    print(f"\n{name} validation results:")
    for metric in [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "pr_auc"
    ]:
        print(f"{metric}: {val_results[metric]:.4f}")


# --------------------------------------------------
# 9. SELECT BEST MODEL USING VALIDATION PR-AUC
# --------------------------------------------------

best_model_name = max(
    results,
    key=lambda name: results[name]["validation"]["pr_auc"]
)

best_model = trained_models[best_model_name]

print("\n====================================")
print(f"Selected model: {best_model_name}")
print("====================================")


# --------------------------------------------------
# 10. FINAL TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating selected model on untouched test data...")

test_results = evaluate_model(best_model, X_test, y_test)

results[best_model_name]["test"] = test_results

print("\n========== FINAL TEST RESULTS ==========")

for metric in [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "pr_auc"
]:
    print(f"{metric}: {test_results[metric]:.4f}")

print("\nConfusion Matrix:")
print(np.array(test_results["confusion_matrix"]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_model.predict(X_test),
    zero_division=0
))


# --------------------------------------------------
# 11. SAVE MODELS AND RESULTS
# --------------------------------------------------

for name, model in trained_models.items():

    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        model,
        MODEL_DIR / filename
    )

results_summary = {
    "selected_model": best_model_name,
    "validation_results": {
        name: data["validation"]
        for name, data in results.items()
    },
    "final_test_results": test_results,
    "features_used": feature_columns,
    "training_rows": len(train),
    "validation_rows": len(validation),
    "test_rows": len(test)
}

with open(MODEL_DIR / "model_results.json", "w") as f:
    json.dump(results_summary, f, indent=4)

print("\n====================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("====================================")
print(f"Models saved in: {MODEL_DIR}")
print(f"Results saved in: {MODEL_DIR / 'model_results.json'}")
