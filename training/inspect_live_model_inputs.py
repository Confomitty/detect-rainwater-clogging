import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "random_forest_tuned.joblib"
TRAIN_FILE = ROOT / "data" / "final" / "train.csv"
LIVE_FILE = (
    ROOT / "data" / "live_data_collection"
    / "live_rainfall_features.csv"
)

print("\n========== MODEL INPUT INSPECTION ==========")

model = joblib.load(MODEL_FILE)

print("\nModel type:")
print(type(model))

print("\nExpected model input features:")

if hasattr(model, "feature_names_in_"):
    model_features = list(model.feature_names_in_)
    for feature in model_features:
        print("-", feature)
else:
    model_features = None
    print("Model does not expose feature_names_in_.")

train = __import__("pandas").read_csv(TRAIN_FILE, nrows=1)
live = __import__("pandas").read_csv(LIVE_FILE, nrows=1)

print("\nTraining dataset columns:")
print(train.columns.tolist())

print("\nLive rainfall feature columns:")
print(live.columns.tolist())

print("\n========== INSPECTION COMPLETE ==========")
