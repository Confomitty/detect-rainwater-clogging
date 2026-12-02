
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "final"

files = {
    "TRAIN": "train.csv",
    "VALIDATION": "validation.csv",
    "TEST": "test.csv"
}

for name, filename in files.items():

    df = pd.read_csv(DATA / filename)

    print(f"\n========== {name} ==========")

    print("\nClass distribution:")
    print(df["waterlogged"].value_counts())

    print("\nClass percentages:")
    print(
        (df["waterlogged"].value_counts(normalize=True) * 100)
        .round(2)
    )

    print("\nStudy area distribution:")
    print(df["study_area"].value_counts())

    print("\nUnique rainfall events:")
    print(df.groupby("study_area")["event_id"].nunique())
