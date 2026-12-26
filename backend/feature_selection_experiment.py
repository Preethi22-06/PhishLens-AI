from pathlib import Path
import pandas as pd

from urllib.parse import urlsplit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"

df = pd.read_csv(DATA_PATH)

raw_df = pd.read_csv(RAW_PATH)
raw_df = raw_df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

groups = raw_df["URL"].apply(
    lambda url: urlsplit(str(url).strip()).hostname
)

X = df.drop(columns=["label"])
y = df["label"]

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

feature_sets = {
    "All six features": X,
    "Without dot_count": X.drop(columns=["dot_count"])
}

for name, features in feature_sets.items():

    accuracy = []
    precision = []
    recall = []
    f1 = []

    for train_idx, test_idx in splitter.split(features, y, groups):

        X_train = features.iloc[train_idx]
        X_test = features.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy.append(accuracy_score(y_test, predictions))
        precision.append(precision_score(y_test, predictions))
        recall.append(recall_score(y_test, predictions))
        f1.append(f1_score(y_test, predictions))

    print(f"\n{name}")
    print("Accuracy:", sum(accuracy) / 5)
    print("Precision:", sum(precision) / 5)
    print("Recall:", sum(recall) / 5)
    print("F1-score:", sum(f1) / 5)