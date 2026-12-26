from pathlib import Path
import pandas as pd

from urllib.parse import urlsplit

from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"

# Load datasets
df = pd.read_csv(DATA_PATH)

raw_df = pd.read_csv(RAW_PATH)
raw_df = raw_df.drop_duplicates(subset=["URL"])
raw_df = raw_df.reset_index(drop=True)

if len(df) != len(raw_df):
    raise ValueError("Dataset row counts do not match!")

# Extract hostnames
groups = raw_df["URL"].apply(
    lambda url: urlsplit(str(url).strip()).hostname
)

if groups.isna().any():
    raise ValueError("Some URLs have missing hostnames!")

# Separate features and labels
X = df.drop(columns=["label"])
y = df["label"]

# Create 5-fold grouped cross-validation
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracy_scores = []
precision_scores = []
recall_scores = []
f1_scores = []

# Run cross-validation
for fold, (train_idx, test_idx) in enumerate(
    splitter.split(X, y, groups),
    start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy_scores.append(
        accuracy_score(y_test, y_pred)
    )

    precision_scores.append(
        precision_score(y_test, y_pred, pos_label=1)
    )

    recall_scores.append(
        recall_score(y_test, y_pred, pos_label=1)
    )

    f1_scores.append(
        f1_score(y_test, y_pred, pos_label=1)
    )

    print(f"\nFold {fold}")
    print("Accuracy:", round(accuracy_scores[-1], 4))
    print("Precision:", round(precision_scores[-1], 4))
    print("Recall:", round(recall_scores[-1], 4))
    print("F1-score:", round(f1_scores[-1], 4))

# Final average
print("\n========== AVERAGE RESULTS ==========")

print("Accuracy:", sum(accuracy_scores) / 5)
print("Precision:", sum(precision_scores) / 5)
print("Recall:", sum(recall_scores) / 5)
print("F1-score:", sum(f1_scores) / 5)