
import pandas as pd
from urllib.parse import urlsplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("data/processed/phishing_features.csv")

X = df.drop(columns=["label", "https_used"])
y = df["label"]

# Load original URLs to create domain groups
raw_df = pd.read_csv("data/raw/phiusiil.csv")

# Remove duplicate URLs to match the processed dataset
raw_df = raw_df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

# Check whether both datasets have matching row counts
if len(df) != len(raw_df):
    raise ValueError("Processed and raw datasets are not aligned!")

# Extract hostname from each original URL
groups = raw_df["URL"].apply(
    lambda url: (urlsplit(str(url).strip()).hostname or "").lower()
)
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

accuracy = []
precision = []
recall = []
f1 = []

for train_index, test_index in cv.split(X, y, groups):

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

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

print("Results WITHOUT https_used:")
print("Accuracy:", sum(accuracy) / 5)
print("Precision:", sum(precision) / 5)
print("Recall:", sum(recall) / 5)
print("F1-score:", sum(f1) / 5)
