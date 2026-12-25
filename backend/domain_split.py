from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
import pandas as pd

from urllib.parse import urlsplit
from sklearn.model_selection import StratifiedGroupKFold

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

# Extract hostname
def extract_domain(url):
    return urlsplit(str(url).strip()).hostname

groups = raw_df["URL"].apply(extract_domain)

# Separate features and labels
X = df.drop(columns=["label"])
y = df["label"]

# Create domain-based split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Verify domain separation
train_domains = set(groups.iloc[train_idx])
test_domains = set(groups.iloc[test_idx])

overlap = train_domains.intersection(test_domains)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining phishing distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting phishing distribution:")
print(y_test.value_counts(normalize=True))

print("\nOverlapping domains:", len(overlap))
# Train Random Forest
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))