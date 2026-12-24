
from pathlib import Path
import pandas as pd

from url_features import extract_features

# Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load original dataset
df = pd.read_csv(RAW_PATH)

# Remove duplicate URLs
df = df.drop_duplicates(subset=["URL"])
df = df.reset_index(drop=True)

# Extract our six URL features
feature_rows = []

for url in df["URL"]:
    try:
        features = extract_features(url)
        feature_rows.append(features)
    except (ValueError, TypeError):
        feature_rows.append(None)

# Keep only successfully extracted records
valid_indices = [
    i for i, row in enumerate(feature_rows)
    if row is not None
]

X = pd.DataFrame(
    [feature_rows[i] for i in valid_indices]
)

# Convert original labels:
# 0 = phishing, 1 = legitimate
# Our project convention:
# 1 = phishing, 0 = legitimate
y = (1 - df.loc[valid_indices, "label"]).reset_index(drop=True)

# Combine features and labels
processed_df = X.copy()
processed_df["label"] = y

# Save processed dataset
output_path = PROCESSED_DIR / "phishing_features.csv"
processed_df.to_csv(output_path, index=False)

print("Feature extraction completed!")
print("Processed dataset shape:", processed_df.shape)
print("\nFeature columns:")
print(X.columns.tolist())
print("\nLabel distribution:")
print(y.value_counts().sort_index())
print("\nSaved to:", output_path)
