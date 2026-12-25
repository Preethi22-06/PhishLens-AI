from pathlib import Path
import pandas as pd

from urllib.parse import urlsplit
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"

# Load processed and original datasets
df = pd.read_csv(DATA_PATH)
raw_df = pd.read_csv(RAW_PATH)

# Match the original dataset order used during preparation
raw_df = raw_df.drop_duplicates(subset=["URL"])
raw_df = raw_df.reset_index(drop=True)

if len(df) != len(raw_df):
    raise ValueError("Dataset row counts do not match!")

# Extract hostname from each original URL
def extract_domain(url):
    parsed = urlsplit(str(url).strip())
    return parsed.hostname

domains = raw_df["URL"].apply(extract_domain)

# Recreate the same train-test split
indices = range(len(df))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# Get domains in each split
train_domains = set(domains.iloc[train_indices].dropna())
test_domains = set(domains.iloc[test_indices].dropna())

# Find overlapping domains
overlap = train_domains.intersection(test_domains)

print("Training unique domains:", len(train_domains))
print("Testing unique domains:", len(test_domains))
print("Overlapping domains:", len(overlap))

print(
    "Percentage of test domains also present in training:",
    round(len(overlap) / len(test_domains) * 100, 2),
    "%"
)