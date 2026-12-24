
from pathlib import Path
import pandas as pd

# Locate the dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Dataset overview
print("Dataset Shape:", df.shape)

# Check class distribution
print("\nLabel Distribution:")
print(df["label"].value_counts().sort_index())

# Understand label meanings
print("\nLabel Mapping:")
print("0 = Phishing")
print("1 = Legitimate")

# Display sample URLs
print("\nSample URLs:")
print(df[["URL", "label"]].head(5).to_string(index=False))

# Check missing values
print("\nMissing Values:")
print(df[["URL", "label"]].isnull().sum())

# Check duplicate URLs
print("\nDuplicate URLs:", df["URL"].duplicated().sum())
# Remove duplicate URLs
df = df.drop_duplicates(subset=["URL"])

# Reset index
df = df.reset_index(drop=True)

print("\nAfter removing duplicates:")
print("Dataset shape:", df.shape)
print("Remaining duplicates:", df["URL"].duplicated().sum())
# Check class distribution after cleaning
print("\nClass Distribution:")

label_counts = df["label"].value_counts().sort_index()

print(label_counts)

print("\nClass Percentages:")
print(df["label"].value_counts(normalize=True) * 100)