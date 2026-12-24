
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create the raw data directory
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Download the PhiUSIIL dataset from UCI
print("Downloading PhiUSIIL dataset...")

dataset = fetch_ucirepo(id=967)

# Combine features and target labels
df = pd.concat(
    [dataset.data.features, dataset.data.targets],
    axis=1
)

# Save the original dataset
output_path = DATA_DIR / "phiusiil.csv"
df.to_csv(output_path, index=False)

print("\nDownload completed!")
print("Dataset shape:", df.shape)
print("Saved to:", output_path)
print("\nColumn names:")
print(df.columns.tolist())
