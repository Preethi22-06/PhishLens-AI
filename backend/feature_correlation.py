from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove target column
X = df.drop(columns=["label"])

# Calculate correlation
correlation = X.corr()

print("Feature Correlation Matrix:")
print(correlation.round(3))

# Visualize correlation
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(PROJECT_ROOT / "models" / "feature_correlation.png")

plt.close()