from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.pkl"

# Load trained model
model = joblib.load(MODEL_PATH)

# Get feature importance
importance = model.feature_importances_

# Create a DataFrame
feature_names = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "https_used",
    "has_ip",
    "subdomain_count"
]

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)

# Plot graph
plt.figure(figsize=(9, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("URL Features")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(PROJECT_ROOT / "models" / "feature_importance.png")
plt.close()
# Investigate HTTPS usage by class

df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"
)

print("\nHTTPS usage by class:")
print(pd.crosstab(
    df["label"],
    df["https_used"],
    normalize="index"
))
# Investigate HTTPS usage by class

df = pd.read_csv(
    PROJECT_ROOT / "data" / "processed" / "phishing_features.csv"
)

print("\nHTTPS usage by class:")
print(pd.crosstab(
    df["label"],
    df["https_used"],
    normalize="index"
))