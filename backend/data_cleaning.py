from url_features import extract_features
import pandas as pd

# Sample dataset with data-quality issues
data = {
    "url": [
        "https://www.google.com",
        "http://example-phishing.test",
        "https://www.google.com",
        None,
        "https://www.wikipedia.org"
    ],
    "label": [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# Remove rows with missing values
df = df.dropna()

# Remove duplicate URLs
df = df.drop_duplicates(subset=["url"])

# Reset row numbering
df = df.reset_index(drop=True)

print("\nCleaned Dataset:")
print(df)

print("\nDataset Shape:", df.shape)
print("\nClass Distribution:")
print(df["label"].value_counts())

# Separate features and target

X = df.drop(columns=["url", "label"])
y = df["label"]

print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)

# Extract numerical features from every URL

features_list = df["url"].apply(extract_features)

# Convert extracted features into a DataFrame
X = pd.DataFrame(features_list.tolist())

# Separate labels
y = df["label"]

print("\nExtracted Features:")
print(X)

print("\nTarget Labels:")
print(y)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)