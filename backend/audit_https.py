from pathlib import Path
import pandas as pd
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil.csv"

df = pd.read_csv(DATA_PATH)

# Convert original labels:
# 0 = phishing, 1 = legitimate
# Project convention: 0 = legitimate, 1 = phishing

df["project_label"] = 1 - df["label"]

def get_original_scheme(url):
    parsed = urlsplit(str(url).strip())
    return parsed.scheme.lower() if parsed.scheme else "missing"

df["original_scheme"] = df["URL"].apply(get_original_scheme)

print("\nOriginal URL schemes by class:")
print(pd.crosstab(
    df["project_label"],
    df["original_scheme"],
    margins=True
))