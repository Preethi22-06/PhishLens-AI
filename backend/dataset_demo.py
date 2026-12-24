
import pandas as pd

# Sample URL feature data
data = [
    {
        "url_length": 23,
        "dot_count": 2,
        "hyphen_count": 0,
        "https_used": 1,
        "has_ip": 0,
        "subdomain_count": 1,
        "label": 0
    },
    {
        "url_length": 39,
        "dot_count": 2,
        "hyphen_count": 1,
        "https_used": 0,
        "has_ip": 0,
        "subdomain_count": 1,
        "label": 1
    },
    {
        "url_length": 45,
        "dot_count": 3,
        "hyphen_count": 2,
        "https_used": 0,
        "has_ip": 1,
        "subdomain_count": 0,
        "label": 1
    }
]

# Convert Python list into DataFrame
df = pd.DataFrame(data)

print("Our Dataset:")
print(df)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())
