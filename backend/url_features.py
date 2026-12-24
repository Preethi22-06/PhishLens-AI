
from urllib.parse import urlsplit
import ipaddress


def extract_features(url):

    # Remove unnecessary spaces
    url = url.strip()

    # Add a scheme if the user didn't provide one
    if "://" not in url:
        url = "https://" + url

    # Parse the URL into its components
    parsed_url = urlsplit(url)

    # Extract the hostname
    hostname = parsed_url.hostname

    if not hostname:
        raise ValueError("Invalid URL: hostname is missing")

    hostname = hostname.lower()

    # Check whether hostname is an IP address
    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    # Count subdomains
    if has_ip:
        subdomain_count = 0
    else:
        parts = hostname.split(".")
        subdomain_count = max(0, len(parts) - 2)

    # Extract features
    features = {
        "url_length": len(url),
        "dot_count": hostname.count("."),
        "hyphen_count": hostname.count("-"),
        "https_used": int(parsed_url.scheme == "https"),
        "has_ip": has_ip,
        "subdomain_count": subdomain_count
    }

    return features


# Test our function
test_url = "http://login-secure.example.com/account"

result = extract_features(test_url)

print("URL:", test_url)
print("\nExtracted Features:")

for feature, value in result.items():
    print(feature, ":", value)
