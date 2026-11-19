import os
import sys
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]

# Load token from ~/.env or .env if present
token = os.environ.get("ZINDI_AUTH_TOKEN")
if not token:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("ZINDI_AUTH_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

if not token:
    home_env = Path.home() / ".env"
    if home_env.exists():
        for line in home_env.read_text().splitlines():
            if line.startswith("ZINDI_AUTH_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

COMP_SLUG = "french-embassy-underwater-vessel-noise-challenge"
SUBMIT_URL = f"https://api.zindi.africa/v1/competitions/{COMP_SLUG}/submissions"

print("Checking Zindi submission API endpoint...")
print(f"Target URL: {SUBMIT_URL}")
print(f"Auth token present: {'YES' if token else 'NO'}")

if not token:
    print("\nTo enable 1-click automatic CLI submissions, set ZINDI_AUTH_TOKEN in ~/.env or project .env.")
    sys.exit(0)

csv_path = ROOT / "submissions/sub_champion_v6_spectral_propulsion.csv"
if not csv_path.exists():
    print(f"File not found: {csv_path}")
    sys.exit(1)

print(f"Submitting {csv_path.name}...")
files = {
    "file": (csv_path.name, open(csv_path, "rb"), "text/csv"),
    "comments": (None, "Champion V6 Spectral Propulsion Weighted Physical Estimator")
}
data = {
    "auth_token": token
}
headers = {
    "Authorization": f"Bearer {token}"
}

try:
    resp = requests.post(SUBMIT_URL, data=data, files=files, headers=headers, timeout=60)
    print(f"Status Code: {resp.status_code}")
    print("Response:")
    print(resp.text)
except Exception as e:
    print(f"Request error: {e}")
