import urllib.request
import json

url = "https://zenodo.org/api/records/23037895"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

try:
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        print("Record title:", data.get("metadata", {}).get("title"))
        print("Files:")
        for f in data.get("files", []):
            print(f"  {f.get('key'):45s} : {f.get('size', 0) / (1024*1024):.2f} MB")
except Exception as e:
    print("Error querying Zenodo:", e)
