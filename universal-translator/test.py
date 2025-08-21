import requests

BASE = "http://localhost:9005"

# Test text translation
resp = requests.post(f"{BASE}/translate", json={
    "text": "Bonjour",
    "source_lang": "fr",
    "target_lang": "en"
})
print(resp.json())

# Health check
print(requests.get(f"{BASE}/health").json())
