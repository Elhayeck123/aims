import requests

url = "http://localhost:4000/extract"
file_path = "test-image.png"

with open(file_path, "rb") as f:
    files = {"file": (file_path, f, "image/png")}
    response = requests.post(url, files=files)

print(response.json())
