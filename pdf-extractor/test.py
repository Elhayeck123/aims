import requests

with open("sample.pdf", "rb") as f:
    files = {"file": f}
    response = requests.post("http://localhost:4000/extract", files=files)
    print(response.json())
