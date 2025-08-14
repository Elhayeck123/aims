from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import pytesseract
import numpy as np
import cv2
import io
import re
import os

app = FastAPI()

# Serve static files (e.g., /static/sample.png)
static_dir = "."
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/manifest.json")
def serve_manifest():
    return FileResponse("/app/manifest.json", media_type="application/json")

def postprocess_text(text: str) -> str:
    # Remove line breaks, cleanup extra symbols and spacing
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'[\\|/]', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,;:\'-]', '', text)
    text = re.sub(r'\s{2,}', ' ', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1. \2', text)
    return text.strip()

@app.post("/extract")
async def extract_text(file: UploadFile = File(...)):
    try:
        # 🧠 Validate image file type
        print(f"[INFO] Incoming file type: {file.content_type}")
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")

        # 📥 Read image file
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 🎨 Preprocess with OpenCV
        img_cv = np.array(image)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
        img_cv = cv2.resize(img_cv, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        img_cv = cv2.fastNlMeansDenoising(img_cv, h=10)
        img_cv = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 31, 8)

        # 🧠 OCR with Tesseract
        extracted_text = pytesseract.image_to_string(img_cv)

        # 🧼 Clean the output
        cleaned_text = postprocess_text(extracted_text)

        if not cleaned_text:
            return JSONResponse(content={"extracted_text": "No text detected. Please send a clearer image."})

        print("[OCR SUCCESS] Characters extracted:", len(cleaned_text))
        return JSONResponse(content={"extracted_text": cleaned_text})

    except Exception as e:
        print("[ERROR] OCR failed:", str(e))
        raise HTTPException(status_code=500, detail=f"Image processing failed: {str(e)}")
