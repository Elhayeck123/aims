
# Universal Translator AIM

Hybrid translator combining Groq OSS (120B/20B) for fluency/idioms with NLLB-200 for 200+ languages & scripts.
Endpoints: /translate, /batch, /health, /health/groq, /health/nllb

## Quickstart
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env  # fill GROQ_API_KEY
uvicorn main:app --host 0.0.0.0 --port 9005 --reload
