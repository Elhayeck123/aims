from fastapi import FastAPI, Request
from pydantic import BaseModel
import os, requests
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama3-8b-8192"

class Query(BaseModel):
    message: str

@app.post("/route")
async def route_intent(query: Query):
    message = query.message.strip()

    try:
        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a smart intent router for an AI study assistant.\n"
                        "Analyze the user's message and respond ONLY with one of these intents:\n"
                        "- summarize: if they want to summarize text\n"
                        "- extract_pdf: if they sent a PDF or asked to extract a document\n"
                        "- extract_image: if they sent an image or photo\n"
                        "- ask_llm: for general questions or research\n"
                        "- unknown: if you don't understand\n"
                        "Reply with ONLY the intent name, nothing else."
                    )
                },
                {"role": "user", "content": message}
            ]
        }

        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        res = requests.post(GROQ_API_URL, json=payload, headers=headers)
        intent = res.json()["choices"][0]["message"]["content"].strip().lower()
        return {"intent": intent}
    except Exception as e:
        return {"intent": "unknown", "error": str(e)}

@app.get("/health")
def health_check():
    return {"status": "ok"}
