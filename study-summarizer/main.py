from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import httpx
import os
from dotenv import load_dotenv
from fastapi.responses import JSONResponse

load_dotenv()

app = FastAPI()
@app.get("/health")
def health_check():
    return JSONResponse(content={"healthy": True}, status_code=200)
    
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama3-8b-8192"  # You can switch to "mixtral-8x7b" if needed

class SummarizeRequest(BaseModel):
    text: str
    session_id: Optional[str] = None

async def claim_session(session_id: str):
    try:
        async with httpx.AsyncClient() as client:
            await client.post("http://localhost:8370/claim", json={"session_id": session_id})
    except Exception as e:
        print(f"Failed to claim session: {e}")

@app.post("/summarize")
async def summarize(req: SummarizeRequest):
    if req.session_id:
        await claim_session(req.session_id)

    prompt = f"Summarize the following text in a clear and concise way:\n\n{req.text}"

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.5
            }
        )
        output = response.json()["choices"][0]["message"]["content"]

    return JSONResponse(content={"summary": output})
