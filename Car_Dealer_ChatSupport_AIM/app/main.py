import os
import re
import time
from typing import List, Optional, Dict, Tuple

import requests
from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from dotenv import load_dotenv
import uvicorn

# ========== ENV ==========
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

# Optional defaults/branding
STORE_NAME = os.getenv("STORE_NAME", "AutoAI Motors")
STORE_CITY = os.getenv("STORE_CITY", "Beirut")
CURRENCY = os.getenv("CURRENCY", "USD")

# Inventory cache TTL (minutes)
CACHE_TTL_MIN = int(os.getenv("INVENTORY_CACHE_TTL_MIN", "10"))

# Allowed origins for browser usage (comma-separated)
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if not CORS_ORIGINS:
    CORS_ORIGINS = ["*"]  # tighten later

# Optional: if dealer sites protect reading, you can pass a shared key
INVENTORY_READ_KEY = os.getenv("INVENTORY_READ_KEY", "")  # sent as X-AutoAI-Key header when fetching inventory

# ========== APP ==========
app = FastAPI(
    title="AutoAI Car Dealer ChatSupport (Dynamic Inventory)",
    version="1.0.0",
    description="One AIM for many dealers. Inventory is fetched at runtime via inventory_url."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========== MODELS ==========
class Car(BaseModel):
    id: str
    make: str
    model: str
    year: int
    trim: Optional[str] = ""
    price_usd: int
    body: Optional[str] = ""
    fuel: Optional[str] = ""
    mileage_km: Optional[int] = 0
    transmission: Optional[str] = ""
    color: Optional[str] = ""
    location: Optional[str] = ""
    dealer_contact: Optional[str] = ""
    carfax_report: Optional[str] = ""
    ppf_installed: Optional[bool] = None
    service_history: Optional[List[str]] = None

class ChatRequest(BaseModel):
    message: str
    inventory_url: Optional[str] = None     # preferred: public URL on dealer site
    inventory: Optional[List[Car]] = None   # fallback: send inline array
    dealer_id: Optional[str] = None         # for your future registry
    user_id: Optional[str] = None

    @field_validator("message")
    @classmethod
    def _not_empty(cls, v):
        v = (v or "").strip()
        if not v:
            raise ValueError("message is empty")
        return v

class ChatResponse(BaseModel):
    reply: str
    suggested_cars: Optional[List[dict]] = None

class RefreshRequest(BaseModel):
    inventory_url: str

# ========== INVENTORY CACHE ==========
# key: url -> (timestamp, inventory_list[dict])
_inventory_cache: Dict[str, Tuple[float, List[dict]]] = {}

def _get_cached(url: str) -> Optional[List[dict]]:
    item = _inventory_cache.get(url)
    if not item:
        return None
    ts, inv = item
    if (time.time() - ts) > CACHE_TTL_MIN * 60:
        return None
    return inv

def _set_cached(url: str, inv: List[dict]):
    _inventory_cache[url] = (time.time(), inv)

def _fetch_inventory_url(url: str) -> List[dict]:
    try:
        headers = {}
        if INVENTORY_READ_KEY:
            headers["X-AutoAI-Key"] = INVENTORY_READ_KEY
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        inv = r.json()
        if not isinstance(inv, list):
            raise ValueError("inventory must be a JSON array")
        # Validate schema quickly
        _ = [Car(**c).model for c in inv]
        return inv
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch inventory from '{url}': {e}")

def load_inventory(req: ChatRequest, referer: Optional[str]) -> List[dict]:
    # Priority: inline > explicit URL > (optional) autodiscover via referer
    if req.inventory:
        return [c.model_dump() for c in req.inventory]
    if req.inventory_url:
        cached = _get_cached(req.inventory_url)
        if cached is not None:
            return cached
        inv = _fetch_inventory_url(req.inventory_url)
        _set_cached(req.inventory_url, inv)
        return inv
    # Autodiscover (nice-to-have): try /.well-known/autoai/inventory.json
    if referer:
        try:
            parts = referer.split("/", 3)
            origin = f"{parts[0]}//{parts[2]}"
            auto_url = f"{origin}/.well-known/autoai/inventory.json"
            cached = _get_cached(auto_url)
            if cached is not None:
                return cached
            inv = _fetch_inventory_url(auto_url)
            _set_cached(auto_url, inv)
            return inv
        except Exception:
            pass
    raise HTTPException(status_code=400, detail="No inventory provided. Send 'inventory_url' or inline 'inventory'.")

# ========== FILTERS & RANKING ==========
def parse_budget(msg: str) -> Optional[int]:
    clean = msg.lower().replace(",", "")
    m = re.search(r"(\d+)\s?k", clean)  # e.g., 20k
    if m: return int(m.group(1)) * 1000
    m = re.search(r"\$?\s?(\d{4,7})", clean)  # 5000..999999
    if m:
        try: return int(m.group(1))
        except ValueError: return None
    return None

def parse_fuel(msg: str) -> Optional[str]:
    m = msg.lower()
    if "electric" in m or "ev" in m: return "electric"
    if "hybrid" in m: return "hybrid"
    if "diesel" in m: return "diesel"
    if "gasoline" in m or "gas" in m or "petrol" in m: return "gasoline"
    return None

def parse_body(msg: str) -> Optional[str]:
    m = msg.lower()
    for body in ["suv", "sedan", "hatchback", "coupe", "convertible", "truck", "van", "wagon"]:
        if body in m: return body
    return None

def parse_id(msg: str) -> Optional[str]:
    # IDs like TOY20-009
    mm = re.search(r"\b([A-Z]{2,}\d{2,}-\d+)\b", msg)
    return mm.group(1) if mm else None

def filter_cars(inv: List[dict], user_msg: str, top_k: int = 5) -> List[dict]:
    m = user_msg.lower()
    wanted_id = parse_id(user_msg)
    budget = parse_budget(user_msg)
    fuel = parse_fuel(user_msg)
    body = parse_body(user_msg)

    # 1) Exact ID wins
    if wanted_id:
        exact = [c for c in inv if c.get("id","").lower() == wanted_id.lower()]
        if exact:
            return exact[:1]

    # 2) If constraints exist, hard-filter on them
    filtered = inv
    if body:
        filtered = [c for c in filtered if (c.get("body","") or "").lower() == body]
    if fuel:
        filtered = [c for c in filtered if (c.get("fuel","") or "").lower() == fuel]
    if budget:
        filtered = [c for c in filtered if isinstance(c.get("price_usd"), int) and c["price_usd"] <= budget]

    # If nothing left after hard filters, fall back to soft scoring across all inventory
    pool = filtered if filtered else inv

    # 3) Score remaining items for relevance (make/model mentions, then price)
    scored = []
    for c in pool:
        score = 0
        make = (c.get("make") or "").lower()
        model = (c.get("model") or "").lower()
        if make and make in m: score += 2
        if model and model in m: score += 2
        p = c.get("price_usd")
        if budget and isinstance(p, int) and p <= budget: score += 1
        if score == 0: score = 1
        scored.append((score, c))

    scored.sort(key=lambda x: (-x[0], x[1].get("price_usd", 1_000_000)))
    return [c for _, c in scored[:top_k]]

def cars_to_text(cars: List[dict]) -> str:
    rows = []
    for c in cars:
        rows.append(
            f"- {c.get('year')} {c.get('make')} {c.get('model')} {c.get('trim','')}"
            f" ({c.get('body','')}, {c.get('fuel','')}), {c.get('mileage_km',0)} km,"
            f" {c.get('transmission','')}, {c.get('color','')},"
            f" Price: {c.get('price_usd')} {CURRENCY}, ID: {c.get('id')}"
        )
    return "\n".join(rows)

def build_system_prompt(cars: List[dict]) -> str:
    cars_text = cars_to_text(cars) if cars else "(no cars matched)"
    return f"""
You are an AI sales assistant for a car dealership named {STORE_NAME} in {STORE_CITY}.
Only use the cars listed below. Do NOT invent cars or counts. If only one car matches, say so.
If nothing matches, clearly say none match and ask a brief clarifying question.

When recommending, always include the Price in {CURRENCY} and the car ID. Offer test drive scheduling politely.

Matching cars:
{cars_text}
"""


# ========== LLM ==========
try:
    from groq import Groq
except Exception:
    Groq = None

def call_groq(system_prompt: str, user_msg: str) -> str:
    if not GROQ_API_KEY or Groq is None:
        # graceful fallback
        return "I can help shortlist cars. What budget and body style (SUV, sedan, etc.) should I apply?"
    client = Groq(api_key=GROQ_API_KEY)
    comp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        temperature=0.2,
        max_tokens=512
    )
    return comp.choices[0].message.content

# ========== ROUTES ==========
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/readiness")
def readiness():
    return {"status": "ready"}

@app.post("/inventory/refresh")
def refresh_inventory(req: RefreshRequest):
    inv = _fetch_inventory_url(req.inventory_url)
    _set_cached(req.inventory_url, inv)
    return {"status": "refreshed", "count": len(inv)}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, x_autoai_key: Optional[str] = Header(None)):
    # Load inventory (inline or via URL or autodiscover from Referer)
    referer = request.headers.get("referer")
    inv = load_inventory(req, referer)

    # Filter + prompt
    top = filter_cars(inv, req.message, top_k=5)
    prompt = build_system_prompt(top)
    reply = call_groq(prompt, req.message)

    return ChatResponse(reply=reply, suggested_cars=top)

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "4000")))
