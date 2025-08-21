from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
from transformers import pipeline
from langdetect import detect, DetectorFactory
from dotenv import load_dotenv

import os, re, requests, logging

# =========================
# Bootstrap / Config
# =========================
load_dotenv()  # loads .env if present

app = FastAPI(title="Universal Translator AIM - GOD MODE v3")

# Logging
logging.basicConfig(level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")))
log = logging.getLogger("translator")

# CORS (open by default; restrict in production if needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1/chat/completions")

# Correct Groq model IDs (with 'openai/' prefix)
MAJOR_MODEL = os.getenv("MAJOR_MODEL", "openai/gpt-oss-120b")
FAST_MODEL  = os.getenv("FAST_MODEL",  "openai/gpt-oss-20b")

# Deterministic langdetect
DetectorFactory.seed = 0

# NLLB model
NLLB_MODEL = os.getenv("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
log.info("Loading NLLB model... (first run may take a while)")
nllb_pipe = pipeline("translation", model=NLLB_MODEL)

# Language maps
LANG_MAP = {
    "en": "eng_Latn", "fr": "fra_Latn", "ar": "arb_Arab", "ku": "kmr_Latn",
    "yo": "yor_Latn", "am": "amh_Ethi", "ja": "jpn_Jpan", "zh": "zho_Hans",
    "de": "deu_Latn", "es": "spa_Latn", "it": "ita_Latn", "pt": "por_Latn",
    "ru": "rus_Cyrl", "hi": "hin_Deva", "bn": "ben_Beng", "sw": "swh_Latn",
    "tr": "tur_Latn", "fa": "pes_Arab", "he": "heb_Hebr", "ta": "tam_Taml",
    "ml": "mal_Mlym", "mr": "mar_Deva", "te": "tel_Telu", "ko": "kor_Hang",
}

def _env_langs(var_name: str, default: str) -> set:
    return set([s.strip() for s in os.getenv(var_name, default).split(",") if s.strip()])

# Prefer Groq for nuance/idioms in major languages
MAJOR_LANGS = _env_langs("MAJOR_LANGS", "en,fr,es,de,ar,zh,ru,pt,hi,it,ko")
# Prefer NLLB for script/low-resource fidelity
RARE_LANGS  = _env_langs("RARE_LANGS",  "am,yo,ku,ta,ml,mr,te,fa,he,bn,sw,ja")

# Rule-based fixes
COMMON_FIXES: Dict[tuple, str] = {
    ("مرحبا", "ar", "en"): "Hello",
    ("السلام عليكم", "ar", "en"): "Peace be upon you",
    ("It’s raining cats and dogs", "en", "es"): "Está lloviendo a cántaros",
}

# =========================
# Helpers
# =========================
EMOJI_RE = re.compile(
    r"[\U0001F300-\U0001F6FF\U0001F700-\U0001FAFF\U0001F1E6-\U0001F1FF\U00002700-\U000027BF\U00002600-\U000026FF]"
)

def extract_emojis(s: str) -> str:
    return "".join(EMOJI_RE.findall(s or ""))

def clean_translation(text: str) -> str:
    if not text:
        return text
    return text.strip(" \n\r\t-–—")

def ensure_emojis_preserved(src: str, tgt: str) -> str:
    src_e = extract_emojis(src)
    if not src_e:
        return tgt
    missing = [e for e in src_e if e not in (tgt or "")]
    if missing:
        tgt = (tgt or "").rstrip() + " " + "".join(missing)
    return tgt

def detect_lang_iso(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        if re.search(r"[\u0600-\u06FF]", text): return "ar"  # Arabic
        if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", text): return "ja"  # CJK
        if re.search(r"[\u0400-\u04FF]", text): return "ru"  # Cyrillic
        return "en"

def is_code_switched(text: str) -> bool:
    scripts = 0
    for pattern in [r"[A-Za-z]", r"[\u0600-\u06FF]", r"[\u3040-\u30FF\u4E00-\u9FFF]", r"[\u0900-\u097F]"]:
        if re.search(pattern, text):
            scripts += 1
    return scripts >= 2

def smooth_english(text: str) -> str:
    if not text: return text
    text = re.sub(
        r"\b(tomorrow\s+early\s+in\s+the\s+morning|tomorrow\s+early\s+morning)\b",
        "early tomorrow morning",
        text,
        flags=re.IGNORECASE,
    )
    return text

# =========================
# Engines
# =========================
def groq_call(
    text: str, src: str, tgt: str,
    model: str,
    formality: Optional[str] = None,
    glossary: Optional[Dict[str, str]] = None,
    dnt: Optional[List[str]] = None
) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set")

    style = ""
    if formality in ("formal", "informal"):
        style = f" Use a {formality} tone."

    gloss = ""
    if glossary:
        pairs = "; ".join([f"{k} -> {v}" for k, v in glossary.items()])
        gloss = f" Honor glossary mappings exactly: {pairs}."

    dnt_rule = ""
    if dnt:
        dnt_rule = f" Do not translate these terms; copy as-is: {', '.join(dnt)}."

    system = (
        f"You are a perfect translator. Translate only from {src} to {tgt}. "
        f"Output ONLY the translation, no explanations.{style}{gloss}{dnt_rule}"
    )

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": model,  # must include 'openai/' prefix
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
    }

    r = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=45)
    if r.status_code != 200:
        log.error("Groq error (%s): %s", r.status_code, r.text[:500])
        raise RuntimeError(f"Groq {model} error {r.status_code}")
    data = r.json()
    try:
        out = data["choices"][0]["message"]["content"].strip()
        return clean_translation(out)
    except Exception as e:
        log.error("Groq parse error: %s | payload: %s", e, data)
        raise

def groq_translate(
    text: str, src: str, tgt: str,
    formality: Optional[str] = None,
    glossary: Optional[Dict[str, str]] = None,
    dnt: Optional[List[str]] = None
) -> str:
    try:
        return groq_call(text, src, tgt, MAJOR_MODEL, formality, glossary, dnt)
    except Exception:
        log.info("Retrying Groq with FAST_MODEL...")
        return groq_call(text, src, tgt, FAST_MODEL, formality, glossary, dnt)

def nllb_translate(text: str, src: str, tgt: str) -> str:
    src_code = LANG_MAP.get(src, src)
    tgt_code = LANG_MAP.get(tgt, tgt)
    result = nllb_pipe(text, src_lang=src_code, tgt_lang=tgt_code)
    return clean_translation(result[0]["translation_text"])

def mask_terms(text: str, dnt: Optional[List[str]]):
    if not dnt: return text, {}
    repl = {}
    for i, term in enumerate(dnt):
        key = f"__DNT_{i}__"
        text = text.replace(term, key)
        repl[key] = term
    return text, repl

def unmask_terms(text: str, repl: Dict[str, str]):
    for k, v in repl.items():
        text = text.replace(k, v)
    return text

def nllb_translate_with_controls(
    text: str, src: str, tgt: str,
    glossary: Optional[Dict[str, str]] = None,
    dnt: Optional[List[str]] = None
) -> str:
    masked, repl = mask_terms(text, dnt)
    out = nllb_translate(masked, src, tgt)
    out = unmask_terms(out, repl)
    if glossary:
        for k, v in glossary.items():
            out = out.replace(k, v)  # best-effort post-pass
    return out

# =========================
# Schemas
# =========================
class TranslationRequest(BaseModel):
    text: str
    source_lang: str = "auto"
    target_lang: str
    formality: Optional[str] = None                # "formal" | "informal"
    glossary: Optional[Dict[str, str]] = None      # {"invoice":"facture"}
    do_not_translate: Optional[List[str]] = None   # ["HyperCycle","SKU-42"]
    engine: Optional[str] = None                   # "groq" | "nllb" | None (auto)

class BatchRequest(BaseModel):
    texts: List[str]
    source_lang: str = "auto"
    target_lang: str
    formality: Optional[str] = None
    glossary: Optional[Dict[str, str]] = None
    do_not_translate: Optional[List[str]] = None
    engine: Optional[str] = None

# =========================
# Routes
# =========================
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "groq_models": [MAJOR_MODEL, FAST_MODEL],
        "nllb": NLLB_MODEL,
        "major_langs": sorted(list(MAJOR_LANGS)),
        "rare_langs": sorted(list(RARE_LANGS)),
    }

@app.get("/health/groq")
async def health_groq():
    try:
        _ = groq_call("ping", "en", "fr", FAST_MODEL)
        return {"groq": "ok"}
    except Exception as e:
        return JSONResponse({"groq": "error", "detail": str(e)}, status_code=500)

@app.get("/health/nllb")
async def health_nllb():
    try:
        _ = nllb_translate("ping", "en", "fr")
        return {"nllb": "ok"}
    except Exception as e:
        return JSONResponse({"nllb": "error", "detail": str(e)}, status_code=500)

@app.post("/translate")
async def translate(req: TranslationRequest):
    # Rule fixes first
    if (req.text, req.source_lang, req.target_lang) in COMMON_FIXES:
        out = COMMON_FIXES[(req.text, req.source_lang, req.target_lang)]
        return JSONResponse({"engine": "rule-fix", "original": req.text, "translated": out})

    # Resolve source if auto
    src = req.source_lang
    if src == "auto":
        src = detect_lang_iso(req.text)

    # Engine override
    if req.engine == "groq":
        out = groq_translate(req.text, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
        out = ensure_emojis_preserved(req.text, out)
        if req.target_lang == "en": out = smooth_english(out)
        return JSONResponse({"engine": "groq-forced", "original": req.text, "translated": out})

    if req.engine == "nllb":
        out = nllb_translate_with_controls(req.text, src, req.target_lang, req.glossary, req.do_not_translate)
        out = ensure_emojis_preserved(req.text, out)
        if req.target_lang == "en": out = smooth_english(out)
        return JSONResponse({"engine": "nllb-forced", "original": req.text, "translated": out})

    # Auto routing
    try:
        # Code-switching -> Groq
        if is_code_switched(req.text):
            out = groq_translate(req.text, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
            out = ensure_emojis_preserved(req.text, out)
            if req.target_lang == "en": out = smooth_english(out)
            return JSONResponse({"engine": "groq-codeswitch", "original": req.text, "translated": out})

        # Rare langs -> NLLB
        if src in RARE_LANGS or req.target_lang in RARE_LANGS:
            out = nllb_translate_with_controls(req.text, src, req.target_lang, req.glossary, req.do_not_translate)
            out = ensure_emojis_preserved(req.text, out)
            if req.target_lang == "en": out = smooth_english(out)
            return JSONResponse({"engine": "nllb", "original": req.text, "translated": out})

        # Major -> Groq
        if src in MAJOR_LANGS or req.target_lang in MAJOR_LANGS:
            out = groq_translate(req.text, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
            out = ensure_emojis_preserved(req.text, out)
            if req.target_lang == "en": out = smooth_english(out)
            return JSONResponse({"engine": "groq", "original": req.text, "translated": out})

        # Default -> NLLB
        out = nllb_translate_with_controls(req.text, src, req.target_lang, req.glossary, req.do_not_translate)
        out = ensure_emojis_preserved(req.text, out)
        if req.target_lang == "en": out = smooth_english(out)
        return JSONResponse({"engine": "nllb-default", "original": req.text, "translated": out})

    except Exception as e:
        # Fallback -> NLLB
        log.warning("Primary engine failed (%s). Falling back to NLLB.", e)
        out = nllb_translate_with_controls(req.text, src, req.target_lang, req.glossary, req.do_not_translate)
        out = ensure_emojis_preserved(req.text, out)
        if req.target_lang == "en": out = smooth_english(out)
        return JSONResponse({"engine": "nllb-fallback", "original": req.text, "translated": out})

@app.post("/batch")
async def batch_translate(req: BatchRequest):
    results = []

    # Resolve source for batch
    src = req.source_lang
    if src == "auto" and req.texts:
        try:
            # detect from first few items
            src = detect_lang_iso(" ".join(req.texts[:3]))
        except Exception:
            src = "en"

    for t in req.texts:
        try:
            # rule-fix
            if (t, src, req.target_lang) in COMMON_FIXES:
                out = COMMON_FIXES[(t, src, req.target_lang)]
                results.append({"engine": "rule-fix", "original": t, "translated": out})
                continue

            # engine override
            if req.engine == "groq":
                out = groq_translate(t, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
                out = ensure_emojis_preserved(t, out)
                if req.target_lang == "en": out = smooth_english(out)
                results.append({"engine": "groq-forced", "original": t, "translated": out})
                continue

            if req.engine == "nllb":
                out = nllb_translate_with_controls(t, src, req.target_lang, req.glossary, req.do_not_translate)
                out = ensure_emojis_preserved(t, out)
                if req.target_lang == "en": out = smooth_english(out)
                results.append({"engine": "nllb-forced", "original": t, "translated": out})
                continue

            # auto route per item
            if is_code_switched(t):
                out = groq_translate(t, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
                out = ensure_emojis_preserved(t, out)
                if req.target_lang == "en": out = smooth_english(out)
                results.append({"engine": "groq-codeswitch", "original": t, "translated": out})
                continue

            if src in RARE_LANGS or req.target_lang in RARE_LANGS:
                out = nllb_translate_with_controls(t, src, req.target_lang, req.glossary, req.do_not_translate)
                out = ensure_emojis_preserved(t, out)
                if req.target_lang == "en": out = smooth_english(out)
                results.append({"engine": "nllb", "original": t, "translated": out})
                continue

            if src in MAJOR_LANGS or req.target_lang in MAJOR_LANGS:
                out = groq_translate(t, src, req.target_lang, req.formality, req.glossary, req.do_not_translate)
                out = ensure_emojis_preserved(t, out)
                if req.target_lang == "en": out = smooth_english(out)
                results.append({"engine": "groq", "original": t, "translated": out})
                continue

            out = nllb_translate_with_controls(t, src, req.target_lang, req.glossary, req.do_not_translate)
            out = ensure_emojis_preserved(t, out)
            if req.target_lang == "en": out = smooth_english(out)
            results.append({"engine": "nllb-default", "original": t, "translated": out})

        except Exception as e:
            log.warning("Batch item fallback on NLLB: %s", e)
            out = nllb_translate_with_controls(t, src, req.target_lang, req.glossary, req.do_not_translate)
            out = ensure_emojis_preserved(t, out)
            if req.target_lang == "en": out = smooth_english(out)
            results.append({"engine": "nllb-fallback", "original": t, "translated": out})

    return {"results": results}
