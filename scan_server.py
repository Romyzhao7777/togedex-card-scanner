"""
Togedex Card Scanner API

Start:
    cd ~/Desktop/bulk-scan-poc
    source venv311/bin/activate
    python scan_server.py

Endpoints:
    POST /scan    multipart image → top-5 catalog matches by visual similarity
    GET  /health  liveness check
    GET  /status  how many cards are indexed
"""

import os
import tempfile
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pipeline.detect import CardDetector
from pipeline.embed  import get_embedder
from pipeline.search import CardSearch

app = FastAPI(title="Togedex Card Scanner", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models once at startup
print("Loading models…")
_detector = CardDetector()
_embedder = get_embedder()
_search   = CardSearch()
print(f"  Ready — embedder on {_embedder._device}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    """Return how many cards have embeddings in the catalog."""
    import requests as req, os
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
    url  = os.getenv("SUPABASE_URL", "")
    akey = os.getenv("SUPABASE_ANON_KEY", "")
    headers = {"apikey": akey, "Authorization": f"Bearer {akey}", "Prefer": "count=exact"}
    r = req.get(f"{url}/rest/v1/catalog_cards",
                headers=headers,
                params={"select": "id", "embedding": "not.is.null", "limit": "1"},
                timeout=5)
    total_r = req.get(f"{url}/rest/v1/catalog_cards",
                      headers=headers,
                      params={"select": "id", "limit": "1"},
                      timeout=5)
    indexed = r.headers.get("content-range", "?/?").split("/")[-1]
    total   = total_r.headers.get("content-range", "?/?").split("/")[-1]
    return {"indexed": indexed, "total": total}


@app.post("/scan")
async def scan(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await image.read()

    try:
        # 1. Detect & crop the card
        crop = _detector.detect_bytes(data)

        # 2. Extract visual embedding
        vec = _embedder.encode_pil(crop)

        # 3. Search catalog by visual similarity
        matches = _search.find(vec, top_k=5)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    needs_confirmation = (
        not matches
        or matches[0]["similarity"] < 0.80
        or len(matches) > 1
    )

    return {
        "matches":            matches,
        "needs_confirmation": needs_confirmation,
        "top_similarity":     matches[0]["similarity"] if matches else 0,
    }


if __name__ == "__main__":
    print("\n🃏  Togedex Card Scanner API v2  (YOLO + EfficientNet + pgvector)")
    print("   http://localhost:8000")
    print("   POST /scan    — upload card image")
    print("   GET  /health  — liveness")
    print("   GET  /status  — index coverage\n")
    uvicorn.run("scan_server:app", host="0.0.0.0", port=8000, reload=False)
