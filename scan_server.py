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


@app.post("/scan/bulk")
async def scan_bulk(image: UploadFile = File(...), cols: int = 3, rows: int = 3):
    """Scan a full binder page — splits into cols×rows grid and identifies each card."""
    import cv2, numpy as np

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await image.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    h, w   = img.shape[:2]
    cw, ch = w // cols, h // rows
    pad_x  = int(cw * 0.04)
    pad_y  = int(ch * 0.04)

    results = []
    for r in range(rows):
        for c in range(cols):
            x1 = c * cw + pad_x
            y1 = r * ch + pad_y
            x2 = x1 + cw - 2 * pad_x
            y2 = y1 + ch - 2 * pad_y
            crop = img[y1:y2, x1:x2]
            _, buf = cv2.imencode(".jpg", crop)

            try:
                vec     = _embedder.encode_bytes(buf.tobytes())
                matches = _search.find(vec, top_k=3)
            except Exception as e:
                matches = []

            top = matches[0] if matches else None
            results.append({
                "slot":               r * cols + c,
                "row":                r,
                "col":                c,
                "name":               top["name"] if top else None,
                "similarity":         top["similarity"] if top else 0,
                "needs_confirmation": not top or top["similarity"] < 0.75 or len((top.get("variants") or [])) > 1,
                "matches":            matches,
            })

    return {"grid": f"{cols}x{rows}", "cards": results}


@app.post("/scan/table")
async def scan_table(image: UploadFile = File(...), max_cards: int = 50):
    """Detect cards anywhere in the image using YOLO, then identify each one."""
    import cv2, numpy as np

    data = await image.read()
    arr  = np.frombuffer(data, np.uint8)
    bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    h, w = bgr.shape[:2]
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # YOLO detection
    yolo_results = _detector._yolo(rgb, verbose=False, conf=0.20)[0]
    boxes = []
    if yolo_results.boxes:
        for box in yolo_results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw, bh = x2 - x1, y2 - y1
            area   = bw * bh
            aspect = bh / max(bw, 1)
            if area > h * w * 0.03 and 0.85 <= aspect <= 2.0:
                boxes.append((area, x1, y1, x2, y2))

    # Sort by area descending, take top max_cards
    boxes.sort(reverse=True)
    boxes = boxes[:max_cards]
    # Sort left-to-right, top-to-bottom for consistent ordering
    boxes.sort(key=lambda b: (b[2] // 200, b[1]))

    results = []
    for i, (_, x1, y1, x2, y2) in enumerate(boxes):
        pad  = 8
        crop = bgr[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
        _, buf = cv2.imencode(".jpg", crop)
        try:
            vec     = _embedder.encode_bytes(buf.tobytes())
            matches = _search.find(vec, top_k=3)
        except Exception:
            matches = []
        top = matches[0] if matches else None
        results.append({
            "slot":               i,
            "bbox":               [x1, y1, x2, y2],
            "name":               top["name"] if top else None,
            "similarity":         top["similarity"] if top else 0,
            "needs_confirmation": not top or top["similarity"] < 0.75 or len((top.get("variants") or [])) > 1,
            "matches":            matches,
        })

    return {"mode": "table", "cards_found": len(results), "cards": results}


@app.post("/scan")
async def scan(image: UploadFile = File(...), ocr_text: str = ""):
    """
    Scan a single card.
    - image:    card photo (multipart)
    - ocr_text: optional text extracted on-device by ML Kit (more accurate than server OCR)
    """
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await image.read()

    try:
        from card_scanner import (
            _detect_card, _embed, _search, _ocr_name,
            _search_by_name, _fuse, _load_models
        )
        import numpy as np, cv2, io
        from PIL import Image as PILImage

        _load_models()

        arr = np.frombuffer(data, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            pil = PILImage.open(io.BytesIO(data)).convert("RGB")
            bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        crop = _detect_card(bgr)

        # Visual path
        vec            = _embed(crop)
        visual_matches = _search(vec, top_k=20)

        # Text path — use client ML Kit OCR only (no server-side EasyOCR fallback)
        # Server OCR is slow and less accurate than on-device ML Kit anyway.
        # HTML test page gets pure visual matching; Togedex app gets full hybrid.
        text_name = ""
        if ocr_text:
            import re
            noise = {"basic","stage","trainer","supporter","item","hp","pokemon","energy"}
            for token in ocr_text.split():
                alpha = re.sub(r"[^a-zA-Z]", "", token)
                if len(alpha) >= 2 and token.lower() not in noise:
                    text_name = re.sub(r'\bMega\b', 'M', token, flags=re.IGNORECASE)
                    break

        ocr_matches = _search_by_name(text_name) if text_name else []
        matches     = _fuse(visual_matches, ocr_matches, text_name)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    top_sim = matches[0]["similarity"] if matches else 0
    needs_confirmation = (
        not matches
        or top_sim < 0.80
        or len(matches) > 1
        or len(matches[0].get("variants", [])) > 1
    )

    return {
        "matches":            matches,
        "needs_confirmation": needs_confirmation,
        "top_similarity":     top_sim,
        "ocr_name":           text_name if "text_name" in dir() else None,
    }


if __name__ == "__main__":
    print("\n🃏  Togedex Card Scanner API v2  (YOLO + EfficientNet + pgvector)")
    print("   http://localhost:8000")
    print("   POST /scan    — upload card image")
    print("   GET  /health  — liveness")
    print("   GET  /status  — index coverage\n")
    uvicorn.run("scan_server:app", host="0.0.0.0", port=8000, reload=False)
