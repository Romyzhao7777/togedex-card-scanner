"""
Togedex Card Scanner — Core Pipeline

Drop-in module for the existing Togedex Python server.
No FastAPI, no server setup — just call scan_card() with image bytes.

Requirements (add to requirements.txt):
    torch torchvision
    ultralytics
    opencv-python-headless
    Pillow
    requests

Environment variables (same .env as the rest of the server):
    SUPABASE_URL
    SUPABASE_ANON_KEY

Usage:
    from card_scanner import scan_card

    # image_bytes = raw bytes from a multipart upload or file read
    result = scan_card(image_bytes)

    # result = {
    #   "matches": [
    #     {
    #       "catalog_id":   "xy6-61",
    #       "name":         "M Rayquaza-EX",
    #       "set_id":       "xy6",
    #       "number_label": "61/108",
    #       "image_url":    "https://images.scrydex.com/...",
    #       "similarity":   0.934,
    #       "variants":     ["normal", "holofoil", "reverseHolofoil"]
    #     },
    #     ...
    #   ],
    #   "needs_confirmation": False,
    #   "top_similarity":     0.934
    # }
"""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
import requests
import torch
import torchvision.transforms as T
from dotenv import load_dotenv
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from ultralytics import YOLO

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

SUPABASE_URL      = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")

# ── Models (loaded once on import) ───────────────────────────────────────────

_yolo: YOLO | None = None
_efficientnet = None
_device = None
_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _load_models():
    global _yolo, _efficientnet, _device
    if _efficientnet is not None:
        return

    _yolo = YOLO("yolov8n.pt")

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()

    _device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    _efficientnet = model.to(_device).eval()


# ── Card detection ────────────────────────────────────────────────────────────

def _detect_card(bgr: np.ndarray) -> Image.Image:
    """Detect, crop and perspective-correct the card. Falls back to full image."""
    h, w = bgr.shape[:2]

    # Try YOLO first
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    results = _yolo(rgb, verbose=False, conf=0.25)[0]
    best_box, best_area = None, 0

    if results.boxes:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            area = (x2 - x1) * (y2 - y1)
            aspect = (y2 - y1) / max(x2 - x1, 1)
            if area > h * w * 0.05 and 0.9 <= aspect <= 1.9 and area > best_area:
                best_area, best_box = area, (x1, y1, x2, y2)

    if best_box:
        x1, y1, x2, y2 = best_box
        pad = 10
        roi = bgr[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
        warped = _try_warp(roi)
        crop = warped if warped is not None else roi
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    # Fallback: contour detection
    warped = _try_warp(bgr)
    src = warped if warped is not None else bgr
    return Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))


def _try_warp(img: np.ndarray) -> np.ndarray | None:
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 30, 100)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > img.shape[0] * img.shape[1] * 0.25:
            pts  = approx.astype("float32").reshape(4, 2)
            s, d = pts.sum(1), np.diff(pts, axis=1).squeeze()
            rect = np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype="float32")
            tl, tr, br, bl = rect
            w = int(max(np.linalg.norm(tr-tl), np.linalg.norm(br-bl)))
            h = int(max(np.linalg.norm(bl-tl), np.linalg.norm(br-tr)))
            if w > 50 and h > 50:
                dst = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
                return cv2.warpPerspective(img, cv2.getPerspectiveTransform(rect, dst), (w, h))
    return None


# ── Embedding ─────────────────────────────────────────────────────────────────

def _embed(img: Image.Image) -> np.ndarray:
    tensor = _transform(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        vec = _efficientnet(tensor).cpu().numpy()[0].astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ── Supabase search ───────────────────────────────────────────────────────────

_HEADERS = None

def _headers():
    global _HEADERS
    if _HEADERS is None:
        _HEADERS = {
            "apikey":        SUPABASE_ANON_KEY,
            "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
            "Content-Type":  "application/json",
        }
    return _HEADERS


def _search(vec: np.ndarray, top_k: int = 5) -> list[dict]:
    resp = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/match_card_by_embedding",
        headers=_headers(),
        json={"query_embedding": vec.tolist(), "match_count": top_k},
        timeout=10,
    )
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        return []

    # Fetch variants for matched cards
    ids = [r["id"] for r in rows]
    v_resp = requests.get(
        f"{SUPABASE_URL}/rest/v1/catalog_cards",
        headers=_headers(),
        params={"select": "id,variants", "id": f"in.({','.join(ids)})"},
        timeout=8,
    )
    variants_map = {}
    if v_resp.ok:
        for row in v_resp.json():
            variants_map[row["id"]] = row.get("variants") or ["normal"]

    return [
        {
            "catalog_id":   r["id"],
            "name":         r.get("name", ""),
            "set_id":       r.get("set_id", ""),
            "number_label": r.get("number_label", ""),
            "image_url":    r.get("image_url", ""),
            "similarity":   round(float(r.get("similarity", 0)), 4),
            "variants":     variants_map.get(r["id"], ["normal"]),
        }
        for r in rows
    ]


# ── OCR re-ranking ────────────────────────────────────────────────────────────

_ocr_reader = None
_NOISE_WORDS = {"basic","stage","trainer","supporter","item","stadium",
                "pokemon","energy","hp","evolves","from"}

def _ocr_name(crop: Image.Image) -> str:
    """Extract card name from crop using EasyOCR. Returns '' on failure."""
    global _ocr_reader
    try:
        import easyocr, re
        if _ocr_reader is None:
            _ocr_reader = easyocr.Reader(["en", "ja"], verbose=False)

        bgr   = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
        h, w  = bgr.shape[:2]
        scale = max(2, 900 // w)
        big   = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        bh, bw = big.shape[:2]
        region = big[0:int(bh * 0.22), 0:bw]

        # Multi-variant preprocessing
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        all_results = []
        for variant in [region, enhanced, otsu, cv2.bitwise_not(otsu)]:
            all_results.extend(_ocr_reader.readtext(variant, detail=1))

        # Deduplicate spatially
        seen: dict = {}
        for r in all_results:
            key = r[1].strip().lower()
            if key not in seen or r[2] > seen[key][2]:
                seen[key] = r
        candidates = sorted(seen.values(), key=lambda r: abs(r[0][2][1]-r[0][0][1]), reverse=True)

        # Pick largest-font token that isn't a noise word
        for r in candidates:
            tok = r[1].strip()
            alpha = re.sub(r"[^a-zA-Z]", "", tok)
            if len(alpha) < 2:
                continue
            words = tok.lower().split()
            if all(w in _NOISE_WORDS for w in words):
                continue
            # Normalise "Mega" → "M" (common OCR mistake)
            tok = re.sub(r'\bMega\b', 'M', tok, flags=re.IGNORECASE)
            return tok.strip()
    except Exception:
        pass
    return ""


def _search_by_name(name: str, top_k: int = 15) -> list[dict]:
    """Search catalog by card name using full-text search RPC."""
    try:
        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/rpc/search_catalog_cards",
            headers=_headers(),
            json={"p_query": name, "p_locale": "en", "p_limit": top_k,
                  "p_offset": 0, "p_sort": "relevance", "p_product_kind": "card"},
            timeout=8,
        )
        if not resp.ok:
            return []
        rows = resp.json()
        if not rows:
            return []

        # Fetch variants
        ids = [r["id"] for r in rows]
        v_resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/catalog_cards",
            headers=_headers(),
            params={"select": "id,variants", "id": f"in.({','.join(ids)})"},
            timeout=8,
        )
        variants_map = {}
        if v_resp.ok:
            for row in v_resp.json():
                variants_map[row["id"]] = row.get("variants") or ["normal"]

        return [
            {
                "catalog_id":   r.get("id", ""),
                "name":         r.get("name", ""),
                "set_id":       r.get("set_id", r.get("set_name", "")),
                "number_label": r.get("number_label", ""),
                "image_url":    r.get("image_url", ""),
                "similarity":   0.0,  # will be filled by fusion
                "variants":     variants_map.get(r.get("id", ""), ["normal"]),
            }
            for r in rows
        ]
    except Exception:
        return []


def _name_score(card_name: str, ocr_name: str) -> float:
    """Score how well a card name matches the OCR result."""
    if not ocr_name:
        return 0.0
    a, b = card_name.lower(), ocr_name.lower()
    if a == b:           return 1.0
    if a in b or b in a: return 0.7
    return 0.0


def _fuse(visual: list[dict], ocr: list[dict], ocr_name: str,
          w_visual: float = 0.6, w_name: float = 0.4) -> list[dict]:
    """
    Merge visual and OCR candidate sets.

    Each candidate's final score = visual_sim × w_visual + name_score × w_name

    name_score is computed from OCR result against the card's actual name,
    so it applies to ALL candidates (not just those found by the OCR path).
    This means a visually matched card whose name also matches OCR gets
    the full boost even if it wasn't in the OCR search results.
    """
    candidates: dict[str, dict] = {}

    # Collect all candidates from both paths
    for m in visual:
        candidates[m["catalog_id"]] = {**m, "_visual_sim": m["similarity"]}

    for m in ocr:
        cid = m["catalog_id"]
        if cid not in candidates:
            candidates[cid] = {**m, "_visual_sim": 0.0}

    # Score every candidate by name match (independent of which path found it)
    for c in candidates.values():
        vis   = c.pop("_visual_sim", 0.0)
        nscore = _name_score(c["name"], ocr_name)
        c["similarity"]    = round(vis * w_visual + nscore * w_name, 4)
        c["ocr_confirmed"] = nscore >= 0.7

    result = sorted(candidates.values(), key=lambda c: c["similarity"], reverse=True)
    return result[:5]


# ── Public API ────────────────────────────────────────────────────────────────

def _extract_name_from_mlkit(ocr_text: str) -> str:
    """
    Clean raw ML Kit text output and extract the most likely card name.
    ML Kit returns all text on the card; we want just the name (top, largest font).
    """
    import re
    noise = {"basic", "stage", "trainer", "supporter", "item", "stadium",
             "hp", "pokemon", "energy", "evolves", "from"}
    for token in ocr_text.split():
        alpha = re.sub(r"[^a-zA-Z]", "", token)
        if len(alpha) >= 2 and token.lower() not in noise:
            # Fix common OCR mistake: "Mega Xxx" → "M Xxx"
            return re.sub(r'\bMega\b', 'M', token, flags=re.IGNORECASE).strip()
    return ""


def scan_card(image_bytes: bytes, top_k: int = 5,
              ocr_text: str = "", ocr_name_override: str = "") -> dict:
    """
    Identify a Pokemon card from a photo.

    Args:
        image_bytes: Raw image bytes (JPEG, PNG, HEIC, etc.)
        top_k:       Number of candidate matches to return (default 5)

    Returns:
        {
            "matches":            list of top matches (catalog_id, name, set_id,
                                  number_label, image_url, similarity, variants),
            "needs_confirmation": bool — True if user should confirm/pick variant,
            "top_similarity":     float — similarity score of best match (0-1)
        }
    """
    _load_models()

    # Decode image
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    # Pipeline — visual matching + optional ML Kit OCR fusion
    crop           = _detect_card(bgr)
    vec            = _embed(crop)
    visual_matches = _search(vec, top_k=20)

    # Resolve card name from ML Kit text (prefer explicit override)
    if ocr_name_override.strip():
        ocr_name = ocr_name_override.strip()
    elif ocr_text.strip():
        ocr_name = _extract_name_from_mlkit(ocr_text)
    else:
        ocr_name = ""

    ocr_matches = _search_by_name(ocr_name) if ocr_name else []
    matches     = _fuse(visual_matches, ocr_matches, ocr_name)

    top_sim = matches[0]["similarity"] if matches else 0.0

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
        "ocr_name":           ocr_name or None,   # card name extracted from ML Kit text
    }


def scan_binder_page(image_bytes: bytes, cols: int = 3, rows: int = 3) -> dict:
    """
    Scan a binder page by splitting it into a cols×rows grid and identifying each card.
    Works for any grid size — 2×2, 3×3, etc.

    Args:
        image_bytes: Raw image bytes of the binder page
        cols:        Number of columns (default 3)
        rows:        Number of rows (default 3)

    Returns:
        {
            "grid":  "3x3",
            "cards": [
                {
                    "slot":               0,
                    "row":                0,
                    "col":                0,
                    "name":               "Ampharos",
                    "similarity":         0.91,
                    "needs_confirmation": True,
                    "matches":            [...]
                },
                ...
            ]
        }
    """
    _load_models()

    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")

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
                vec            = _embed(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                visual_matches = _search(vec, top_k=20)
                matches        = _fuse(visual_matches, [], "")
            except Exception:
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
