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


# ── Public API ────────────────────────────────────────────────────────────────

def scan_card(image_bytes: bytes, top_k: int = 5) -> dict:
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

    # Pipeline
    crop    = _detect_card(bgr)
    vec     = _embed(crop)
    matches = _search(vec, top_k)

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
    }
