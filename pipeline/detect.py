"""
Card detector — finds and crops a Pokemon card from a photo.

Two-stage pipeline:
  1. YOLOv8n (pretrained on COCO) — fast object detection to find the card region
  2. OpenCV perspective warp — straighten the card to a clean top-down crop

If YOLO finds no suitable bounding box, falls back to the OpenCV contour method
(same approach as the previous OCR pipeline — reliable on plain backgrounds).

Usage:
    from pipeline.detect import CardDetector
    detector = CardDetector()
    crop = detector.detect(image_path)   # PIL Image, card straightened
    crop = detector.detect_array(bgr)    # from cv2-loaded numpy array
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


# ── Detector ─────────────────────────────────────────────────────────────────

class CardDetector:
    # Pokemon cards are portrait-oriented; aspect ratio height/width ≈ 1.40
    CARD_ASPECT   = 1.40
    ASPECT_TOL    = 0.35   # tolerate ±35% deviation (angles, partial crops)
    MIN_AREA_FRAC = 0.05   # card must occupy at least 5% of the frame

    def __init__(self):
        # YOLOv8n — tiny model, fast on CPU/MPS, good enough for rectangular objects
        # We use it to locate the card bounding box, then refine with contour warp.
        self._yolo = YOLO("yolov8n.pt")  # auto-downloads on first run (~6 MB)

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, image_path: str) -> Image.Image:
        """Load image from disk and return perspective-corrected card crop."""
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot load image: {image_path}")
        return self.detect_array(bgr)

    def detect_bytes(self, data: bytes) -> Image.Image:
        """Detect card from raw image bytes (e.g. HTTP upload)."""
        import io
        arr = np.frombuffer(data, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return self.detect_array(bgr)

    def detect_array(self, bgr: np.ndarray) -> Image.Image:
        """
        Main detection entry point. Returns a PIL Image of the cropped,
        perspective-corrected card.
        Falls back to full image if detection fails.
        """
        h, w = bgr.shape[:2]

        # Try YOLO-guided detection first
        crop = self._yolo_detect(bgr)
        if crop is not None:
            return _bgr_to_pil(crop)

        # Fall back to contour-based detection
        crop = self._contour_detect(bgr)
        if crop is not None:
            return _bgr_to_pil(crop)

        # Last resort: return full image (let embedder deal with it)
        return _bgr_to_pil(bgr)

    # ── YOLO detection ────────────────────────────────────────────────────────

    def _yolo_detect(self, bgr: np.ndarray) -> np.ndarray | None:
        """
        Use YOLO to find the largest rectangular region that looks like a card.
        YOLO sees it as a generic object (book, remote, phone — rectangular things);
        we pick the largest confident detection and refine with contour warp.
        """
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = self._yolo(rgb, verbose=False, conf=0.25)[0]

        if results.boxes is None or len(results.boxes) == 0:
            return None

        best_box = None
        best_area = 0

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh

            # Must be large enough relative to frame
            if area < h * w * self.MIN_AREA_FRAC:
                continue

            # Aspect ratio filter — card-like shapes
            aspect = bh / max(bw, 1)
            if not (self.CARD_ASPECT - self.ASPECT_TOL
                    <= aspect
                    <= self.CARD_ASPECT + self.ASPECT_TOL):
                # Also accept landscape orientation (rotated card)
                landscape_aspect = bw / max(bh, 1)
                if not (self.CARD_ASPECT - self.ASPECT_TOL
                        <= landscape_aspect
                        <= self.CARD_ASPECT + self.ASPECT_TOL):
                    continue

            if area > best_area:
                best_area = area
                best_box = (x1, y1, x2, y2)

        if best_box is None:
            return None

        x1, y1, x2, y2 = best_box
        # Add a small margin
        pad = 10
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
        roi = bgr[y1:y2, x1:x2]

        # Try to warp perspective within this ROI
        warped = _warp_perspective(roi)
        return warped if warped is not None else roi

    # ── Contour detection (fallback) ──────────────────────────────────────────

    def _contour_detect(self, bgr: np.ndarray) -> np.ndarray | None:
        """Classic OpenCV contour approach — reliable on plain backgrounds."""
        h, w = bgr.shape[:2]
        scale = min(1.0, 1500 / max(h, w))
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)))

        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blur, 30, 100)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:5]:
            peri   = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4:
                continue
            area = cv2.contourArea(approx)
            if area < small.shape[0] * small.shape[1] * 0.20:
                continue
            pts = (approx / scale).astype(np.float32)
            warped = _warp_from_points(bgr, pts)
            if warped is not None:
                return warped

        return None


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _order_points(pts: np.ndarray) -> np.ndarray:
    pts  = pts.reshape(4, 2).astype("float32")
    rect = np.zeros((4, 2), dtype="float32")
    s    = pts.sum(axis=1)
    d    = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left
    rect[1] = pts[np.argmin(d)]   # top-right
    rect[2] = pts[np.argmax(s)]   # bottom-right
    rect[3] = pts[np.argmax(d)]   # bottom-left
    return rect


def _warp_from_points(img: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    rect       = _order_points(pts)
    tl, tr, br, bl = rect
    width      = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height     = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if width < 50 or height < 50:
        return None
    dst = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype="float32")
    M   = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (width, height))


def _warp_perspective(roi: np.ndarray) -> np.ndarray | None:
    """Try to find and warp a 4-corner card within a ROI."""
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:3]:
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > roi.shape[0] * roi.shape[1] * 0.30:
                return _warp_from_points(roi, approx.astype(np.float32))
    return None


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
