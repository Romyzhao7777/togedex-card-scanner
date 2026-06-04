# Togedex Card Scanner — PoC

Visual card identification for physical Pokemon TCG cards.
Matches cards by **what they look like**, not what they say.

Repo: https://github.com/Romyzhao7777/togedex-card-scanner

---

## How It Works

```
Phone photo
  → [YOLO + OpenCV]      detect & perspective-correct the card
  → [ML Kit on-device]   read card name text (full resolution, free)
  → [EfficientNet-B0]    extract 1280-dim visual fingerprint
  → [pgvector + Supabase] two independent searches:
        Path A: visual similarity → top-20 candidates
        Path B: name text → catalog name search
  → Fuse: score = visual × 0.6 + name_match × 0.4
  → Return top-5 + variants per card
```

Why visual matching instead of OCR-only:
- Handles holographic, foil, and non-English cards
- Robust to lighting, slight angles, card sleeves
- OCR (ML Kit) adds accuracy when text is readable, degrades gracefully when not

---

## Scan Modes

| Mode | How it works | Best for |
|---|---|---|
| **Single card** | YOLO crops one card, full pipeline | Close-up shot of one card |
| **Binder page** | Fixed grid split, any layout (2×2, 3×3, etc.) | Binder page shot straight-on |
| **Continuous scan** | *(planned — next update)* | Sweeping through many cards one by one |

---

## Repo Structure

```
bulk-scan-poc/
  card_scanner.py        ← DROP-IN MODULE for existing Python server
  ScanCardModal.tsx      ← React Native component for Togedex app
  pipeline/
    detect.py            YOLO + OpenCV card detection
    embed.py             EfficientNet-B0 visual embedder
    search.py            pgvector RPC + name search
  build_index.py         One-time: build embedding index in Supabase
  scan_server.py         FastAPI server (local dev / testing)
  test_ui.html           Browser test UI (Single / Binder / Table modes)
```

---

## Current Status

- Embedding index: **41,249 / 41,249 cards indexed** ✅
- Single card scan: working, tested on English + Japanese cards ✅
- Binder page scan: working (2×2 and 3×3) ✅
- Variant picker: implemented ✅
- ML Kit client OCR: implemented in ScanCardModal.tsx ✅
- Continuous multi-card scan: planned for next update 🔜

---

## Integration Guide for Togedex

### Step 1 — Run SQL migration in Supabase

In **Supabase Dashboard → SQL Editor**, run once on the production project:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE catalog_cards
  ADD COLUMN IF NOT EXISTS embedding vector(1280);

CREATE INDEX IF NOT EXISTS catalog_cards_embedding_idx
  ON catalog_cards
  USING hnsw (embedding vector_cosine_ops);

CREATE OR REPLACE FUNCTION match_card_by_embedding(
  query_embedding vector(1280),
  match_count     int DEFAULT 5
)
RETURNS TABLE (
  id           text,
  name         text,
  set_id       text,
  number_label text,
  image_url    text,
  similarity   float
)
LANGUAGE sql STABLE
AS $$
  SELECT id, name, set_id, number_label, image_url,
         1 - (embedding <=> query_embedding) AS similarity
  FROM catalog_cards
  WHERE embedding IS NOT NULL
  ORDER BY embedding <=> query_embedding
  LIMIT match_count;
$$;
```

> **Note:** The embedding index (41k cards) has already been built against the production Supabase.
> You only need to run this SQL if it hasn't been applied yet — check if the `embedding` column
> exists in `catalog_cards`.

---

### Step 2 — Add card_scanner.py to the existing Python server

Copy `card_scanner.py` + `pipeline/` folder into `scripts/python/`.

Two functions available — add whichever endpoints you need to `app.py`:

```python
from card_scanner import scan_card, scan_binder_page

# Single card
@app.post("/scan")
async def scan(image: UploadFile = File(...), ocr_text: str = ""):
    data = await image.read()
    return scan_card(data, ocr_text=ocr_text)

# Binder page — works for any grid (2×2, 3×3, etc.)
@app.post("/scan/binder")
async def scan_binder(image: UploadFile = File(...), cols: int = 3, rows: int = 3):
    data = await image.read()
    return scan_binder_page(data, cols=cols, rows=rows)
```

`card_scanner.py` handles everything internally:
- Card detection (YOLO + OpenCV)
- Visual embedding (EfficientNet)
- OCR text parsing (cleans ML Kit output, extracts card name)
- Fusion search (visual × 0.6 + name match × 0.4)
- Variant fetching

Add to `requirements.txt`:
```
torch
torchvision
ultralytics
opencv-python-headless
Pillow
```

Environment variables (already in your server's secrets):
```
SUPABASE_URL=...
SUPABASE_ANON_KEY=...
```

---

### Step 3 — Add ML Kit to the React Native app

```bash
npm install @react-native-ml-kit/text-recognition
```

Then **rebuild the dev client** (required because ML Kit is a native module).

---

### Step 4 — Add ScanCardModal to the app

Copy `ScanCardModal.tsx` → `src/components/card/ScanCardModal.tsx`

Update `SCANNER_API` at the top of the file to point to the production server:

```ts
// Replace with your Fly.io server URL
const SCANNER_API = "https://togedex-python.fly.dev";
```

---

### Step 5 — Add scan button to Search tab

In `app/(tabs)/search.tsx`, add these three changes:

```tsx
// 1. Import
import { ScanCardModal } from "@/src/components/card/ScanCardModal";

// 2. State (inside the component)
const [scanModalOpen, setScanModalOpen] = useState(false);

// 3. Pass camera icon to CatalogCardSearchToolbar
searchRowTrailing={
  <Pressable onPress={() => setScanModalOpen(true)} hitSlop={8}>
    <Ionicons name="scan-outline" size={22} color={COLORS.primary} />
  </Pressable>
}

// 4. Render modal (at the bottom of the return)
<ScanCardModal
  visible={scanModalOpen}
  onClose={() => setScanModalOpen(false)}
  onCardAdded={() => setColListVersion(v => v + 1)}
/>
```

---

## API Reference

### `POST /scan`
Identify a single card.

**Request:** `multipart/form-data`
- `image` — card photo
- `ocr_text` *(optional)* — raw text from ML Kit on device

**Response:**
```json
{
  "matches": [
    {
      "catalog_id":   "xy6-61",
      "name":         "M Rayquaza-EX",
      "set_id":       "xy6",
      "number_label": "61/108",
      "image_url":    "https://images.scrydex.com/...",
      "similarity":   0.91,
      "ocr_confirmed": true,
      "variants":     ["normal", "holofoil"]
    }
  ],
  "needs_confirmation": false,
  "top_similarity": 0.91,
  "ocr_name": "M Rayquaza"
}
```

### `POST /scan/binder?cols=3&rows=3`
Scan a binder page. Pass `cols` and `rows` for any grid size (2×2, 3×3, etc.).

Returns `{ "grid": "3x3", "cards": [...] }` where each card has the same fields as `/scan`.

### `GET /health` — liveness check
### `GET /status` — how many cards are indexed

---

## `needs_confirmation` Logic

| Condition | Value |
|---|---|
| similarity ≥ 0.85, single variant, OCR confirmed | `false` — auto-add |
| similarity ≥ 0.85, multiple variants | `true` — show variant picker |
| similarity 0.70–0.85 | `true` — show version + variant picker |
| similarity < 0.70 | `true` — ask user to retry or search manually |

---

## Cost

| Component | Cost |
|---|---|
| EfficientNet-B0 + YOLOv8n | Free, open source |
| ML Kit text recognition | Free, on-device |
| pgvector extension | Free, open source |
| Supabase storage (+~500MB embeddings) | Within existing Pro plan |
| Supabase vector search | Standard DB queries, no extra billing |
| Scrydex image CDN (for building index) | Free — "consuming images does not cost any credits" |

No extra fees beyond existing infrastructure.

---

## Notes

- **New sets:** Embeddings are built automatically — `sync-catalog.mjs` triggers `build_index.py` at the end of each sync. Only new cards (without embeddings) are processed, so it's fast. To skip: set `SKIP_EMBEDDING_INDEX=1`. If running on a server, make sure `SUPABASE_SERVICE_KEY` and Python are available in the environment (`CARD_SCANNER_PYTHON` and `CARD_SCANNER_PATH` env vars let you override the defaults).
- **Variants:** Visual matching cannot distinguish between variants (e.g. holofoil vs reverse holofoil). `needs_confirmation` is always `true` when `variants.length > 1`.
- **Holographic SAR cards:** OCR fails on full-art holographic backgrounds. Visual matching still works with lower confidence (~0.60–0.70). Show confirmation UI.
- **Binder scan:** Works for any grid size — pass `cols` and `rows` as needed.
- **Generic bulk scan (random placement):** Deferred to next update. Planned as continuous single-card scan mode (like Acorn TCG / Delver Lens) — user sweeps through cards in front of the camera, auto-captures each one.
