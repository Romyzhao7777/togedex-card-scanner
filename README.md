# Togedex Card Scanner — PoC

Visual card identification for physical Pokemon TCG cards.
No OCR, no text reading — matches cards by what they **look like**.

---

## How It Works

```
Photo
  → [YOLO] detect & crop the card
  → [EfficientNet-B0] extract 1280-dim visual fingerprint
  → [pgvector] cosine similarity search across 41k cards in Supabase
  → Return top-5 matches
```

Why visual matching instead of OCR:
- OCR breaks on card name formatting differences ("M Rayquaza" vs "Mega Rayquaza")
- Works on holographic, foil, and non-English cards
- Same card looks the same regardless of lighting / slight angle

---

## Repo Structure

```
bulk-scan-poc/
  pipeline/
    detect.py       YOLO + OpenCV — finds and crops the card from a photo
    embed.py        EfficientNet-B0 — extracts visual fingerprint vector
    search.py       pgvector RPC — finds closest match in Supabase
  build_index.py    One-time script — builds the embedding index in Supabase
  scan_server.py    FastAPI server — wraps the pipeline as a REST API
  test_ui.html      Browser-based test UI (no app build needed)
```

---

## Setup

### 1. Requirements

- Python 3.11+
- The `venv311` virtualenv (already set up in this repo)

```bash
cd ~/Desktop/bulk-scan-poc
source venv311/bin/activate
```

### 2. Environment variables

Create `.env` in the repo root:

```
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=sb_publishable_...
SUPABASE_SERVICE_KEY=eyJ...   # needed only for build_index.py
```

### 3. Database migration

Run this SQL once in Supabase Dashboard → SQL Editor:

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

### 4. Build the embedding index (one-time)

Downloads each card image from Scrydex CDN, extracts visual fingerprint,
writes it to `catalog_cards.embedding`. Scrydex image downloads are free
(confirmed in their docs: "consuming images does not cost any credits").

```bash
# Full index (~41k cards, ~3-4 hours on Apple Silicon)
python build_index.py

# Smoke test first 200 cards
python build_index.py --limit 200

# Use caffeinate to prevent sleep on Mac
caffeinate -i python build_index.py
```

Resumable — re-running skips cards that already have embeddings.

For new cards added to the catalog, just re-run `build_index.py` —
it only processes cards without an embedding.

### 5. Start the scanner server

```bash
python scan_server.py
```

Server runs on `http://localhost:8000`.

---

## API

### `POST /scan`

Upload a card photo, get back top-5 visual matches.

**Request:** `multipart/form-data`, field name `image`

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
      "similarity":   0.934
    }
  ],
  "needs_confirmation": false,
  "top_similarity": 0.934
}
```

`needs_confirmation` is `true` when:
- Top similarity < 0.80 (low confidence)
- Multiple versions exist (user should pick)

### `GET /health`
Liveness check — returns `{"status": "ok"}`

### `GET /status`
Returns how many cards are indexed — `{"indexed": "41249", "total": "41249"}`

---

## Integrating into Togedex (React Native)

### Files to copy

Copy these two files into the Togedex repo:

| File | Destination |
|---|---|
| `ScanCardModal.tsx` | `src/components/card/ScanCardModal.tsx` |

`ScanCardModal.tsx` is already written and wired to:
- `expo-image-picker` for camera / gallery
- `addCardToPortfolio` from `src/services/card/portfolio.ts`
- `supabase.auth.getUser()` for user ID

### Add scan button to Search tab

In `app/(tabs)/search.tsx`, three changes were already made (currently on the `scan-poc` branch if committed):

1. Import `ScanCardModal`
2. Add `const [scanModalOpen, setScanModalOpen] = useState(false)`
3. Pass a camera icon to `CatalogCardSearchToolbar` via `searchRowTrailing`
4. Render `<ScanCardModal>` at the bottom of the screen

See the existing diff in `app/(tabs)/search.tsx` for the exact changes.

### Scanner API URL

In `ScanCardModal.tsx`, update `SCANNER_API` to point to the deployed server:

```ts
// Local dev (simulator)
const SCANNER_API = "http://localhost:8000";

// Local dev (physical device) — use your Mac's LAN IP
const SCANNER_API = "http://10.0.0.107:8000";

// Production — deploy scan_server.py to Fly.io (see below)
const SCANNER_API = "https://togedex-card-scanner.fly.dev";
```

---

## Production Deployment

The scanner server needs to be reachable from users' phones.
The Togedex repo already uses Fly.io for the Python backend — deploy there:

```bash
cd ~/Desktop/bulk-scan-poc
fly launch
fly deploy
fly secrets set SUPABASE_URL="..." SUPABASE_ANON_KEY="..."
```

Once deployed, update `SCANNER_API` in `ScanCardModal.tsx` to the Fly URL.

---

## Cost Summary

| Component | Cost |
|---|---|
| EfficientNet-B0 model | Free, open source, runs on server |
| YOLOv8n model | Free, open source, runs on server |
| pgvector extension | Free, open source |
| Supabase storage (+~500MB for embeddings) | Fits within existing Pro plan |
| Supabase vector search queries | Standard DB queries, no extra billing |
| Scrydex image CDN downloads | Free — docs state "consuming images does not cost any credits" |

No extra fees beyond existing infrastructure.

---

## Notes

- **New sets:** When new cards are synced to the catalog, re-run `build_index.py` —
  it only processes cards without embeddings (incremental, fast).
- **Accuracy:** Similarity ≥ 0.85 = high confidence auto-match.
  0.70–0.85 = show version picker. < 0.70 = ask user to retry.
- **Holographic cards:** Visual matching is robust to foil effects since
  EfficientNet looks at the overall artwork composition, not pixel-exact colour.
