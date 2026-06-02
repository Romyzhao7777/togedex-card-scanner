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
  → Return top-5 matches + available variants per card
```

Why visual matching instead of OCR:
- OCR breaks on card name formatting differences ("M Rayquaza" vs "Mega Rayquaza")
- Works on holographic, foil, and non-English cards
- Same card looks the same regardless of lighting / slight angle

---

## Repo Structure

```
bulk-scan-poc/
  card_scanner.py   ← START HERE: standalone module, drop into existing server
  pipeline/
    detect.py       YOLO + OpenCV — finds and crops the card from a photo
    embed.py        EfficientNet-B0 — extracts visual fingerprint vector
    search.py       pgvector RPC — finds closest match + variants in Supabase
  build_index.py    One-time script — builds the embedding index in Supabase
  scan_server.py    FastAPI server — wraps the pipeline as a REST API (optional)
  test_ui.html      Browser-based test UI (no app build needed)
```

---

## Quick Integration (Existing Python Server)

If you already have a Python server (e.g. Fly.io), just use `card_scanner.py`:

```python
from card_scanner import scan_card

# image_bytes = raw bytes from multipart upload
result = scan_card(image_bytes)
```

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
      "similarity":   0.934,
      "variants":     ["normal", "holofoil", "reverseHolofoil"]
    }
  ],
  "needs_confirmation": false,
  "top_similarity": 0.934
}
```

### Variant handling

Cards with multiple variants (e.g. `["normal", "reverseHolofoil", "firstEdition"]`)
cannot be reliably distinguished visually — the artwork is identical.
`needs_confirmation` will be `true` whenever a card has more than one variant,
so the app can show a picker and let the user select the exact variant themselves.

---

## Setup

### 1. Requirements

Add to your `requirements.txt`:

```
torch
torchvision
ultralytics
opencv-python-headless
Pillow
requests
python-dotenv
```

### 2. Environment variables

```
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_ANON_KEY=sb_publishable_...
SUPABASE_SERVICE_KEY=eyJ...   # needed only for build_index.py
```

### 3. Database migration

Run once in Supabase Dashboard → SQL Editor:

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
writes it to `catalog_cards.embedding`. Image downloads are free
(Scrydex docs: "consuming images does not cost any credits").

```bash
# Full index (~41k cards, ~3-4 hours on Apple Silicon)
python build_index.py

# Smoke test with first 200 cards
python build_index.py --limit 200

# Prevent Mac from sleeping during the run
caffeinate -i python build_index.py
```

Resumable — re-running skips cards that already have embeddings.
For new sets, just re-run to fill the gaps.

---

## Integrating into Togedex (React Native)

### Files to copy into the Togedex repo

| File | Destination |
|---|---|
| `ScanCardModal.tsx` | `src/components/card/ScanCardModal.tsx` |

`ScanCardModal.tsx` handles:
- Camera / gallery via `expo-image-picker`
- Calls the scanner endpoint with the photo
- Shows top matches with a version picker
- Shows a **variant picker** when the matched card has multiple variants
- Calls `addCardToPortfolio` with the selected catalog ID + variant

### Add scan button to Search tab

In `app/(tabs)/search.tsx`:

```tsx
import { ScanCardModal } from "@/src/components/card/ScanCardModal";

// Inside the component:
const [scanModalOpen, setScanModalOpen] = useState(false);

// In CatalogCardSearchToolbar, add searchRowTrailing:
searchRowTrailing={
  <Pressable onPress={() => setScanModalOpen(true)}>
    <Ionicons name="scan-outline" size={22} color={theme.primary} />
  </Pressable>
}

// At the bottom of the return:
<ScanCardModal
  visible={scanModalOpen}
  onClose={() => setScanModalOpen(false)}
  onCardAdded={() => setColListVersion(v => v + 1)}
/>
```

### Scanner endpoint URL

Update `SCANNER_API` in `ScanCardModal.tsx`:

```ts
// Local dev (simulator)
const SCANNER_API = "http://localhost:8000";

// Local dev (physical device)
const SCANNER_API = "http://<your-mac-ip>:8000";

// Production (existing Fly.io server)
const SCANNER_API = "https://togedex-python.fly.dev";
```

---

## `needs_confirmation` Logic

| Condition | `needs_confirmation` |
|---|---|
| Similarity ≥ 0.85, single variant | `false` — auto-add |
| Similarity ≥ 0.85, multiple variants | `true` — show variant picker |
| Similarity 0.70–0.85 | `true` — show version + variant picker |
| Similarity < 0.70 | `true` — ask user to retry or search manually |

---

## Cost Summary

| Component | Cost |
|---|---|
| EfficientNet-B0 + YOLOv8n models | Free, open source |
| pgvector extension | Free, open source |
| Supabase storage (+~500MB embeddings) | Within existing Pro plan |
| Supabase vector search queries | Standard DB queries, no extra billing |
| Scrydex image CDN downloads | Free — "consuming images does not cost any credits" |

No extra fees beyond existing infrastructure.

---

## Notes

- **New sets:** Re-run `build_index.py` after catalog sync — incremental, only processes new cards.
- **Variants:** Visual matching cannot distinguish between variants of the same card (e.g. holofoil vs reverse holofoil). Always show the variant picker when `variants.length > 1`.
- **Holographic cards:** EfficientNet looks at overall artwork composition, not exact pixel colours — robust to foil glare.
