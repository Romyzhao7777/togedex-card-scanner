"""
Build the visual embedding index.

For every card in the Supabase catalog that has an image_url but no embedding,
this script:
  1. Downloads the card image from the Scrydex CDN
  2. Extracts a 1280-dim EfficientNet vector
  3. Writes the vector back to catalog_cards.embedding

Run once (or re-run to fill any gaps):
    python build_index.py                  # all cards
    python build_index.py --limit 200      # smoke-test with first 200
    python build_index.py --batch-size 64  # tune batch size

Resumable: cards that already have an embedding are skipped.
Requires SUPABASE_SERVICE_KEY in .env (anon key can't write).
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

SUPABASE_URL      = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")
SERVICE_KEY       = os.getenv("SUPABASE_SERVICE_KEY", "")

PAGE_SIZE = 1000  # Supabase REST max rows per request


# ── Supabase helpers ─────────────────────────────────────────────────────────

def _read_headers() -> dict:
    return {
        "apikey": SUPABASE_ANON_KEY,
        "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
    }

def _write_headers() -> dict:
    return {
        "apikey": SERVICE_KEY,
        "Authorization": f"Bearer {SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }

def fetch_cards_without_embedding(limit: int | None = None) -> list[dict]:
    """Return list of {id, image_url} for cards that still need an embedding."""
    print("Fetching cards without embeddings from Supabase…")
    cards = []
    offset = 0
    while True:
        params = {
            "select": "id,image_url",
            "image_url": "not.is.null",
            "embedding": "is.null",
            "order": "id",
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/catalog_cards",
            headers=_read_headers(),
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        page = resp.json()
        if not page:
            break
        cards.extend(page)
        offset += len(page)
        if len(page) < PAGE_SIZE:
            break
        if limit and len(cards) >= limit:
            break

    if limit:
        cards = cards[:limit]
    print(f"  {len(cards):,} cards to embed")
    return cards


def write_embedding(card_id: str, vector: np.ndarray, retries: int = 4) -> bool:
    """PATCH a single card's embedding column with retry on timeout."""
    vec_list = vector.tolist()
    for attempt in range(retries):
        try:
            resp = requests.patch(
                f"{SUPABASE_URL}/rest/v1/catalog_cards",
                headers=_write_headers(),
                params={"id": f"eq.{card_id}"},
                json={"embedding": vec_list},
                timeout=20,
            )
            if resp.ok:
                return True
        except Exception:
            pass
        time.sleep(2 ** attempt)
    return False


def write_embeddings_batch(id_vec_pairs: list[tuple[str, np.ndarray]]) -> int:
    """Write a batch via individual PATCHes (Supabase REST has no bulk vector update).
    Returns count of successful writes."""
    ok = 0
    for card_id, vec in id_vec_pairs:
        if write_embedding(card_id, vec):
            ok += 1
        else:
            print(f"  [warn] Failed to write embedding for {card_id}")
    return ok


# ── Image download ────────────────────────────────────────────────────────────

def download_image_bytes(url: str, retries: int = 3) -> bytes | None:
    """Download image bytes from URL with retries. Returns None on failure."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=10)
            if resp.ok and resp.content:
                return resp.content
        except Exception:
            pass
        if attempt < retries - 1:
            time.sleep(2 ** attempt)
    return None


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build card embedding index")
    parser.add_argument("--limit",      type=int, default=None, help="Max cards to process (default: all)")
    parser.add_argument("--batch-size", type=int, default=32,   help="Images per EfficientNet forward pass")
    parser.add_argument("--workers",    type=int, default=8,    help="Parallel image download threads")
    args = parser.parse_args()

    if not SERVICE_KEY:
        sys.exit("[error] SUPABASE_SERVICE_KEY not set in .env\n"
                 "  Get it from: Supabase Dashboard → Project Settings → API → service_role")

    # Lazy-import embedder (loads model weights on first use)
    from pipeline.embed import get_embedder
    print("Loading EfficientNet-B0…")
    embedder = get_embedder()
    print(f"  Model ready on {embedder._device}")

    cards = fetch_cards_without_embedding(args.limit)
    if not cards:
        print("Nothing to do — all cards already have embeddings.")
        return

    total  = len(cards)
    done   = 0
    errors = 0

    # Process in batches
    with tqdm(total=total, unit="card", desc="Embedding") as pbar:
        for batch_start in range(0, total, args.batch_size):
            batch = cards[batch_start : batch_start + args.batch_size]

            # Download images in parallel
            image_data: list[bytes | None] = [None] * len(batch)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(download_image_bytes, card["image_url"]): i
                    for i, card in enumerate(batch)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    image_data[idx] = future.result()

            # Build valid (card_id, PIL_image) pairs
            from PIL import Image
            import io
            valid_pairs = []
            for card, data in zip(batch, image_data):
                if data is None:
                    errors += 1
                    pbar.update(1)
                    continue
                try:
                    img = Image.open(io.BytesIO(data)).convert("RGB")
                    valid_pairs.append((card["id"], img))
                except Exception:
                    errors += 1
                    pbar.update(1)

            if not valid_pairs:
                continue

            # Embed batch
            ids    = [p[0] for p in valid_pairs]
            images = [p[1] for p in valid_pairs]
            vecs   = embedder.encode_batch(images)  # (N, 1280)

            # Write to Supabase
            written = write_embeddings_batch(list(zip(ids, vecs)))
            done   += written
            errors += len(valid_pairs) - written
            pbar.update(len(batch))

    print(f"\n=== Done ===")
    print(f"  Embedded: {done:,} / {total:,} cards")
    if errors:
        print(f"  Errors  : {errors:,} (re-run to retry)")


if __name__ == "__main__":
    main()
