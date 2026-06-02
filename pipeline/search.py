"""
Visual similarity search — finds the closest card in the Supabase embedding index.

Calls the match_card_by_embedding RPC we created in the migration.
Returns top-k catalog matches ranked by cosine similarity.

Usage:
    from pipeline.search import CardSearch
    search = CardSearch()
    matches = search.find(embedding_vector, top_k=5)
    # [{"catalog_id": ..., "name": ..., "similarity": 0.94, ...}, ...]
"""

from __future__ import annotations

import os
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

SUPABASE_URL      = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")


class CardSearch:
    def __init__(self):
        self._headers = {
            "apikey":        SUPABASE_ANON_KEY,
            "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
            "Content-Type":  "application/json",
        }

    def find(self, embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Query Supabase for the top-k visually closest cards.

        Args:
            embedding: L2-normalised 1280-dim float32 vector
            top_k:     number of results to return

        Returns:
            List of dicts with keys:
                catalog_id, name, set_id, number_label, image_url, similarity
        """
        vec = embedding.astype(np.float64).tolist()

        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/rpc/match_card_by_embedding",
            headers=self._headers,
            json={"query_embedding": vec, "match_count": top_k},
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json()

        if not rows:
            return []

        # Fetch variants for top matches in one request
        ids = [r.get("id", "") for r in rows]
        ids_filter = ",".join(f'"{i}"' for i in ids)
        v_resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/catalog_cards",
            headers=self._headers,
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
                "set_id":       r.get("set_id", ""),
                "number_label": r.get("number_label", ""),
                "image_url":    r.get("image_url", ""),
                "similarity":   round(float(r.get("similarity", 0)), 4),
                "variants":     variants_map.get(r.get("id", ""), ["normal"]),
            }
            for r in rows
        ]
