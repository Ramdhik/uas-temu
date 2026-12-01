"""
SEARCH ENGINE

Penghubung antara aplikasi web (app.py) dan kedua model retrieval.

Saat dibuat:
    1. Membaca dataset CSV
    2. Preprocessing semua dokumen (hasil stemming disimpan ke file cache)
    3. Membangun BooleanModel dan VectorSpaceModel

Saat mencari:
    - search_boolean(query, top_k) -> dokumen yang cocok (tanpa skor)
    - search_vsm(query, top_k)     -> dokumen diurutkan dari skor tertinggi
"""

import csv

from retrieval.boolean_model import BooleanModel
from retrieval.preprocessing import load_stem_cache, preprocess_text, save_stem_cache
from retrieval.vsm_model import VectorSpaceModel


SNIPPET_LENGTH = 200  # jumlah karakter cuplikan plot


class SearchEngine:
    def __init__(self, dataset_path: str, stem_cache_path: str):
        self.documents = self._load_documents(dataset_path)

        # Teks yang diindeks = judul + tahun + plot (sama dengan notebook)
        load_stem_cache(stem_cache_path)
        docs_tokens = []
        for doc in self.documents:
            raw_text = f"{doc['judul']} ({doc['tahun']}) {doc['plot']}"
            docs_tokens.append(preprocess_text(raw_text))
        save_stem_cache(stem_cache_path)

        self.boolean_model = BooleanModel(docs_tokens)
        self.vsm_model = VectorSpaceModel(docs_tokens)

    def _load_documents(self, dataset_path: str) -> list[dict]:
        """Membaca CSV berkolom: id, judul, tahun, plot."""
        with open(dataset_path, encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    # -----------------------------------------------------------------------
    # Model 1: Boolean Retrieval
    # -----------------------------------------------------------------------
    def search_boolean(self, query: str, top_k: int) -> dict:
        matched_indices = self.boolean_model.search(query)

        results = []
        for rank, doc_index in enumerate(matched_indices[:top_k], start=1):
            results.append(self._format_result(rank, doc_index, score=None))

        return {"total_found": len(matched_indices), "results": results}

    # -----------------------------------------------------------------------
    # Model 2: Vector Space Model + Ranking + Top-k
    # -----------------------------------------------------------------------
    def search_vsm(self, query: str, top_k: int) -> dict:
        query_tokens = preprocess_text(query)
        scores = self.vsm_model.score_documents(query_tokens)

        # Hanya dokumen yang punya kemiripan dengan query (skor > 0)
        candidates = [doc_index for doc_index, score in enumerate(scores) if score > 0]

        # Ranking: skor tertinggi dulu.
        # Tie-breaking: jika skor sama, ID dokumen yang lebih kecil didahulukan.
        ranked = sorted(
            candidates,
            key=lambda doc_index: (-scores[doc_index], self.documents[doc_index]["id"]),
        )

        results = []
        for rank, doc_index in enumerate(ranked[:top_k], start=1):
            results.append(self._format_result(rank, doc_index, score=scores[doc_index]))

        return {
            "total_found": len(ranked),
            "results": results,
            "query_terms": query_tokens,
        }

    # -----------------------------------------------------------------------
    # Bentuk satu baris hasil yang dikirim ke halaman HTML
    # -----------------------------------------------------------------------
    def _format_result(self, rank: int, doc_index: int, score) -> dict:
        doc = self.documents[doc_index]
        return {
            "rank": rank,
            "id": doc["id"],
            "judul": doc["judul"],
            "tahun": doc["tahun"],
            "score": score,
            "snippet": doc["plot"][:SNIPPET_LENGTH] + "...",
            "plot": doc["plot"],
            "image": doc.get("image") or "",
        }
