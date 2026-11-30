"""
MODEL 2 - VECTOR SPACE MODEL (VSM)

Dokumen dan query diubah menjadi vektor bobot TF-IDF,
lalu kemiripannya dihitung dengan Cosine Similarity.

Rumus (sama dengan notebook):
    TF      = 1 + log10(jumlah kemunculan term)          -> log-normalized TF
    IDF     = log10((N + 1) / (df + 1)) + 1              -> IDF smooth
    TF-IDF  = TF x IDF
    cosine  = (D . Q) / (|D| x |Q|)

    N  = jumlah seluruh dokumen
    df = jumlah dokumen yang memuat term

Vektor disimpan sebagai dictionary {term: bobot}.
Term yang tidak muncul tidak disimpan (bobotnya 0).
"""

import math
from collections import Counter


class VectorSpaceModel:
    def __init__(self, docs_tokens: list[list[str]]):
        self.total_docs = len(docs_tokens)
        self.document_frequency = self._count_document_frequency(docs_tokens)
        self.idf = self._compute_idf()
        self.doc_vectors = [self.build_vector(tokens) for tokens in docs_tokens]

    # -----------------------------------------------------------------------
    # DF dan IDF
    # -----------------------------------------------------------------------
    def _count_document_frequency(self, docs_tokens: list[list[str]]) -> dict[str, int]:
        document_frequency = Counter()
        for tokens in docs_tokens:
            for term in set(tokens):  # set() -> tiap dokumen dihitung sekali per term
                document_frequency[term] += 1
        return document_frequency

    def _compute_idf(self) -> dict[str, float]:
        idf = {}
        for term, df in self.document_frequency.items():
            idf[term] = math.log10((self.total_docs + 1) / (df + 1)) + 1
        return idf

    # -----------------------------------------------------------------------
    # Vektor TF-IDF (dipakai untuk dokumen maupun query)
    # -----------------------------------------------------------------------
    def build_vector(self, tokens: list[str]) -> dict[str, float]:
        term_counts = Counter(tokens)

        vector = {}
        for term, count in term_counts.items():
            if term not in self.idf:  # term query yang tidak ada di koleksi diabaikan
                continue
            tf = 1 + math.log10(count)
            vector[term] = tf * self.idf[term]
        return vector

    # -----------------------------------------------------------------------
    # Cosine similarity
    # -----------------------------------------------------------------------
    def cosine_similarity(self, vector_a: dict[str, float], vector_b: dict[str, float]) -> float:
        dot_product = sum(weight * vector_b.get(term, 0.0) for term, weight in vector_a.items())
        length_a = math.sqrt(sum(weight ** 2 for weight in vector_a.values()))
        length_b = math.sqrt(sum(weight ** 2 for weight in vector_b.values()))

        if length_a == 0 or length_b == 0:
            return 0.0
        return dot_product / (length_a * length_b)

    # -----------------------------------------------------------------------
    # Pencarian
    # -----------------------------------------------------------------------
    def score_documents(self, query_tokens: list[str]) -> list[float]:
        """Skor cosine similarity setiap dokumen terhadap query (urutan = urutan dokumen)."""
        query_vector = self.build_vector(query_tokens)
        return [
            self.cosine_similarity(query_vector, doc_vector)
            for doc_vector in self.doc_vectors
        ]
