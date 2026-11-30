"""
APLIKASI WEB - Sistem Temu Kembali Informasi Film (Kelompok 10)

File ini hanya mengurus halaman web:
    menerima query dari form -> memanggil SearchEngine -> menampilkan hasil di HTML.
Semua logika retrieval ada di folder retrieval/.

Cara menjalankan:
    python app.py
lalu buka http://127.0.0.1:8000 di browser.
"""

import os

from flask import Flask, render_template, request

from retrieval.search_engine import SearchEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "film_plot_id_100_1.csv")
STEM_CACHE_PATH = os.path.join(BASE_DIR, "data", "stem_cache.json")

METHODS = {
    "vsm": "Vector Space Model (TF-IDF + Cosine Similarity)",
    "boolean": "Boolean Retrieval (AND, OR, NOT)",
}
TOP_K_CHOICES = [5, 10]


app = Flask(__name__)

print("Membangun indeks dari dataset...")
search_engine = SearchEngine(DATASET_PATH, STEM_CACHE_PATH)
print(f"Indeks siap: {len(search_engine.documents)} dokumen.")


@app.route("/")
def index():
    # 1. Ambil input dari form
    query = request.args.get("query", "").strip()
    method = request.args.get("method", "vsm")
    top_k = request.args.get("top_k", 5, type=int)

    # 2. Jika nilainya tidak dikenal, pakai nilai bawaan
    if method not in METHODS:
        method = "vsm"
    if top_k not in TOP_K_CHOICES:
        top_k = 5

    # 3. Jalankan pencarian sesuai metode yang dipilih
    search_result = None
    if query:
        if method == "boolean":
            search_result = search_engine.search_boolean(query, top_k)
        else:
            search_result = search_engine.search_vsm(query, top_k)

    # 4. Tampilkan halaman
    return render_template(
        "index.html",
        query=query,
        method=method,
        top_k=top_k,
        methods=METHODS,
        top_k_choices=TOP_K_CHOICES,
        search_result=search_result,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
