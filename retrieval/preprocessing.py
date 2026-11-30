"""
TEXT PREPROCESSING

Mengubah teks mentah (dokumen maupun query) menjadi daftar term siap indeks.
Urutan tahapannya sama dengan notebook:

    1. Case folding       -> huruf kecil semua
    2. Tokenization       -> pecah teks menjadi kata
    3. Normalisasi        -> buang aksen, ubah singkatan, buang token aneh
    4. Stopword removal   -> buang kata umum ("yang", "di", "dan", ...)
    5. Stemming           -> ubah ke kata dasar ("menyelamatkan" -> "selamat")

Dokumen dan query WAJIB melewati fungsi yang sama (preprocess_text),
supaya term di query bisa cocok dengan term di indeks.
"""

import json
import os
import re
import unicodedata

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# Singkatan / variasi kata -> bentuk baku
KAMUS_NORMALISASI = {
    "yg": "yang",
    "dg": "dengan",
    "dgn": "dengan",
    "utk": "untuk",
    "tdk": "tidak",
    "tak": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "bgt": "sangat",
    "dr": "dari",
    "pd": "pada",
    "krn": "karena",
    "sdh": "sudah",
    "blm": "belum",
    "sci": "scifi",
    "fi": "scifi",
}

# Kata negasi dipertahankan karena bisa mengubah makna pencarian
KATA_DIPERTAHANKAN = {"tidak", "bukan", "tanpa"}

STOP_WORDS = set(StopWordRemoverFactory().get_stop_words()) - KATA_DIPERTAHANKAN

_stemmer = StemmerFactory().create_stemmer()
_stem_cache = {}  # kata -> kata dasar, supaya kata yang sama tidak di-stem berulang


# ---------------------------------------------------------------------------
# 1. Case folding
# ---------------------------------------------------------------------------
def case_folding(text: str) -> str:
    return text.lower()


# ---------------------------------------------------------------------------
# 2. Tokenization
# ---------------------------------------------------------------------------
def tokenize_text(text: str) -> list[str]:
    """Mengambil setiap kata/angka. Tanda baca otomatis terbuang."""
    return re.findall(r"\b\w+\b", text)


# ---------------------------------------------------------------------------
# 3. Normalisasi
# ---------------------------------------------------------------------------
def strip_accents(text: str) -> str:
    """Membuang aksen: "é" -> "e"."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def normalize_tokens(tokens: list[str]) -> list[str]:
    normalized = []
    for token in tokens:
        token = strip_accents(token)
        token = KAMUS_NORMALISASI.get(token, token)

        # Hanya simpan token berisi huruf a-z / angka (buang karakter non-latin)
        if re.fullmatch(r"[a-z0-9]+", token):
            normalized.append(token)
    return normalized


# ---------------------------------------------------------------------------
# 4. Stopword removal
# ---------------------------------------------------------------------------
def remove_stopwords(tokens: list[str]) -> list[str]:
    """Membuang stopword dan token 1 karakter."""
    return [token for token in tokens if token not in STOP_WORDS and len(token) > 1]


# ---------------------------------------------------------------------------
# 5. Stemming
# ---------------------------------------------------------------------------
def stem_word(word: str) -> str:
    if word not in _stem_cache:
        _stem_cache[word] = _stemmer.stem(word)
    return _stem_cache[word]


def stem_tokens(tokens: list[str]) -> list[str]:
    stems = [stem_word(token) for token in tokens]
    return [stem for stem in stems if stem != ""]


# Stemming Sastrawi lambat (ribuan kata unik bisa makan beberapa menit).
# Hasilnya disimpan ke file supaya aplikasi cepat saat dinyalakan lagi.
def load_stem_cache(path: str) -> None:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            _stem_cache.update(json.load(file))


def save_stem_cache(path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(_stem_cache, file, ensure_ascii=False, indent=0, sort_keys=True)


# ---------------------------------------------------------------------------
# Pipeline lengkap
# ---------------------------------------------------------------------------
def preprocess_text(text: str) -> list[str]:
    """Teks mentah -> daftar term siap indeks."""
    text = case_folding(text)
    tokens = tokenize_text(text)
    tokens = normalize_tokens(tokens)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return tokens
