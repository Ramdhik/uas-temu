INTERNAL

# Pencarian Film - UAS Sistem Temu Kembali Informasi (Kelompok 10)

Aplikasi web sederhana untuk mencari film dari 100 plot berbahasa Indonesia
dengan dua model: **Boolean Retrieval** dan **Vector Space Model (TF-IDF + Cosine Similarity)**.
Kodenya dipindahkan dari notebook `Preprocessing_Project_Akhir_Kelompok_10.ipynb`.

## Cara menjalankan

```bash
python -m pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:8000 di browser.

## Struktur folder

```
uas-ir-kelompok-10/
├── app.py                    Halaman web (Flask). Tidak ada logika retrieval di sini.
├── templates/
│   └── index.html            Tampilan: form pencarian dan tabel hasil.
├── retrieval/
│   ├── preprocessing.py      Case folding, tokenization, normalisasi, stopword, stemming.
│   ├── boolean_model.py      Model 1: inverted index + operator AND, OR, NOT.
│   ├── vsm_model.py          Model 2: TF, IDF, TF-IDF, cosine similarity.
│   └── search_engine.py      Membaca dataset, membangun kedua model, ranking + Top-k.
├── data/
│   ├── film_plot_id_100_1.csv   Dataset (kolom: id, judul, tahun, plot).
│   └── stem_cache.json          Hasil stemming yang disimpan (dibuat otomatis).
├── requirements.txt
└── README.md
```

## Alur program

```
Browser  ->  app.py  ->  search_engine.py  ->  preprocessing.py   (query diproses)
                                           ->  boolean_model.py   (jika metode Boolean)
                                           ->  vsm_model.py       (jika metode VSM)
         <-  index.html  <-  hasil: rank, id, judul, tahun, skor, plot
```

## Hubungan dengan notebook

| Bagian notebook              | File                        |
|------------------------------|-----------------------------|
| DATA PREPROCESSING           | `retrieval/preprocessing.py` |
| MODEL 1 - BOOLEAN RETRIEVAL  | `retrieval/boolean_model.py` |
| MODEL 2 - VECTOR SPACE MODEL | `retrieval/vsm_model.py`     |
| SIMULASI                     | `app.py` + `templates/index.html` |

Rumus yang dipakai sama dengan notebook:

- TF = 1 + log10(tf)
- IDF = log10((N + 1) / (df + 1)) + 1
- Bobot = TF x IDF, kemiripan = cosine similarity

## Contoh query

| Metode  | Query                                  | Hasil yang diharapkan                    |
|---------|----------------------------------------|------------------------------------------|
| Boolean | `robot OR alien`                       | 9 dokumen                                |
| Boolean | `cinta AND NOT sihir`                  | 27 dokumen                               |
| Boolean | `antariksa AND NOT jupiter`            | 9 dokumen                                |
| VSM     | `petualangan luar angkasa robot alien` | Rank 1: Men in Black (skor 0,1088)       |
| VSM     | `film mengenai kriminal italia`        | Rank 1: The Godfather (skor 0,0736)      |

Angka di atas sama dengan output notebook.

## Yang berbeda dari notebook

1. Query VSM memakai `preprocess_text` yang sama dengan dokumen
   (di notebook memanggil `normalize_query_term` yang tidak didefinisikan).
2. Ada tie-breaking: jika skor sama, ID dokumen yang lebih kecil didahulukan.
3. VSM hanya menampilkan dokumen dengan skor di atas 0.
4. Boolean: `(a OR b) c` dan `NOT NOT a` sekarang dihitung dengan benar.
5. Vektor disimpan sebagai dictionary `{term: bobot}`, bukan matriks numpy. Hasil skornya sama.

## Catatan

- `data/stem_cache.json` menyimpan hasil stemming Sastrawi supaya aplikasi langsung siap.
  Jika file ini dihapus, aplikasi akan membuatnya lagi saat dinyalakan (bisa beberapa menit).
- Sumber dataset: Hugging Face `Coder-Dragon/wikipedia-movies` (plot dari Wikipedia, CC BY-SA),
  100 film dipilih dan plotnya diterjemahkan ke bahasa Indonesia.
