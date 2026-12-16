# CVE Text Clustering — Prototipe Streamlit

Final project mata kuliah **Text Mining**, topik **Text Clustering / Topic Modelling**.
Aplikasi ini mengelompokkan deskripsi kerentanan perangkat lunak (CVE) berdasarkan kemiripan teks
dan menampilkan hasil evaluasi serta visualisasinya.

- **Dataset:** [NVD CVE & CWE Vulnerability Dataset (1999–2025)](https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025)
  dari Hugging Face (asal National Vulnerability Database). Dipakai CVE tahun 2020–2025, sampel acak 15.000
  deskripsi unik (seed 42). Korpus akhir setelah cleaning dan deduplikasi berisi 14.812 dokumen
  (train 13.330, holdout 1.482).
- **Model final:** preprocessing P4 (P2 + penghapusan template vendor) + TF-IDF (unigram dan bigram,
  10.000 fitur) + SVD 100 dimensi + K-Means dengan k=16.
- **Pembanding:** P1–P4, BoW vs TF-IDF, k=5–25, K-Means vs Agglomerative Ward, LDA dan NMF (skenario S1–S6).

## Isi folder

```
cve-clustering-streamlit/
├── app.py                     # aplikasi Streamlit (7 halaman)
├── requirements.txt
├── team.csv                   # tabel Nama – NRP – Tahapan – Skenario (isi data anggota di sini)
├── .streamlit/config.toml
├── notebooks/
│   └── text_mining_cve_clustering_v4.ipynb   # notebook eksperimen (sudah dijalankan, lengkap dengan output)
└── output_clustering/         # artefak hasil notebook: model, tabel, grafik
    ├── model_bundle.joblib    # vectorizer + SVD + K-Means + nama cluster
    ├── model_utils.py         # preprocessing dan fungsi prediksi (sama dengan notebook)
    └── *.csv, figures/, ...
```

## Halaman aplikasi

| Halaman | Isi |
|---|---|
| Ringkasan | Deskripsi proyek, sumber data, metrik model final (silhouette, DBI, NMI train/holdout, ARI), ukuran cluster |
| Dataset & EDA | Tahapan cleaning, panjang dokumen, distribusi tahun, severity, 15 CWE teratas |
| Preprocessing | Demo P1–P4 untuk teks bebas, efek penghapusan template, audit kosakata dan frekuensi kata |
| Eksperimen | Tab S1–S6 dan holdout: tabel dan grafik interaktif, audit pemilihan model, stabilitas |
| Eksplorasi Cluster | Proyeksi 2D, **word cloud** per cluster, kata kunci, distribusi CWE, contoh dokumen |
| Prediksi Teks Baru | **Input teks** atau **unggah file CSV/TXT** → cluster, jarak ke centroid, dan hasil yang bisa diunduh |
| Tim & Jobdesc | Tabel pembagian tugas dari `team.csv` dan provenance model |

## Menjalankan secara lokal

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`. Model tidak dilatih ulang: semua angka dibaca dari `output_clustering/`.

## Deploy ke Streamlit Community Cloud

1. Unggah isi folder ini ke repositori GitHub. Ukuran terbesar per file sekitar 18 MB, masih di bawah batas
   GitHub 100 MB.
2. Di <https://share.streamlit.io>, pilih **New app**, pilih repositori, lalu isi *Main file path* dengan `app.py`.
3. Pilih Python 3.11 atau lebih baru.

## Memperbarui artefak setelah menjalankan ulang notebook

Notebook di Colab menghasilkan `output_clustering.zip`. Bila notebook dijalankan ulang, misalnya setelah mengisi
`MANUAL_LABELS`:

1. Ganti folder `output_clustering/` dengan isi ZIP yang baru.
2. Samakan versi scikit-learn di `requirements.txt` dengan versi di `output_clustering/requirements_streamlit.txt`.
   Model `.joblib` hanya aman dimuat dengan versi scikit-learn yang sama dengan saat model dibuat.
3. Jalankan ulang aplikasi.

## Catatan penting untuk laporan dan presentasi

- Silhouette, NMI dan ARI **bukan akurasi**. Clustering tidak punya label benar; CWE hanya pembanding eksternal.
- Setiap teks yang punya kata dikenal pasti dipetakan ke salah satu cluster, termasuk teks yang bukan deskripsi
  kerentanan. Jarak ke centroid bukan probabilitas.
- Nama cluster masih **tentatif**, disusun otomatis dari kata kunci, sampai kelompok meninjau dan mengisi
  `MANUAL_LABELS` di notebook.
- Tangkapan layar halaman-halaman aplikasi dapat dipakai sebagai lampiran laporan sesuai ketentuan FP.
