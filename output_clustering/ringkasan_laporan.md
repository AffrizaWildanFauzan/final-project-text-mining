# Ringkasan hasil penelitian CVE Clustering

- Data awal: 280,694; korpus setelah preprocessing: 14,812; train layak: 13,330; holdout: 1,482; train dikeluarkan: 0.
- S1 (baseline TF-IDF, k=10): preprocessing terbaik P2, silhouette 0.097970.
- S2 (baseline P3, k=10): fitur terbaik BoW, silhouette 0.117841.
- S3 (P3 + TF-IDF): k terbaik 25 dari 5–25.
- Template vendor (P4): 30.5% dokumen korpus memuat sedikitnya satu frasa template; rata-rata 7.0 token dihapus per dokumen tersebut.
- S5: 168 kombinasi diuji. Pilihan k per ruang fitur dan NMI-nya ada di `model_selection_audit.csv`. Konfigurasi terpilih **P4 + TF-IDF + K-Means, k=16** (k dari elbow inertia; aturan toleransi silhouette/DBI akan memberi k=19; NMI CWE train 0.372088, ARI antar-seed 0.623199). Sebagai pembanding, aturan v3 (silhouette lintas ruang, P2–P4) akan memilih P2 + BoW, k=22. P1 hanya baseline. Fallback ukuran: False.
- S6 pada k=16: NMI CWE K-Means 0.372088, LDA 0.280656, NMF 0.351602; koherensi UMass -1.735453, -2.312537, -1.753403; ARI terhadap K-Means: LDA 0.207019, NMF 0.295745.
- Audit preprocessing (train awal): residu stopword P2/P3/P4 = 0, 0, 0 menurut daftar aktif (bukan jaminan semua kata generik hilang).
- S4b pada 8,000 dokumen identik: silhouette K-Means 0.122468; Ward 0.097434. Runtime fitting 1.470969 dan 2.929156 detik. K-Means digunakan untuk prototipe karena mendukung prediksi centroid.
- Model final train: silhouette 0.125274, DBI 3.037131, CH 325.094799, NMI CWE 0.372088 (n=11,864), rata-rata ARI antar-seed 0.623199.
- Cluster terbesar: 11 (2,774 dokumen); terkecil: 0 (165). Nama yang belum ditinjau bersifat tentatif (0/16 nama manual).
- Holdout: 1,482/1,482 berhasil dipetakan (coverage 100.00%); silhouette 0.126099, NMI CWE 0.422211 (n=1,326). Coverage bukan akurasi.
- Batasan: sampel CVE >=2020, split acak bukan temporal, kemungkinan near-duplicate, pola template hanya mencakup sumber yang didaftar (template lain dan nama produk masih bisa memengaruhi cluster), pembobotan leksikal dan SVD, silhouette yang terus naik seiring k sehingga k diambil dari elbow (indikator heuristik, bukan optimum pasti), CWE bukan ground truth cluster dan ikut dipakai memilih ruang fitur, jarak centroid bukan confidence. Nilai terbaik terbatas pada rentang k yang diuji.
