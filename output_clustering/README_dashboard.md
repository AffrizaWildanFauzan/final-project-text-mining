# Panduan output untuk Streamlit
- model_bundle.joblib + model_utils.py: model dan fungsi inferensi; muat hanya artefak tepercaya.
- model_metadata.json, requirements_streamlit.txt: versi paket, konfigurasi dan provenance.
- audit_cleaning.csv, cve_clean.csv, eda_*.csv: halaman Dataset/EDA.
- preprocessing_audit.csv, preprocessing_word_frequency.csv, preprocessing_residual_stopwords.csv, preprocessing_examples.csv, vocabulary_stopword_audit.csv: halaman Preprocessing.
- feature_info.csv, hasil_pengujian.csv, s5_ranking.csv, model_selection_audit.csv, s6_topic_modelling.csv, s6_topics.csv: halaman Eksperimen (filter scenario dan partition).
- template_audit.csv, template_examples.csv: halaman Preprocessing (efek P4).
- final_metrics.csv, stability.csv, holdout_metrics.csv: halaman Overview dan Evaluasi.
- hasil_clustering.csv: train final dengan cluster, cluster_name, x/y, distance, CVE/CWE.
- cluster_terms.csv, cluster_examples.csv, cluster_cwe.csv: halaman Cluster Explorer; nama tentatif harus ditandai.
- holdout_predictions.csv, holdout_review_30.csv, prediction_tests.csv: halaman pengujian.
- split_manifest.csv dan excluded_train.csv: audit split dan eligibility.
- figures/ dan ringkasan_laporan.md: bahan laporan.

Contoh integrasi (dari folder project):
```python
import sys, joblib
from pathlib import Path
sys.path.insert(0, str(Path('output_clustering').resolve()))
from model_utils import predict_text
bundle = joblib.load('output_clustering/model_bundle.joblib')
print(predict_text('SQL injection in a web application', bundle))
```
Gunakan versi dependensi yang disimpan. Versi Streamlit tidak dipatok karena aplikasi belum dibuat. Jarak P95 bukan probabilitas; jangan gunakan hasil sebagai diagnosis keamanan resmi. Untuk aplikasi, cache model dengan st.cache_resource dan tabel dengan st.cache_data; jangan refit dari UI.
