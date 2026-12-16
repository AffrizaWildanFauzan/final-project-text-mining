"""Prototipe Streamlit — Clustering Deskripsi Kerentanan Perangkat Lunak (CVE).

Final Project Text Mining (topik Text Clustering / Topic Modelling).
Semua angka dibaca dari artefak notebook di folder `output_clustering/`;
aplikasi tidak melatih ulang model.
"""
from __future__ import annotations

import io
import json
import sys
from collections import Counter
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
OUT = BASE / "output_clustering"
sys.path.insert(0, str(OUT))
from model_utils import TEMPLATE_GROUPS, preprocess, predict_text, strip_templates  # noqa: E402
from ui import brand, flow, hero, inject_css, record_card, section  # noqa: E402

st.set_page_config(page_title="CVE Text Clustering", page_icon="🛡️", layout="wide")
inject_css()
CHART_H = 320

DATASET_URL = "https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025"
PAGES = [
    "Ringkasan",
    "Prediksi Teks Baru",
    "Eksplorasi Cluster",
    "Dataset & EDA",
    "Preprocessing",
    "Skenario Pengujian",
]


# --------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Memuat model…")
def load_bundle():
    return joblib.load(OUT / "model_bundle.joblib")


@st.cache_data(show_spinner=False)
def csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(OUT / name, **kw)


@st.cache_data(show_spinner=False)
def metadata() -> dict:
    return json.loads((OUT / "model_metadata.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Memuat hasil clustering…")
def train_clusters() -> pd.DataFrame:
    cols = ["CVE-ID", "text", "CWE-ID", "year", "P4", "cluster", "distance", "x", "y", "cluster_name"]
    df = pd.read_csv(OUT / "hasil_clustering.csv", usecols=lambda c: c in cols)
    df["cluster"] = df["cluster"].astype(int)
    return df


@st.cache_data(show_spinner=False)
def cluster_word_counts(column: str = "P4") -> dict[int, Counter]:
    df = train_clusters()
    return {int(k): Counter(w for doc in g[column].dropna() for w in doc.split()) for k, g in df.groupby("cluster")}


def cluster_label(k: int, names: dict) -> str:
    return f"{k} — {names.get(int(k), f'Cluster {k}')}"


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def wordcloud_or_bar(freqs: Counter, key: str):
    """Tampilkan word cloud; bila paket wordcloud tidak tersedia, tampilkan bar chart."""
    top = dict(freqs.most_common(150))
    if not top:
        st.info("Tidak ada kata untuk ditampilkan.")
        return
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt

        from matplotlib.colors import ListedColormap

        cmap = ListedColormap(["#18212F", "#2450B8", "#1B3A80", "#D9962B", "#B83A44", "#5D6778"])
        wc = WordCloud(width=900, height=420, background_color="white", colormap=cmap,
                       random_state=42).generate_from_frequencies(top)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
    except ImportError:
        data = pd.DataFrame(freqs.most_common(20), columns=["kata", "frekuensi"])
        st.altair_chart(alt.Chart(data).mark_bar().encode(
            x="frekuensi:Q", y=alt.Y("kata:N", sort="-x")), width="stretch")
        st.caption("Paket `wordcloud` belum terpasang; ditampilkan 20 kata tersering.")


# --------------------------------------------------------------------------- pages
def page_ringkasan():
    meta, bundle = metadata(), load_bundle()
    final = csv("final_metrics.csv").iloc[0]
    hold = csv("holdout_metrics.csv").iloc[0]
    m = meta["model"]
    names = bundle["cluster_names"]
    ex = csv("cluster_examples.csv")
    ex = ex[ex.kind.eq("centroid")]
    sizes = csv("cluster_terms.csv").set_index("cluster")["jumlah"]
    ex = ex.assign(n=ex["text"].str.len(), size=ex["cluster"].map(sizes))
    readable = ex[ex.n.between(140, 320)]
    sample = (readable if not readable.empty else ex).sort_values("size", ascending=False).iloc[0]

    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown(
            f'''<div class="lead"><h2>Ribuan laporan kerentanan, dikelompokkan dari teksnya saja</h2>
            <p>Model membaca deskripsi CVE dan mengelompokkannya ke {m["k"]} cluster berdasarkan kemiripan kata.
            Label CWE tidak ikut dibaca model; CWE hanya dipakai untuk menilai hasilnya.</p>
            <dl class="facts">
              <dt>Dataset</dt><dd><a href="{DATASET_URL}">NVD CVE &amp; CWE 1999–2025</a> (Hugging Face)</dd>
              <dt>Cakupan</dt><dd>CVE 2020–2025, {meta["sample_size"]:,} deskripsi unik</dd>
              <dt>Model</dt><dd>{m["preprocessing"]} + {m["feature"]} + SVD 100 + {m["algorithm"]}, k = {m["k"]}</dd>
              <dt>Data</dt><dd>{meta["n_train"]:,} train, {meta["n_holdout"]:,} holdout</dd>
            </dl></div>''', unsafe_allow_html=True)
    with right:
        record_card(sample["CVE-ID"], sample["CWE-ID"], sample["text"], cluster_label(int(sample["cluster"]), names))
        st.caption("Contoh nyata dari dataset: salah satu dokumen terdekat ke pusat cluster-nya. "
                   "Coba teks Anda sendiri di halaman Prediksi Teks Baru.")

    section("Hasil evaluasi", "Silhouette, NMI dan ARI bukan akurasi — tidak ada label 'benar' untuk cluster.")
    c = st.columns(5)
    c[0].metric("Silhouette (train)", fmt(final["silhouette"]), help="Semakin tinggi semakin baik; -1 s.d. 1")
    c[1].metric("Davies-Bouldin", fmt(final["DBI"]), help="Semakin rendah semakin baik")
    c[2].metric("NMI vs CWE (train)", fmt(final["nmi_cwe"]), help="0–1; kesesuaian cluster dengan CWE")
    c[3].metric("NMI vs CWE (holdout)", fmt(hold["nmi_cwe"]), help="Data yang tidak dipakai saat fitting")
    c[4].metric("Stabilitas ARI", fmt(final["mean_ARI"]), help="Kemiripan partisi antar inisialisasi (seed)")

    section("Alur penelitian")
    flow(["Pengumpulan data", "Cleaning & EDA", "Preprocessing P1–P4", "Deduplikasi", "Split 90/10",
          "BoW / TF-IDF + SVD", "Skenario S1–S6", "Model final", "Interpretasi", "Uji holdout", "Prototipe"])

    section("Ukuran cluster", "Warna menunjukkan porsi CWE dominan di tiap cluster. Nama cluster bersifat tentatif.")
    terms = csv("cluster_terms.csv")
    terms["label"] = [cluster_label(k, bundle["cluster_names"]) for k in terms["cluster"]]
    with st.container(border=True):
        st.altair_chart(alt.Chart(terms).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("jumlah:Q", title="Jumlah dokumen"),
            y=alt.Y("label:N", sort="-x", title=None),
            color=alt.Color("dominant_cwe_share:Q", title="Porsi CWE dominan", scale=alt.Scale(scheme="blues")),
            tooltip=["label", "jumlah", alt.Tooltip("persentase:Q", format=".1f"), "dominant_cwe",
                     alt.Tooltip("dominant_cwe_share:Q", format=".2f")]).properties(height=28 * len(terms)),
            width="stretch")


def bar(data: pd.DataFrame, x: str, y: str, sort: str = "-x", height: int = CHART_H, **kw) -> None:
    st.altair_chart(alt.Chart(data).mark_bar(cornerRadiusEnd=2).encode(
        x=x, y=alt.Y(y, sort=sort), **kw).properties(height=height), width="stretch")


def page_eda():
    hero("Dataset & EDA", "Tahapan cleaning, statistik panjang teks, dan distribusi data CVE.")
    audit = csv("audit_cleaning.csv")
    section("Tahapan cleaning", "Syarat FP: minimal 5.000 dokumen setelah cleaning dan penghapusan duplikat — terpenuhi.")
    st.dataframe(audit, hide_index=True, width="stretch")

    clean = csv("cve_clean.csv", usecols=["CVE-ID", "year", "SEVERITY"])
    lengths = csv("eda_lengths.csv")
    stats = csv("eda_statistics.csv")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Panjang deskripsi (token)")
        with st.container(border=True):
            st.altair_chart(alt.Chart(lengths).mark_bar().encode(
                x=alt.X("token_length:Q", bin=alt.Bin(maxbins=40), title="Jumlah token"),
                y=alt.Y("count():Q", title="Jumlah dokumen")).properties(height=CHART_H), width="stretch")
    with c2:
        section("Distribusi tahun CVE")
        yc = clean["year"].value_counts().sort_index().rename_axis("tahun").reset_index(name="jumlah")
        with st.container(border=True):
            bar(yc, "tahun:O", "jumlah:Q", sort=None)
    with st.expander("Statistik panjang teks"):
        st.dataframe(stats, hide_index=True, width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("15 CWE teratas", "CWE tidak dipakai sebagai fitur; hanya untuk evaluasi dan interpretasi.")
        with st.container(border=True):
            bar(csv("eda_cwe.csv").head(15), "jumlah:Q", "CWE-ID:N", height=380)
    with c2:
        if clean["SEVERITY"].notna().any():
            section("Severity", "Distribusi tingkat keparahan CVE.")
            sc = clean["SEVERITY"].fillna("(kosong)").value_counts().rename_axis("severity").reset_index(name="jumlah")
            with st.container(border=True):
                bar(sc, "severity:N", "jumlah:Q", sort=None, height=380)


def page_preprocessing():
    hero("Preprocessing", "Empat varian preprocessing (P1–P4) yang dibandingkan pada skenario S1.")
    st.info(
        "- **P1:** case folding, hapus URL, ID CVE, angka dan simbol, tokenisasi (baseline).\n"
        "- **P2:** P1 + stopword bahasa Inggris dan stopword domain (negasi dan istilah teknis dipertahankan).\n"
        "- **P3:** P2 + Porter stemming.\n"
        "- **P4 (dipakai model final):** hapus frasa template vendor, lalu langkah P2.")

    section("Coba preprocessing", "Ubah teks di bawah untuk melihat hasil tiap mode secara langsung.")
    default = ("A vulnerability classified as critical was found in SourceCodester Online Shop 1.0. "
               "The manipulation of the argument id leads to sql injection. The attack can be launched remotely. "
               "The exploit has been disclosed to the public and may be used.")
    text = st.text_area("Teks CVE", default, height=120, key="pre_text")
    cleaned, groups = strip_templates(text, True)
    rows = [{"Mode": m, "Hasil": preprocess(text, m) or "(kosong)"} for m in ["P1", "P2", "P3", "P4"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Template terdeteksi: " + (", ".join(sorted(groups)) if groups else "tidak ada"))

    section("Efek penghapusan template (P4)")
    ta = csv("template_audit.csv")
    with st.expander("Tabel audit template"):
        st.dataframe(ta.round(2), hide_index=True, width="stretch")
    st.altair_chart(alt.Chart(ta[ta.kelompok_template != "Semua kelompok"]).mark_bar().encode(
        x=alt.X("persen_dokumen:Q", title="% dokumen"), y=alt.Y("kelompok_template:N", sort="-x", title=None),
        tooltip=["kelompok_template", "jumlah_dokumen", alt.Tooltip("persen_dokumen:Q", format=".2f"),
                 alt.Tooltip("rata2_token_dihapus_P2_ke_P4:Q", format=".1f")]), width="stretch")
    with st.expander("Contoh sebelum/sesudah P4"):
        st.dataframe(csv("template_examples.csv"), hide_index=True, width="stretch")

    section("Audit kosakata per mode (train)")
    pa = csv("preprocessing_audit.csv")
    st.dataframe(pa.round(4), hide_index=True, width="stretch")
    wf = csv("preprocessing_word_frequency.csv")
    mode = st.selectbox("Frekuensi kata pada mode", ["Raw", "P1", "P2", "P3", "P4"], index=4)
    top = wf[wf["mode"].eq(mode)].head(25)
    st.altair_chart(alt.Chart(top).mark_bar().encode(
        x="count:Q", y=alt.Y("token:N", sort="-x"),
        color=alt.Color("is_stopword:N", title="stopword", scale=alt.Scale(range=["#4c78a8", "#e45756"]))),
        width="stretch")


def page_eksperimen():
    hero("Skenario Pengujian", "Enam skenario (S1–S6) ditambah uji holdout. Setiap anggota bertanggung jawab atas minimal satu skenario.")
    res = csv("hasil_pengujian.csv")
    tabs = st.tabs(["S1 Preprocessing", "S2 Fitur", "S3 Jumlah cluster", "S4 Algoritma",
                    "S5 Seleksi model", "S6 Topic modelling", "Holdout"])
    show = ["preprocessing", "feature", "algorithm", "k", "silhouette", "DBI", "CH", "nmi_cwe", "min_cluster", "runtime_s"]

    with tabs[0]:
        st.info("TF-IDF + K-Means, k=10; membandingkan P1–P4.")
        d = res[res.scenario.eq("S1")]
        st.dataframe(d[show].round(4), hide_index=True, width="stretch")
        long = d.melt(id_vars="preprocessing", value_vars=["silhouette", "nmi_cwe"], var_name="metrik")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("preprocessing:N", title=None), y="value:Q", color=alt.Color("preprocessing:N", legend=None),
            column=alt.Column("metrik:N", title=None)).properties(width=260, height=260))
        st.caption("Silhouette antar mode tidak sepenuhnya setara karena kosakatanya berbeda; NMI tidak bergantung ruang fitur.")
    with tabs[1]:
        st.info("P3 + K-Means, k=10; membandingkan BoW dan TF-IDF.")
        d = res[res.scenario.eq("S2")]
        st.dataframe(d[show].round(4), hide_index=True, width="stretch")
    with tabs[2]:
        st.info("P3 + TF-IDF + K-Means, k = 5–25.")
        d = res[res.scenario.eq("S3")]
        metric = st.radio("Metrik", ["silhouette", "DBI", "CH", "inertia", "nmi_cwe"], horizontal=True, key="s3m")
        st.altair_chart(alt.Chart(d).mark_line(point=True).encode(x="k:O", y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False))),
                        width="stretch")
        st.dataframe(d[show + ["inertia"]].round(4), hide_index=True, width="stretch")
    with tabs[3]:
        st.info("K-Means vs Agglomerative (Ward) pada 8.000 dokumen train yang sama. S4: P3 + TF-IDF + k terbaik S3; "
                    "S4b: konfigurasi final.")
        d = res[res.scenario.isin(["S4", "S4b"])]
        st.dataframe(d[["scenario"] + show].round(4), hide_index=True, width="stretch")
    with tabs[4]:
        st.info("Semua kombinasi P1–P4 × BoW/TF-IDF × k=5–25 (168). Model final memakai P4; k dari elbow inertia "
                    "karena silhouette terus naik seiring k; BoW vs TF-IDF dipilih dengan NMI dan stabilitas ARI.")
        d = res[res.scenario.eq("S5")].assign(konfigurasi=lambda x: x.preprocessing + " + " + x.feature)
        metric = st.radio("Metrik", ["silhouette", "DBI", "nmi_cwe", "inertia"], horizontal=True, key="s5m")
        st.altair_chart(alt.Chart(d).mark_line(point=True).encode(
            x="k:O", y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False)), color="konfigurasi:N",
            tooltip=["konfigurasi", "k", alt.Tooltip(f"{metric}:Q", format=".4f")]), width="stretch")
        st.altair_chart(alt.Chart(d).mark_rect().encode(
            x="k:O", y="konfigurasi:N", color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="blues")),
            tooltip=["konfigurasi", "k", alt.Tooltip(f"{metric}:Q", format=".4f")]), width="stretch")
        section("Audit pemilihan model")
        st.dataframe(csv("model_selection_audit.csv").round(4), hide_index=True, width="stretch")
        st.dataframe(csv("stability.csv").round(4), hide_index=True, width="stretch")
    with tabs[5]:
        st.info("LDA (pada BoW) dan NMF (pada TF-IDF) dibandingkan dengan K-Means pada jumlah topik yang sama. "
                    "UMass lebih mendekati 0 = topik lebih koheren.")
        d = csv("s6_topic_modelling.csv")
        st.dataframe(d[["algorithm", "k", "nmi_cwe", "umass_mean", "largest_share", "empty_topics", "ari_vs_kmeans",
                        "runtime_s"]].round(4), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        for col, metric, title in [(c1, "nmi_cwe", "NMI vs CWE"), (c2, "umass_mean", "Koherensi UMass")]:
            col.altair_chart(alt.Chart(d).mark_line(point=True).encode(
                x="k:O", y=alt.Y(f"{metric}:Q", title=title, scale=alt.Scale(zero=False)), color="algorithm:N"),
                width="stretch")
        topics = csv("s6_topics.csv")
        a = st.selectbox("Algoritma", sorted(topics.algorithm.unique()), key="s6a")
        k = st.selectbox("Jumlah topik", sorted(topics.k.unique()), key="s6k")
        st.dataframe(topics[topics.algorithm.eq(a) & topics.k.eq(k)].round(3), hide_index=True, width="stretch")
    with tabs[6]:
        st.info("Model final memprediksi 10% data yang dipisahkan sejak awal tanpa fitting ulang.")
        st.dataframe(csv("holdout_metrics.csv").round(4), hide_index=True, width="stretch")
        st.dataframe(csv("holdout_review_30.csv"), hide_index=True, width="stretch")


def page_cluster():
    bundle = load_bundle()
    names = bundle["cluster_names"]
    hero("Eksplorasi Cluster", "Lihat sebaran dokumen, kata kunci, CWE dominan, dan contoh dokumen untuk setiap cluster.")
    df = train_clusters()
    terms = csv("cluster_terms.csv").set_index("cluster")

    options = sorted(df["cluster"].unique())
    k = st.selectbox("Pilih cluster", options, format_func=lambda c: cluster_label(c, names))
    section("Proyeksi 2D dokumen train",
            "Hanya untuk visualisasi; cluster dibentuk di ruang 100 dimensi sehingga tampak tumpang tindih. "
            "Cluster terpilih ditonjolkan.")
    sample = df.sample(min(6000, len(df)), random_state=42).copy()
    sample["label"] = [cluster_label(k, names) for k in sample["cluster"]]
    sample["terpilih"] = sample["cluster"].eq(k)
    with st.container(border=True):
        st.altair_chart(alt.Chart(sample).mark_circle(size=16).encode(
            x=alt.X("x:Q", title="SVD-1"), y=alt.Y("y:Q", title="SVD-2"),
            color=alt.Color("label:N", title="Cluster", sort=[cluster_label(c, names) for c in options]),
            opacity=alt.condition("datum.terpilih", alt.value(0.9), alt.value(0.12)),
            tooltip=["CVE-ID", "label", "CWE-ID"]).properties(height=440).interactive(), width="stretch")

    section(f"Detail cluster {cluster_label(k, names)}")
    row = terms.loc[k]
    c = st.columns(4)
    c[0].metric("Jumlah dokumen", f"{int(row['jumlah']):,}")
    c[1].metric("Porsi train", f"{row['persentase']:.1f}%")
    c[2].metric("CWE dominan", row["dominant_cwe"] or "–")
    c[3].metric("Porsi CWE dominan", fmt(row["dominant_cwe_share"], 2))

    c1, c2 = st.columns([3, 2], gap="large")
    with c1, st.container(border=True):
        st.markdown("**Word cloud (token P4)**")
        wordcloud_or_bar(cluster_word_counts()[int(k)], key=f"wc{k}")
    with c2, st.container(border=True):
        st.markdown("**Kata teratas (bobot TF-IDF rata-rata)**")
        st.caption(row["top_terms"])
        st.markdown("**Kata khas cluster**")
        st.caption(row["distinctive_terms"])
        cwe = csv("cluster_cwe.csv")
        cwe = cwe[cwe.cluster.eq(k)].head(10)
        st.markdown("**10 CWE teratas**")
        bar(cwe, "jumlah:Q", "CWE-ID:N", height=240)
    section("Contoh dokumen", "3 dokumen terdekat ke centroid dan 2 dokumen acak.")
    ex = csv("cluster_examples.csv")
    st.dataframe(ex[ex.cluster.eq(k)].drop(columns="cluster"), hide_index=True, width="stretch")

    with st.expander("Ringkasan semua cluster"):
        st.dataframe(terms.reset_index()[["cluster", "jumlah", "cluster_name", "label_status", "dominant_cwe",
                                          "dominant_cwe_share", "top_terms"]].round(3),
                     hide_index=True, width="stretch")


EXAMPLES = {
    "SQL injection": "SQL injection vulnerability in the login page of a PHP web application allows remote attackers "
                     "to execute arbitrary SQL commands via the username parameter.",
    "Cross-site scripting": "Stored cross-site scripting (XSS) in the comment field of a WordPress plugin allows "
                            "authenticated users to inject arbitrary web scripts.",
    "Buffer overflow": "A stack-based buffer overflow in the firmware of a wireless router allows remote attackers to "
                       "cause a denial of service or execute arbitrary code via a long hostname.",
    "Linux kernel": "In the Linux kernel, the following vulnerability has been resolved: net: fix use-after-free in "
                    "the socket release path.",
}


def show_prediction(result: dict, names: dict):
    if result["status"] != "ok":
        st.error(f"Teks tidak dapat dipetakan: {result['status']}.")
        return
    k = result["cluster"]
    st.success(f"Cluster **{cluster_label(k, names)}**")
    c = st.columns(3)
    c[0].metric("Cluster", k)
    c[1].metric("Jarak ke centroid", fmt(result["distance"]))
    c[2].metric("Posisi jarak", result["distance_flag"])
    if result["distance_flag"] == "di atas P95 train":
        st.warning("Jarak lebih besar daripada 95% dokumen train di cluster ini: teks kurang mirip dengan isi cluster.")
    st.caption("Setiap teks yang punya kata dikenal pasti dipetakan ke salah satu cluster, termasuk teks yang bukan "
               "deskripsi kerentanan. Jarak bukan probabilitas, dan hasil ini bukan diagnosis keamanan resmi.")


def page_prediksi():
    bundle = load_bundle()
    names = bundle["cluster_names"]
    hero("Prediksi Cluster untuk Teks Baru",
         f"Model {bundle['preprocessing']} + {bundle['feature']} + K-Means (k={bundle['k']}). Teks diproses dengan "
         "langkah yang sama seperti saat pelatihan, termasuk penghapusan template.")
    tab_text, tab_file = st.tabs(["Input teks", "Unggah file (CSV/TXT)"])

    with tab_text:
        st.session_state.setdefault("pred_text", "")

        def _fill_example():
            st.session_state["pred_text"] = EXAMPLES.get(st.session_state["pred_example"], "")

        st.selectbox("Contoh", ["(tulis sendiri)"] + list(EXAMPLES), key="pred_example", on_change=_fill_example)
        text = st.text_area("Deskripsi kerentanan (bahasa Inggris)", height=140, key="pred_text",
                            placeholder="Contoh: SQL injection in login.php allows remote attackers ...")
        if st.button("Prediksi cluster", type="primary", disabled=not text.strip()):
            result = predict_text(text, bundle)
            show_prediction(result, names)
            if result["status"] == "ok":
                with st.expander("Teks setelah preprocessing"):
                    st.code(preprocess(text, bundle["preprocessing"]), language=None)
                k = result["cluster"]
                c1, c2 = st.columns([3, 2], gap="large")
                with c1, st.container(border=True):
                    st.markdown("**Word cloud cluster**")
                    wordcloud_or_bar(cluster_word_counts()[int(k)], key=f"pwc{k}")
                with c2, st.container(border=True):
                    ex = csv("cluster_examples.csv")
                    st.markdown("**Contoh CVE di cluster ini**")
                    st.dataframe(ex[ex.cluster.eq(k) & ex.kind.eq("centroid")][["CVE-ID", "text", "CWE-ID"]],
                                 hide_index=True, width="stretch")

    with tab_file:
        st.markdown("Unggah **CSV** (pilih kolom teks) atau **TXT** (satu deskripsi per baris).")
        up = st.file_uploader("File", type=["csv", "txt"])
        if up is not None:
            if up.name.lower().endswith(".csv"):
                frame = pd.read_csv(up)
                text_cols = [c for c in frame.columns
                             if frame[c].dtype == object or pd.api.types.is_string_dtype(frame[c])]
                if not text_cols:
                    st.error("Tidak ada kolom teks pada CSV.")
                    return
                default = text_cols.index("DESCRIPTION") if "DESCRIPTION" in text_cols else 0
                col = st.selectbox("Kolom teks", text_cols, index=default)
                texts = frame[col]
            else:
                lines = [l.strip() for l in io.StringIO(up.getvalue().decode("utf-8", errors="replace")) if l.strip()]
                frame = pd.DataFrame({"text": lines})
                col, texts = "text", frame["text"]
            if len(frame) > 5000:
                st.warning("Hanya 5.000 baris pertama yang diproses.")
                frame, texts = frame.head(5000), texts.head(5000)
            preds = pd.DataFrame([predict_text(t if isinstance(t, str) else "", bundle) for t in texts])
            out = frame.copy()
            out[["cluster", "cluster_name", "distance", "distance_flag", "status"]] = preds[
                ["cluster", "cluster_name", "distance", "distance_flag", "status"]].values
            ok = out["status"].eq("ok")
            c = st.columns(3)
            c[0].metric("Baris", f"{len(out):,}")
            c[1].metric("Berhasil dipetakan", f"{int(ok.sum()):,}")
            c[2].metric("Gagal", f"{int((~ok).sum()):,}")
            st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_cluster.csv", mime="text/csv", type="primary")
            dist = out[ok].groupby("cluster").size().reset_index(name="jumlah")
            if not dist.empty:
                dist["label"] = [cluster_label(int(k), names) for k in dist["cluster"]]
                section("Distribusi cluster hasil prediksi")
                bar(dist, "jumlah:Q", "label:N", height=28 * len(dist) + 40)
            section("Tabel hasil")
            st.dataframe(out, hide_index=True, width="stretch")


PAGE_FUNCS = dict(zip(PAGES, [page_ringkasan, page_prediksi, page_cluster, page_eda, page_preprocessing,
                              page_eksperimen]))

with st.sidebar:
    brand()
    page = st.radio("Navigasi", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.markdown(f"[Dataset di Hugging Face]({DATASET_URL})")
    st.caption("Model dibaca dari artefak notebook; aplikasi tidak melatih ulang model.")

PAGE_FUNCS[page]()
