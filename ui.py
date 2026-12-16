"""Sistem tampilan: gaya 'buletin advisori keamanan' untuk prototipe CVE clustering.

Referensi visual: halaman detail CVE di NVD, GitHub Security Advisories, katalog CWE MITRE.
"""
from __future__ import annotations

from html import escape

import altair as alt
import streamlit as st

INK = "#18212F"
SLATE = "#5D6778"
PAPER = "#FAFBFC"
LINE = "#E3E7ED"
SIGNAL = "#2450B8"
AMBER = "#D9962B"
ALERT = "#B83A44"

# 20 warna cluster: diturunkan dari biru sinyal, amber, merah, hijau-teal, dan abu.
CLUSTER_COLORS = [
    "#2450B8", "#D9962B", "#B83A44", "#2E8A7A", "#7A5BB5", "#5D6778", "#6C9BE0", "#E8BE6B",
    "#D9737B", "#6FBFAF", "#A98FD6", "#9AA3B2", "#1B3A80", "#9C6A12", "#7F2730", "#1D5E53",
    "#523A86", "#39414F", "#A9C3EE", "#C3C9D3",
]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select,
[data-testid="stWidgetLabel"], [data-testid="stMetricValue"] {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
code, .mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1180px; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* ---------- sidebar: konsol gelap */
section[data-testid="stSidebar"] {{ background: {INK}; border-right: none; }}
section[data-testid="stSidebar"] * {{ color: #C9D1DD; }}
section[data-testid="stSidebar"] a {{ color: #fff !important; }}
.brand {{ display: flex; gap: .65rem; align-items: center; margin: .2rem 0 1.4rem 0; }}
.brand .mark {{
  width: 34px; height: 34px; border-radius: 7px; background: {SIGNAL};
  display: grid; place-items: center; color: #fff; font-weight: 700; font-size: .95rem;
}}
.brand .name {{ color: #fff !important; font-weight: 600; font-size: 1.02rem; line-height: 1.15; }}
.brand .sub {{ color: #8E99AA !important; font-size: .78rem; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{
  padding: .5rem .7rem; border-radius: 6px; width: 100%; margin: 0;
  border-left: 3px solid transparent; transition: background .15s;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] label {{ display: flex; box-sizing: border-box; }}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:last-child {{ padding-left: 0; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,.06); }}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] {{
  background: rgba(36,80,184,.28); border-left-color: {AMBER};
}}
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] p {{ color: #fff; font-weight: 600; }}
section[data-testid="stSidebar"] [role="radiogroup"] label:focus-within {{ outline: 2px solid {AMBER}; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.12); }}

/* ---------- header halaman */
.phead {{ border-bottom: 1px solid {LINE}; padding-bottom: 1.1rem; margin-bottom: 1.6rem; }}
.phead h1 {{
  font-size: 2.05rem; font-weight: 700; color: {INK}; letter-spacing: -.02em;
  line-height: 1.15; margin: 0 0 .45rem 0; padding: 0;
}}
.phead p {{ color: {SLATE}; font-size: 1rem; margin: 0; max-width: 68ch; line-height: 1.55; }}

/* ---------- judul seksi */
.sec {{ margin: 2rem 0 .7rem 0; }}
.sec h3 {{ font-size: 1.08rem; font-weight: 600; margin: 0; padding: 0; color: {INK}; }}
.sec p {{ color: {SLATE}; margin: .2rem 0 0 0; font-size: .88rem; max-width: 75ch; }}

/* ---------- metrik */
div[data-testid="stMetric"] {{
  background: #fff; border: 1px solid {LINE}; border-top: 3px solid {SIGNAL};
  border-radius: 4px; padding: .75rem .95rem;
}}
div[data-testid="stMetricLabel"] p {{ font-size: .8rem; color: {SLATE}; font-weight: 500; }}
div[data-testid="stMetricValue"] {{ font-size: 1.45rem; font-weight: 600; color: {INK}; }}

/* ---------- rekaman CVE (elemen utama halaman Ringkasan) */
.record {{ background: #fff; border: 1px solid {LINE}; border-radius: 6px; overflow: hidden; }}
.record .rhead {{
  display: flex; justify-content: space-between; align-items: center; gap: 1rem;
  padding: .75rem 1.1rem; border-bottom: 1px solid {LINE}; background: {PAPER};
}}
.record .cve {{ font-family: 'IBM Plex Mono', monospace; font-weight: 500; color: {INK}; font-size: .95rem; }}
.record .cwe {{
  font-family: 'IBM Plex Mono', monospace; font-size: .78rem; color: {ALERT};
  border: 1px solid #EBC4C7; background: #FBF1F2; border-radius: 4px; padding: .1rem .45rem;
}}
.record .rbody {{ padding: 1rem 1.1rem; color: {INK}; font-size: .95rem; line-height: 1.6; }}
.record .rfoot {{
  display: flex; align-items: center; gap: .75rem; padding: .8rem 1.1rem;
  border-top: 1px dashed {LINE}; background: #F4F7FD;
}}
.record .rfoot .k {{ color: {SLATE}; font-size: .82rem; }}
.record .rfoot .v {{ color: {SIGNAL}; font-weight: 600; font-size: .95rem; }}
.record .dot {{ width: 10px; height: 10px; border-radius: 50%; background: {AMBER}; flex: none; }}

.lead h2 {{
  font-size: 2.1rem; line-height: 1.15; letter-spacing: -.025em; font-weight: 700;
  color: {INK}; margin: 0 0 .9rem 0; padding: 0;
}}
.lead p {{ color: {SLATE}; font-size: 1.02rem; line-height: 1.6; max-width: 52ch; }}
.facts {{ display: grid; grid-template-columns: auto 1fr; gap: .35rem 1rem; margin-top: 1.1rem; font-size: .9rem; }}
.facts dt {{ color: {SLATE}; }}
.facts dd {{ margin: 0; color: {INK}; font-weight: 500; }}

/* ---------- alur penelitian: urutan nyata, jadi bernomor */
.steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0; counter-reset: s; }}
.steps div {{
  counter-increment: s; padding: .7rem .8rem .7rem 0; border-top: 2px solid {LINE};
  font-size: .86rem; color: {INK};
}}
.steps div::before {{
  content: counter(s); display: block; font-weight: 700; color: {SIGNAL}; font-size: .8rem; margin-bottom: .15rem;
}}

/* ---------- komponen bawaan */
.stTabs [data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem .9rem; font-weight: 500; }}
[data-testid="stExpander"] details {{ border-radius: 4px; border-color: {LINE}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 6px; }}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{ border-radius: 4px; font-weight: 600; }}
[data-testid="stAlert"] {{ border-radius: 4px; }}

@media (max-width: 760px) {{
  .lead h2 {{ font-size: 1.8rem; }}
  .phead h1 {{ font-size: 1.6rem; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
"""


def _altair_theme() -> dict:
    font = "IBM Plex Sans"
    return {"config": {
        "font": font,
        "background": "transparent",
        "view": {"stroke": None},
        "axis": {"labelLimit": 260, "labelColor": SLATE, "titleColor": SLATE, "titleFontWeight": 500, "labelFontSize": 11,
                 "titleFontSize": 11.5, "gridColor": "#EEF1F5", "domainColor": LINE, "tickColor": LINE},
        "legend": {"labelColor": SLATE, "titleColor": INK, "titleFontWeight": 600, "labelFontSize": 11},
        "header": {"labelColor": INK, "titleColor": INK, "labelFontWeight": 600},
        "range": {"category": CLUSTER_COLORS},
        "bar": {"color": SIGNAL},
        "line": {"color": SIGNAL, "strokeWidth": 2},
        "point": {"color": SIGNAL, "filled": True, "size": 45},
        "rect": {"color": SIGNAL},
    }}


alt.theme.register("advisory", enable=True)(_altair_theme)


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    """Header halaman yang tenang: judul dan satu kalimat penjelas."""
    st.markdown(f'<div class="phead"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str, desc: str = "") -> None:
    desc_html = f"<p>{desc}</p>" if desc else ""
    st.markdown(f'<div class="sec"><h3>{title}</h3>{desc_html}</div>', unsafe_allow_html=True)


def flow(steps: list[str]) -> None:
    html = "".join(f"<div>{escape(s)}</div>" for s in steps)
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def brand() -> None:
    st.markdown('<div class="brand"><div class="mark">CV</div><div><div class="name">CVE Clustering</div>'
                '<div class="sub">Final Project Text Mining</div></div></div>', unsafe_allow_html=True)


def record_card(cve_id: str, cwe_id: str, text: str, cluster: str) -> None:
    """Rekaman CVE bergaya halaman advisori, dengan cluster hasil model di bagian bawah."""
    cwe = f'<span class="cwe">{escape(str(cwe_id))}</span>' if cwe_id and str(cwe_id) != "nan" else ""
    st.markdown(
        f'<div class="record"><div class="rhead"><span class="cve">{escape(cve_id)}</span>{cwe}</div>'
        f'<div class="rbody">{escape(text)}</div>'
        f'<div class="rfoot"><span class="dot"></span><span class="k">Dikelompokkan model ke</span>'
        f'<span class="v">{escape(cluster)}</span></div></div>', unsafe_allow_html=True)
