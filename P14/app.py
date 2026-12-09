"""Aplikasi web prediksi asal negara pelanggan toko daring (UK atau non-UK).

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Prediksi Asal Negara Pelanggan',
    page_icon='🌿',
    layout='wide',
    initial_sidebar_state='expanded',
)

BASE_DIR = Path(__file__).resolve().parent

# =====================================================================
# DESAIN
#   Palet inti   : coklat espresso, hijau hutan/sage, krem
#   Aksen        : emas (hangat), teal (sejuk), terakota (lembut)
#   Sidebar & tabel unggahan gelap bernuansa espresso-hutan dengan teks krem;
#   kotak hero memakai palet teal-laut agar BERBEDA dari sidebar;
#   area utama terang dengan kartu bervariasi warna aksen.
#   Semua warna teks dikunci eksplisit agar terbaca di mode terang/gelap.
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --krem: #FAF6EE;
    --krem-2: #F3ECDD;
    --kertas: #FFFFFF;
    --coklat-tua: #3E2F24;
    --coklat: #5A4636;
    --coklat-muda: #7A634F;
    --hijau-tua: #2F5A41;
    --hijau: #4F7F5E;
    --emas: #C9954A;
    --teal: #4E7F86;
    --terakota: #B5694A;
    --garis: #E6DCC9;
    --teks-gelap: #F6EFE3;
    --bayang: 0 12px 32px -14px rgba(62, 47, 36, 0.22);
    --bayang-besar: 0 22px 44px -18px rgba(62, 47, 36, 0.32);
}

/* ---------- dasar ---------- */
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; color: var(--coklat); }
.stApp {
    background:
        radial-gradient(900px 520px at 100% -10%, rgba(79,127,94,0.11), transparent 60%),
        radial-gradient(800px 520px at -10% 8%, rgba(201,149,74,0.11), transparent 60%),
        radial-gradient(700px 500px at 60% 110%, rgba(78,127,134,0.08), transparent 60%),
        var(--krem);
}
header[data-testid="stHeader"] { background: transparent; }
header[data-testid="stHeader"] * { color: var(--coklat) !important; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1140px; }

h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: var(--coklat-tua) !important; letter-spacing: -0.01em; }
h3 { font-size: 1.45rem !important; }

div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {
    color: var(--coklat-muda) !important; opacity: 1 !important;
}
div[data-testid="stMain"] code {
    background: #EADFCB !important; color: var(--coklat-tua) !important;
    border-radius: 6px; padding: 0.12rem 0.4rem;
}

/* ---------- hero (coklat tua polos, sama dengan "Tentang model ini") ---------- */
.hero {
    position: relative; overflow: hidden;
    padding: 2.8rem 2.7rem 2.4rem;
    border-radius: 28px;
    background: #3E2F24;
    box-shadow: 0 28px 54px -24px rgba(62, 47, 36, 0.65);
    margin-bottom: 1.1rem;
}
.hero-label {
    position: relative; z-index: 1; display: inline-block;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase;
    color: #FFFFFF !important; background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 0.4rem 0.9rem; border-radius: 999px; margin-bottom: 1.1rem;
}
.hero h1 {
    position: relative; z-index: 1; margin: 0 0 0.7rem 0;
    font-size: 2.7rem; line-height: 1.12; color: #FFFFFF !important;
}
.hero h1 em { font-style: italic; color: #FFE3B0 !important; }
.hero p {
    position: relative; z-index: 1; margin: 0 0 1.4rem 0; max-width: 640px;
    font-size: 1.03rem; line-height: 1.7; color: rgba(255,255,255,0.92) !important;
}
.chips { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 0.55rem; }
.chip {
    font-size: 0.8rem; font-weight: 500; color: #FFFFFF !important;
    background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.28);
    padding: 0.42rem 0.85rem; border-radius: 999px; backdrop-filter: blur(6px);
}
.chip b { color: #FFE3B0 !important; font-weight: 600; }

/* ---------- strip statistik di bawah hero (4 kotak sebaris) ---------- */
.strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 0.6rem; }
.stat {
    display: flex; align-items: center; gap: 0.8rem; min-width: 0;
    background: var(--kertas); border: 1px solid var(--garis); border-radius: 18px;
    padding: 0.95rem 1rem; box-shadow: var(--bayang);
    transition: transform .2s ease, box-shadow .2s ease;
}
.stat:hover { transform: translateY(-3px); box-shadow: var(--bayang-besar); }
.stat .lencana {
    flex: 0 0 44px; width: 44px; height: 44px; border-radius: 14px;
    display: flex; align-items: center; justify-content: center; font-size: 1.25rem;
    background: var(--ac-soft);
}
.stat .angka { font-family: 'Playfair Display', serif; font-size: 1.15rem; font-weight: 700;
    color: var(--coklat-tua) !important; line-height: 1.15; }
.stat .nama { font-size: 0.7rem; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--coklat-muda) !important; font-weight: 600; margin-top: 0.15rem; }

/* variasi warna aksen */
.t-hijau    { --ac: #4F7F5E; --ac-soft: #E1EDE2; }
.t-emas     { --ac: #C9954A; --ac-soft: #F8EBD3; }
.t-coklat   { --ac: #7A5C45; --ac-soft: #EDE3D6; }
.t-teal     { --ac: #4E7F86; --ac-soft: #DDEBEC; }
.t-terakota { --ac: #B5694A; --ac-soft: #F5E2D9; }

/* ---------- judul seksi bernomor ---------- */
.seksi { display: flex; align-items: center; gap: 0.8rem; margin: 0.7rem 0 0.25rem; }
.seksi .nomor {
    flex: 0 0 38px; width: 38px; height: 38px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Playfair Display', serif; font-weight: 700; font-size: 0.98rem;
    color: #F6D9A4 !important; background: linear-gradient(135deg, #3E2F24, #2F5A41);
    box-shadow: 0 8px 16px -8px rgba(47,90,65,0.7);
}
.seksi h3 { margin: 0 !important; padding: 0 !important; }
.seksi-sub { color: var(--coklat-muda) !important; font-size: 0.92rem; margin: 0 0 0.2rem 3.15rem; }
.pemisah { border: none; height: 1px; margin: 0.8rem 0 0.4rem;
    background: linear-gradient(90deg, transparent, var(--garis) 15%, var(--garis) 85%, transparent); }

/* ---------- kartu metrik (di dalam expander) ---------- */
.kartu-metrik {
    background: var(--kertas); border: 1px solid var(--garis); border-radius: 18px;
    padding: 1.1rem 1.2rem 1.15rem; box-shadow: var(--bayang); height: 100%;
    position: relative; overflow: hidden; border-top: 4px solid var(--ac);
}
.kartu-metrik .nama { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--ac) !important; }
.kartu-metrik .nilai { font-family: 'Playfair Display', serif; font-size: 2.05rem; font-weight: 700;
    color: var(--coklat-tua) !important; margin: 0.2rem 0 0.35rem; line-height: 1.1; }
.kartu-metrik .bar { height: 7px; border-radius: 99px; background: #F0E7D6; overflow: hidden; }
.kartu-metrik .bar span { display: block; height: 100%; border-radius: 99px; background: var(--ac); }
.kartu-metrik .lbl { display: flex; justify-content: space-between; font-size: 0.76rem;
    color: var(--coklat-muda) !important; margin: 0.55rem 0 0; }
.kartu-metrik .lbl b { color: var(--coklat-tua) !important; }

/* ---------- tabel data yang akan diprediksi (menyamping) ---------- */
.tabel-wrap {
    background: var(--kertas); border: 1px solid var(--garis); border-radius: 22px;
    box-shadow: var(--bayang-besar); overflow-x: auto; overflow-y: hidden;
    margin: 0.5rem 0 0.4rem; line-height: 0; font-size: 0;
}
.tabel-wrap table { margin: 0 !important; padding: 0 !important; }
.tabel-fitur th, .tabel-fitur td { line-height: 1.45; font-size: 0.8rem; }
.tabel-fitur tbody tr:last-child td { border-bottom: none !important; }
.tabel-fitur { width: 100%; border-collapse: separate; border-spacing: 0; table-layout: fixed; min-width: 780px; }
.tabel-fitur thead th {
    background: linear-gradient(135deg, #2F5A41 0%, #4F7F5E 60%, #4E7F86 100%);
    color: #FFFFFF !important; font-size: 0.74rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase; text-align: center;
    padding: 1rem 0.6rem 0.9rem; border-left: 1px solid rgba(255,255,255,0.18);
    word-break: break-word;
}
.tabel-fitur thead th:first-child { border-left: none; }
.tabel-fitur .ik-h {
    width: 38px; height: 38px; border-radius: 12px; margin: 0 auto 0.5rem; font-size: 1.1rem;
    display: flex; align-items: center; justify-content: center;
    background: rgba(255,255,255,0.2);
}
.tabel-fitur td { text-align: center; vertical-align: middle; border-left: 1px solid var(--garis); }
.tabel-fitur td:first-child { border-left: none; }
.tabel-fitur td.kolom-nilai {
    padding: 1.3rem 0.6rem; background: var(--ac-soft); border-top: 4px solid var(--ac);
}
.tabel-fitur .pil {
    display: inline-block; min-width: 76px; text-align: center;
    padding: 0.4rem 1rem; border-radius: 999px;
    background: #FFFFFF; border: 1.5px solid var(--ac);
    font-family: 'Playfair Display', serif; font-weight: 700; font-size: 1.2rem;
    color: var(--coklat-tua) !important;
}
.tabel-fitur td.kolom-ket {
    padding: 0.95rem 0.8rem 1.05rem; background: #FFFFFF;
    color: var(--coklat-muda) !important; font-size: 0.8rem; line-height: 1.45;
}

/* ---------- kartu hasil prediksi ---------- */
@keyframes naik { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
.hasil {
    display: flex; align-items: center; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap;
    padding: 1.6rem 1.9rem; border-radius: 26px; box-shadow: var(--bayang-besar);
    border: 1px solid var(--garis); margin: 0.5rem 0 0.4rem; animation: naik .5s ease both;
    position: relative; overflow: hidden;
}
.hasil::before { content: ''; position: absolute; right: -60px; top: -60px; width: 220px; height: 220px;
    border-radius: 50%; background: rgba(255,255,255,0.45); }
.hasil.non-uk { background: linear-gradient(135deg, #FBF0D9, #F4DDB0); border-color: #E6C98F; --w: #C9954A; }
.hasil.uk     { background: linear-gradient(135deg, #E6F0E6, #CFE3D3); border-color: #B2CEB8; --w: #4F7F5E; }
.hasil-kiri { display: flex; align-items: center; gap: 1.2rem; position: relative; z-index: 1; }
.hasil .ikon { font-size: 2.5rem; width: 76px; height: 76px; flex: 0 0 76px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 22px; background: rgba(255,255,255,0.78); box-shadow: 0 10px 20px -10px rgba(62,47,36,0.4); }
.hasil .label { font-size: 0.74rem; letter-spacing: 0.16em; text-transform: uppercase;
    font-weight: 700; color: var(--coklat-muda) !important; }
.hasil .kelas { font-family: 'Playfair Display', serif; font-size: 2.3rem; font-weight: 700;
    color: var(--coklat-tua) !important; line-height: 1.12; }
.hasil .ket { font-size: 0.96rem; color: var(--coklat) !important; margin-top: 0.2rem; }

.donat { position: relative; z-index: 1; width: 128px; height: 128px; flex: 0 0 128px; border-radius: 50%;
    background: conic-gradient(var(--w) var(--p), rgba(62,47,36,0.13) 0);
    display: flex; align-items: center; justify-content: center; }
.donat::before { content: ''; position: absolute; inset: 12px; border-radius: 50%; background: #FFFFFF; }
.donat .tengah { position: relative; text-align: center; }
.donat .pct { font-family: 'Playfair Display', serif; font-size: 1.6rem; font-weight: 700;
    color: var(--coklat-tua) !important; line-height: 1; }
.donat .sub { font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--coklat-muda) !important; font-weight: 700; margin-top: 0.25rem; }

/* ---------- batang peluang ---------- */
.peluang { background: var(--kertas); border: 1px solid var(--garis); border-radius: 22px;
    padding: 1.4rem 1.6rem; box-shadow: var(--bayang); }
.baris-peluang { margin-bottom: 1.05rem; }
.baris-peluang:last-child { margin-bottom: 0; }
.baris-peluang .atas { display: flex; justify-content: space-between; align-items: center;
    font-size: 0.94rem; font-weight: 600; margin-bottom: 0.45rem; }
.baris-peluang .atas .nm { color: var(--coklat-tua) !important; display: flex; align-items: center; gap: 0.5rem; }
.baris-peluang .atas .titik { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.baris-peluang .atas .titik.hijau { background: var(--hijau); }
.baris-peluang .atas .titik.emas { background: var(--emas); }
.baris-peluang .atas .pc { color: var(--coklat-muda) !important; font-weight: 500; }
.trek { height: 14px; background: var(--krem-2); border-radius: 999px; overflow: hidden; }
.isi { height: 100%; border-radius: 999px; }
.isi.hijau { background: linear-gradient(90deg, #7FB08C, var(--hijau)); }
.isi.emas  { background: linear-gradient(90deg, #E2B672, var(--emas)); }
.catatan { margin-top: 1rem; padding-top: 0.85rem; border-top: 1px dashed var(--garis);
    font-size: 0.82rem; color: var(--coklat-muda) !important; line-height: 1.55; }

/* ---------- langkah unggah ---------- */
.langkah { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin: 0.5rem 0 0.4rem; }
.lk { display: flex; gap: 0.85rem; align-items: flex-start;
    background: var(--kertas); border: 1px solid var(--garis); border-radius: 18px;
    padding: 1rem 1.1rem; box-shadow: var(--bayang); border-left: 4px solid var(--ac); }
.lk .no { flex: 0 0 30px; width: 30px; height: 30px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 0.85rem;
    color: #FFFFFF !important; background: var(--ac); }
.lk .jd { font-weight: 700; font-size: 0.92rem; color: var(--coklat-tua) !important; }
.lk .tx { font-size: 0.8rem; color: var(--coklat-muda) !important; line-height: 1.45; margin-top: 0.1rem; }

/* =====================  SIDEBAR GELAP  ===================== */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(420px 260px at 0% 0%, rgba(201,149,74,0.18), transparent 70%),
        radial-gradient(380px 300px at 100% 100%, rgba(143,190,152,0.14), transparent 70%),
        linear-gradient(185deg, #2A1F17 0%, #261E18 45%, #1D3326 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] > div { background: transparent; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
section[data-testid="stSidebar"] * { color: var(--teks-gelap); }

.sb-judul { font-family: 'Playfair Display', serif; font-size: 1.4rem; font-weight: 700;
    color: #FFFFFF !important; margin-bottom: 0.2rem; }
.sb-garis { width: 46px; height: 3px; border-radius: 3px; margin: 0.5rem 0 0.7rem;
    background: linear-gradient(90deg, var(--emas), #8FBE98); }
.sb-sub { font-size: 0.86rem; color: rgba(246,239,227,0.78) !important;
    margin-bottom: 1.1rem; line-height: 1.55; }
.sb-catatan { margin-top: 1rem; padding: 0.85rem 1rem; border-radius: 14px;
    background: rgba(201,149,74,0.12); border: 1px solid rgba(201,149,74,0.3);
    font-size: 0.8rem; line-height: 1.5; color: #F6E9D2 !important; }

section[data-testid="stSidebar"] label p {
    color: #F6E9D2 !important; font-weight: 600; font-size: 0.86rem; letter-spacing: 0.02em;
}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg { color: #CDBFA5 !important; }

section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.07) !important; border-radius: 12px !important;
}
section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"],
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    border: 1px solid rgba(246,233,210,0.22) !important;
}
section[data-testid="stSidebar"] div[data-baseweb="input"]:focus-within,
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"]:focus-within,
section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {
    border-color: #C9954A !important; box-shadow: 0 0 0 3px rgba(201,149,74,0.25) !important;
}
section[data-testid="stSidebar"] input {
    color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #F6D9A4; font-weight: 600; font-size: 0.98rem;
}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button {
    background: rgba(255,255,255,0.08) !important; color: #F6E9D2 !important; border: none !important;
}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button:hover {
    background: rgba(201,149,74,0.35) !important;
}
section[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button svg { fill: #F6E9D2 !important; color: #F6E9D2 !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] * { color: #FFFFFF !important; fill: #F6E9D2 !important; }

/* ---------- tombol (sama dengan tombol Upload) ---------- */
.stButton > button, button[data-testid="stBaseButton-primary"], button[kind="primary"] {
    border-radius: 12px; font-weight: 600; letter-spacing: 0;
    padding: 0.55rem 1.6rem; border: none; transition: background .2s ease; font-size: 1rem;
}
button[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: #2F5A41 !important; box-shadow: none;
}
button[data-testid="stBaseButton-primary"] *, button[kind="primary"] * { color: #FFFFFF !important; }
button[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover {
    background: #3A6C4F !important; box-shadow: none; transform: none;
}

/* ---------- tabel unggahan (st.table): senada dengan sidebar gelap ---------- */
div[data-testid="stTable"] { overflow-x: auto; border-radius: 18px;
    border: 1px solid rgba(246,233,210,0.18); box-shadow: 0 16px 32px -16px rgba(30, 22, 16, 0.65);
    background: linear-gradient(185deg, #2A1F17 0%, #261E18 50%, #1D3326 100%); }
div[data-testid="stTable"] table { width: 100%; border-collapse: collapse; background: transparent; }
div[data-testid="stTable"] thead th {
    background: rgba(201,149,74,0.16) !important; color: #F6D9A4 !important;
    font-weight: 700; font-size: 0.82rem; letter-spacing: 0.06em;
    padding: 0.85rem 1.1rem; border-bottom: 1px solid rgba(246,233,210,0.22) !important; text-align: left;
}
div[data-testid="stTable"] tbody td {
    background: transparent !important; color: #FFFFFF !important;
    font-weight: 600; font-size: 0.98rem; padding: 0.85rem 1.1rem;
    border-bottom: 1px solid rgba(246,233,210,0.12) !important;
}
div[data-testid="stTable"] tbody tr:nth-child(even) td { background: rgba(255,255,255,0.05) !important; }
div[data-testid="stTable"] tbody tr:last-child td { border-bottom: none !important; }
div[data-testid="stTable"] thead th:first-child,
div[data-testid="stTable"] tbody th { display: none; }

/* ---------- expander ---------- */
div[data-testid="stExpander"] { background: var(--kertas); border: 1px solid var(--garis) !important;
    border-radius: 20px !important; box-shadow: var(--bayang); overflow: hidden; }
div[data-testid="stExpander"] details > summary {
    background: #3E2F24 !important;
    padding: 1rem 1.3rem;
}
div[data-testid="stExpander"] details > summary:hover {
    background: #4A382B !important;
}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * {
    color: #FFFFFF !important; fill: #F6D9A4 !important;
}
div[data-testid="stExpander"] summary p { font-weight: 600; letter-spacing: 0.02em; }
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: 1.2rem 1.3rem 1.3rem; }
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] li { color: var(--coklat) !important; }

/* ---------- alert: latar terang, teks gelap ---------- */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-baseweb="notification"],
div[data-testid="stAlert"] [data-testid="stAlertContainer"] {
    background: #FBF1DC !important; background-color: #FBF1DC !important;
    border-radius: 14px; border-color: #E8CF9B !important;
}
div[data-testid="stAlert"] { border: 1px solid #E8CF9B; border-left: 5px solid #C9954A; }
div[data-testid="stAlert"] *, div[data-testid="stAlert"] p { color: #3E2F24 !important; }
div[data-testid="stAlert"] svg { fill: #A87226 !important; }

div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div,
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-baseweb="notification"],
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stAlertContainer"] {
    background: #F8E1DA !important; background-color: #F8E1DA !important; border-color: #E2B2A4 !important;
}
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { border-left-color: #B5694A; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) svg { fill: #B4513C !important; }

div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div,
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-baseweb="notification"],
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertContainer"] {
    background: #E1EDE2 !important; background-color: #E1EDE2 !important; border-color: #B7D0BA !important;
}
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { border-left-color: #4F7F5E; }
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) svg { fill: #2F5A41 !important; }

div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div,
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-baseweb="notification"],
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) [data-testid="stAlertContainer"] {
    background: #DDEBEC !important; background-color: #DDEBEC !important; border-color: #B3D0D3 !important;
}
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) { border-left-color: #4E7F86; }

/* ---------- uploader ---------- */
div[data-testid="stFileUploader"] label p { color: var(--coklat-tua) !important; font-weight: 600; }
div[data-testid="stFileUploader"] section {
    background: linear-gradient(135deg, #FFFFFF, #FBF6EA) !important;
    border: 2px dashed #CDBFA5; border-radius: 20px; padding: 1.4rem;
}
div[data-testid="stFileUploader"] section:hover { border-color: var(--hijau); background: #F6FAF5 !important; }
div[data-testid="stFileUploader"] section *, div[data-testid="stFileUploader"] small { color: var(--coklat) !important; }
div[data-testid="stFileUploader"] section button {
    background: var(--hijau-tua) !important; border: none; border-radius: 12px;
}
div[data-testid="stFileUploader"] section button, div[data-testid="stFileUploader"] section button * { color: #FFFFFF !important; }
div[data-testid="stFileUploaderFile"] * { color: var(--coklat-tua) !important; }

/* ---------- footer ---------- */
.footer { margin-top: 2.6rem; padding: 1.4rem 0 0.4rem; text-align: center;
    border-top: 1px solid var(--garis); }
.footer .f1 { font-family: 'Playfair Display', serif; font-size: 0.98rem; color: var(--coklat-tua) !important; font-weight: 600; }
.footer .f2 { font-size: 0.8rem; color: var(--coklat-muda) !important; margin-top: 0.25rem; }

@media (max-width: 900px) {
    .strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 700px) {
    .hero { padding: 1.8rem 1.4rem; }
    .hero h1 { font-size: 1.85rem; }
    .hasil { flex-direction: column; align-items: flex-start; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------- bantu
IKON_FITUR = {
    'recency': '🕒', 'frekuensi': '🔁', 'total_belanja': '💳',
    'produk_unik': '🛍️', 'total_item': '📦', 'n_faktur_batal': '↩️',
}
WARNA_TILE = ['t-hijau', 't-emas', 't-coklat', 't-teal', 't-terakota']


def judul_seksi(teks, sub=None, nomor=None):
    badge = f'<div class="nomor">{escape(str(nomor))}</div>' if nomor else ''
    html = f'<div class="seksi">{badge}<h3>{escape(teks)}</h3></div>'
    if sub:
        html += f'<div class="seksi-sub">{escape(sub)}</div>'
    st.markdown(html, unsafe_allow_html=True)


def fmt(x):
    return '-' if x is None else f'{x:.3f}'


def fmt_nilai(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f'{v:.2f}'
    return str(v)


def kartu_metrik(nama, nilai, dasar, warna):
    """Kartu metrik dengan SATU batang (nilai model); pembanding berupa teks."""
    w = max(0.0, min(1.0, float(nilai))) * 100
    return (
        f'<div class="kartu-metrik {warna}">'
        f'<div class="nama">{escape(nama)}</div>'
        f'<div class="nilai">{fmt(nilai)}</div>'
        f'<div class="bar"><span style="width:{w:.1f}%"></span></div>'
        f'<div class="lbl"><span>Selalu menjawab UK</span><b>{fmt(dasar)}</b></div>'
        '</div>'
    )


def tabel_rapi(df):
    """Tampilkan DataFrame sebagai tabel HTML (warna bisa dikontrol penuh)."""
    st.table(df.reset_index(drop=True))


# ---------------------------------------------------------------- model
@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(BASE_DIR / 'model_terpilih.joblib')
    with open(BASE_DIR / 'metadata.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_artefak()
POSITIF = meta['kelas_positif']

try:
    jumlah_kelas = len(model.classes_)
except Exception:
    jumlah_kelas = 2
jumlah_fitur = len(meta['fitur_numerik']) + len(meta['fitur_kategorik'])

# ---------------------------------------------------------------- hero
st.markdown(
    '<div class="hero">'
    '<div class="hero-label">Machine Learning · Klasifikasi Pelanggan</div>'
    '<h1>Prediksi <em>Asal Negara</em> Pelanggan</h1>'
    '<p>Perkirakan apakah seorang pelanggan toko daring berasal dari Inggris (UK) '
    'atau dari luar Inggris (non-UK) hanya dari pola belanjanya.</p>'
    '<div class="chips">'
    f'<span class="chip">Model: <b>{escape(str(meta["nama_model"]))}</b></span>'
    f'<span class="chip">Dilatih: <b>{escape(str(meta["tanggal_dibuat"]))}</b></span>'
    f'<span class="chip">scikit-learn: <b>{escape(str(meta["versi_sklearn"]))}</b></span>'
    '</div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="strip">'
    f'<div class="stat t-hijau"><div class="lencana">🧮</div><div><div class="angka">{jumlah_fitur}</div>'
    '<div class="nama">Fitur input</div></div></div>'
    f'<div class="stat t-emas"><div class="lencana">🎯</div><div><div class="angka">{jumlah_kelas}</div>'
    '<div class="nama">Kelas target</div></div></div>'
    '<div class="stat t-teal"><div class="lencana">🗂️</div><div><div class="angka">Online Retail II</div>'
    '<div class="nama">Dataset</div></div></div>'
    '<div class="stat t-terakota"><div class="lencana">📅</div><div><div class="angka">2009 – 2011</div>'
    '<div class="nama">Periode transaksi</div></div></div>'
    '</div>',
    unsafe_allow_html=True,
)

with st.expander('Tentang model ini'):
    st.write(
        'Model memperkirakan apakah seorang pelanggan toko daring berasal dari Inggris '
        '(UK) atau dari luar Inggris (non-UK), berdasarkan pola belanjanya. Dilatih pada '
        'dataset Online Retail II (transaksi sebuah toko daring di Inggris, 2009-2011; '
        'UCI Machine Learning Repository, lisensi CC BY 4.0) yang diagregasi per pelanggan.'
    )
    if 'metrik_uji' in meta:
        uji = meta['metrik_uji']
        tolok = meta.get('tolok_ukur', {})
        st.write('Kinerja pada data uji dibanding model yang selalu menjawab UK:')

        daftar = [
            ('Accuracy', uji['accuracy'], tolok.get('accuracy'), 't-hijau'),
            ('Macro-F1', uji['macro_f1'], tolok.get('macro_f1'), 't-emas'),
            ('Recall non-UK', uji['recall_non_UK'], 0.0, 't-teal'),
            ('Precision non-UK', uji['precision_non_UK'], 0.0, 't-terakota'),
        ]
        kolom_metrik = st.columns(4)
        for kol, (nama, nilai, dasar, warna) in zip(kolom_metrik, daftar):
            kol.markdown(kartu_metrik(nama, nilai, dasar, warna), unsafe_allow_html=True)
        st.write('')

        if uji['recall_non_UK'] < 0.5:
            st.error(
                f"Model ini hanya menemukan {uji['recall_non_UK'] * 100:.1f}% pelanggan "
                'non-UK pada data uji dan kinerjanya hanya sedikit di atas menebak UK '
                'terus. Hasilnya tidak boleh dipakai sebagai dasar keputusan apa pun.'
            )
    st.warning(
        'Keluaran model adalah dugaan statistik, bukan kepastian. Keenam fitur belanja '
        'ternyata lemah membedakan pelanggan UK dari non-UK.'
    )

# ---------------------------------------------------------------- formulir
st.sidebar.markdown(
    '<div class="sb-judul">🌿 Data Pelanggan</div>'
    '<div class="sb-garis"></div>'
    '<div class="sb-sub">Isi pola belanja pelanggan, lalu tekan tombol Prediksi '
    'di halaman utama.</div>',
    unsafe_allow_html=True,
)
isian = {}

for kolom in meta['fitur_numerik']:
    bawah, atas = meta['rentang_numerik'][kolom]
    tengah = meta['median_numerik'][kolom]
    ket = meta.get('keterangan_fitur', {}).get(kolom, '')
    bulat = float(bawah).is_integer() and float(atas).is_integer()
    if bulat:
        isian[kolom] = st.sidebar.number_input(
            kolom, min_value=int(bawah), max_value=int(atas),
            value=int(round(tengah)), step=1, help=ket,
        )
    else:
        isian[kolom] = st.sidebar.number_input(
            kolom, min_value=float(bawah), max_value=float(atas),
            value=float(tengah), step=0.01, format='%.2f', help=ket,
        )

for kolom in meta['fitur_kategorik']:
    isian[kolom] = st.sidebar.selectbox(kolom, meta['nilai_kategorik'][kolom])

st.sidebar.markdown(
    '<div class="sb-catatan">💡 Nilai awal formulir adalah median pelanggan pada data latih.</div>',
    unsafe_allow_html=True,
)

# Baris paling penting di berkas ini: urutan kolom disusun ulang agar sama
# persis dengan urutan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]

# ------------------------------------------------- 01 data yang diprediksi
judul_seksi('Data yang akan diprediksi', 'Ringkasan isian dari panel di sebelah kiri.', nomor='01')

kepala, nilai_baris, ket_baris = '', '', ''
for i, kolom in enumerate(meta['kolom_input']):
    nilai = isian[kolom]
    ket = meta.get('keterangan_fitur', {}).get(kolom, '')
    warna = WARNA_TILE[i % len(WARNA_TILE)]
    ikon = IKON_FITUR.get(kolom, '🏷️' if kolom in meta['fitur_kategorik'] else '📊')
    kepala += f'<th><div class="ik-h">{ikon}</div>{escape(str(kolom))}</th>'
    nilai_baris += (
        f'<td class="kolom-nilai {warna}"><span class="pil">{escape(fmt_nilai(nilai))}</span></td>'
    )
    ket_baris += f'<td class="kolom-ket {warna}">{escape(str(ket))}</td>'
st.markdown(
    '<div class="tabel-wrap"><table class="tabel-fitur">'
    f'<thead><tr>{kepala}</tr></thead>'
    f'<tbody><tr>{nilai_baris}</tr><tr>{ket_baris}</tr></tbody>'
    '</table></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------- 02 hasil prediksi
judul_seksi('Prediksi', 'Tekan tombol untuk menjalankan model pada data di atas.', nomor='02')

if st.button('Prediksi', type='primary'):
    hasil = str(model.predict(baris)[0])
    if hasil == POSITIF:
        kelas_css, ikon = 'non-uk', '🌍'
        ket = 'Pelanggan diperkirakan berasal dari luar Inggris.'
    else:
        kelas_css, ikon = 'uk', '🏡'
        ket = 'Pelanggan diperkirakan berasal dari Inggris.'

    peluang = None
    kelas_model = None
    if hasattr(model, 'predict_proba'):
        peluang = model.predict_proba(baris)[0]
        kelas_model = model.classes_.astype(str)

    donat = ''
    if peluang is not None:
        teratas = float(max(peluang))
        donat = (
            f'<div class="donat" style="--p:{teratas * 360:.1f}deg">'
            '<div class="tengah">'
            f'<div class="pct">{teratas * 100:.1f}%</div>'
            '<div class="sub">Peluang</div>'
            '</div></div>'
        )

    st.markdown(
        f'<div class="hasil {kelas_css}">'
        '<div class="hasil-kiri">'
        f'<div class="ikon">{ikon}</div>'
        '<div>'
        '<div class="label">Hasil prediksi</div>'
        f'<div class="kelas">{escape(hasil)}</div>'
        f'<div class="ket">{ket}</div>'
        '</div></div>'
        f'{donat}'
        '</div>',
        unsafe_allow_html=True,
    )

    if peluang is not None:
        batang = ''
        for nama, p in zip(kelas_model, peluang):
            warna = 'emas' if nama == POSITIF else 'hijau'
            persen = float(p) * 100
            batang += (
                '<div class="baris-peluang">'
                f'<div class="atas"><span class="nm"><span class="titik {warna}"></span>{escape(str(nama))}</span>'
                f'<span class="pc">{persen:.1f}% &nbsp;·&nbsp; {float(p):.4f}</span></div>'
                f'<div class="trek"><div class="isi {warna}" style="width:{persen:.1f}%"></div></div>'
                '</div>'
            )
        catatan = escape(str(meta.get('catatan_peluang', '')))
        judul_seksi('Peluang tiap kelas')
        st.markdown(
            f'<div class="peluang">{batang}'
            + (f'<div class="catatan">{catatan}</div>' if catatan else '')
            + '</div>',
            unsafe_allow_html=True,
        )

# ------------------------------------------------- prediksi banyak baris
st.markdown('<hr class="pemisah">', unsafe_allow_html=True)
judul_seksi('Uji banyak baris sekaligus', nomor='03')
st.markdown(
    '<div class="langkah">'
    '<div class="lk t-hijau"><div class="no">1</div><div><div class="jd">Unggah CSV</div>'
    '<div class="tx">Pilih <code>lima_baris_uji.csv</code> dari notebook.</div></div></div>'
    '<div class="lk t-emas"><div class="no">2</div><div><div class="jd">Aplikasi memprediksi</div>'
    '<div class="tx">Kolom input disusun ulang sesuai urutan saat model dilatih.</div></div></div>'
    '<div class="lk t-teal"><div class="no">3</div><div><div class="jd">Bandingkan dengan Colab</div>'
    '<div class="tx">Pastikan prediksi aplikasi sama dengan prediksi Colab (Pertemuan 15).</div></div></div>'
    '</div>',
    unsafe_allow_html=True,
)

berkas = st.file_uploader('Berkas CSV', type='csv')
if berkas is not None:
    data = pd.read_csv(berkas)
    kurang = [k for k in meta['kolom_input'] if k not in data.columns]
    if kurang:
        st.error(f'Kolom berikut tidak ada di berkas: {kurang}')
    else:
        siap = data[meta['kolom_input']]
        data['y_prediksi_aplikasi'] = model.predict(siap)
        tabel_rapi(data)

        if 'y_prediksi_colab' in data.columns:
            cocok = (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all()
            if cocok:
                st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
            else:
                st.error(
                    'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                    'dan apakah berkas model yang diunggah sudah versi terbaru.'
                )

st.markdown(
    '<div class="footer">'
    '<div class="f1">Prediksi Asal Negara Pelanggan</div>'
    '<div class="f2">Dataset Online Retail II · UCI Machine Learning Repository (CC BY 4.0)</div>'
    '</div>',
    unsafe_allow_html=True,
)