"""Aplikasi web prediksi asal negara pelanggan toko daring (UK atau non-UK).

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Asal Negara Pelanggan', layout='centered',
                   initial_sidebar_state='expanded')


BASE_DIR = Path(__file__).resolve().parent  # <-- TAMBAHKAN BARIS INI

@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(BASE_DIR / 'model_terpilih.joblib')  # <-- UBAH
    with open(BASE_DIR / 'metadata.json', encoding='utf-8') as f:  # <-- UBAH
        meta = json.load(f)
    return model, meta


model, meta = muat_artefak()
POSITIF = meta['kelas_positif']

st.title('Prediksi Asal Negara Pelanggan')
st.caption(
    f"Model: {meta['nama_model']} · dilatih {meta['tanggal_dibuat']} · "
    f"scikit-learn {meta['versi_sklearn']}"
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
        st.table(pd.DataFrame({
            'Model ini': [uji['accuracy'], uji['macro_f1'],
                          uji['recall_non_UK'], uji['precision_non_UK']],
            'Selalu menjawab UK': [tolok.get('accuracy'), tolok.get('macro_f1'), 0.0, 0.0],
        }, index=['accuracy', 'macro-F1', 'recall non-UK', 'precision non-UK']))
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
st.sidebar.header('Masukkan data pelanggan')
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

# Baris paling penting di berkas ini: urutan kolom disusun ulang agar sama
# persis dengan urutan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]

st.subheader('Data yang akan diprediksi')
st.dataframe(baris, width='stretch')
st.caption('Nilai awal formulir adalah median pelanggan pada data latih.')

if st.button('Prediksi', type='primary'):
    hasil = str(model.predict(baris)[0])
    if hasil == POSITIF:
        st.success(f'Hasil prediksi: **{hasil}**, pelanggan diperkirakan berasal dari luar Inggris.')
    else:
        st.info(f'Hasil prediksi: **{hasil}**, pelanggan diperkirakan berasal dari Inggris.')

    if hasattr(model, 'predict_proba'):
        peluang = model.predict_proba(baris)[0]
        tabel = pd.DataFrame(
            {'Kelas': model.classes_.astype(str), 'Peluang': peluang.round(4)}
        ).set_index('Kelas')
        st.subheader('Peluang tiap kelas')
        st.bar_chart(tabel)
        st.caption(meta.get('catatan_peluang', ''))

# ------------------------------------------------- prediksi banyak baris
st.divider()
st.subheader('Uji banyak baris sekaligus')
st.write(
    'Unggah `lima_baris_uji.csv` dari notebook untuk memeriksa bahwa prediksi '
    'aplikasi sama dengan prediksi Colab (Pertemuan 15).'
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
        st.dataframe(data, width='stretch')

        if 'y_prediksi_colab' in data.columns:
            cocok = (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all()
            if cocok:
                st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
            else:
                st.error(
                    'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                    'dan apakah berkas model yang diunggah sudah versi terbaru.'
                )
