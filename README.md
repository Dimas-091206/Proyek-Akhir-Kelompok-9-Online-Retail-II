# Proyek-Akhir-Kelompok-9-Online-Retail-II
Tugas UAS Mata Kuliah Pembelajaran Mesin
Anggota Kelompok
- Dimas Faturohman
- Kurniawan Aji Saputra Romadhon
- Faija Kulla Azmina
# Prediksi Asal Negara Pelanggan Toko Daring (UK vs non-UK) Menggunakan k-Nearest Neighbors (k-NN)

Proyek Akhir **Pembelajaran Mesin (INF62325)** · S1 Informatika, Fakultas Ilmu Tarbiyah dan Keguruan  
Universitas Islam Negeri Siber Syekh Nurjati Cirebon · Kelas 5B · Kelompok 9 · Semester V 2026/2027

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/)

🔗 **Aplikasi web (demo langsung): <https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/>**

Repository ini berfokus pada pengembangan dan penyetelan model klasifikasi **k-Nearest Neighbors (k-NN)** untuk memprediksi apakah seorang pelanggan toko daring berasal dari **Inggris (UK) atau dari luar Inggris (non-UK)** berdasarkan pola transaksi belanjanya pada dataset **Online Retail II**. Dalam tahap eksperimen (`Pertemuan 13`), model k-NN turut diuji bandingkan dengan algoritma **Naïve Bayes** sebagai pembanding (*benchmark*), namun **Naïve Bayes tidak digunakan** pada tahap akhir karena kinerjanya jauh lebih lemah dalam mendeteksi kelas minoritas (`non-UK`). Model **k-NN terpilih** kemudian dikemas menjadi aplikasi web interaktif berbasis Streamlit.

> **Ringkasan hasil:** Dari ketiga varian yang diuji, model berbasis **k-Nearest Neighbors (k-NN)** memberikan performa terbaik dalam melampaui model tebakan mayoritas (`UK`), sedangkan **Naïve Bayes tidak digunakan** karena gagal mengenali pola kelas `non-UK` secara memadai. Meskipun k-NN menjadi model terbaik pada eksperimen ini, keenam fitur perilaku belanja memiliki keterbatasan sinyal alami dalam membedakan pelanggan UK dan non-UK, sehingga keluaran aplikasi dilaporkan secara transparan sebagai dugaan statistik semata dan tidak ditujukan untuk keputusan bisnis (lihat [Hasil](#hasil) dan [Kesimpulan](#kesimpulan)).

---

## Daftar Isi

1. [Tim](#tim)
2. [Pertanyaan Analitik](#pertanyaan-analitik)
3. [Dataset](#dataset)
4. [Temuan Eksplorasi dan Praproses Data](#temuan-eksplorasi-dan-praproses-data)
5. [Struktur Repository](#struktur-repository)
6. [Alur Kerja dan Metodologi](#alur-kerja-dan-metodologi)
7. [Hasil](#hasil)
8. [Kesimpulan](#kesimpulan)
9. [Aplikasi Web](#aplikasi-web)
10. [Keterbatasan](#keterbatasan)
11. [Cara Menjalankan](#cara-menjalankan)
12. [Status Pengerjaan](#status-pengerjaan)
13. [Sumber Data](#sumber-data)

---

## Tim

| Anggota | Peran |
| --- | --- |
| Dimas Faturohman | `Varian 1: k-NN Dasar` |
| Kurniawan Aji Saputra Romadhon | `Varian 2: Penyetelan Hiperparameter k-NN` |
| Faija Kulla Azmina | `Varian 3: Eksperimen Pembanding Naïve Bayes` |

Eksplorasi dan pembersihan awal dataset transaksi, praproses bersama (`Pertemuan 12A`), komparasi hasil eksperimen (`Pertemuan 13`), serta pengemasan artefak dan aplikasi web (`P14`) dikerjakan secara kolaboratif oleh Kelompok 9.

## Pertanyaan Analitik

> Bagaimana kinerja algoritma **k-Nearest Neighbors (k-NN)**—baik konfigurasi dasar maupun hasil penyetelan hiperparameter—dalam memprediksi asal negara pelanggan toko daring (**UK** vs **non-UK**) berdasarkan pola belanjanya dibandingkan tolok ukur (*baseline*) tebakan mayoritas serta algoritma pembanding **Naïve Bayes**?

## Dataset

**Online Retail II** (UCI Machine Learning Repository, lisensi CC BY 4.0). Dataset berisi riwayat transaksi riil sebuah toko ritel daring yang berbasis di Inggris (UK) selama periode **2009–2011**, yang dibersihkan dan diagregasi pada tingkat pelanggan (*customer-level*).

- **Sumber data mentah:** Transaksi retail daring (2009–2011) dengan atribut `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, dan `Country`.
- **Hasil praproses & agregasi:** Data transaksi dibersihkan dari baris tanpa `Customer ID`, faktur pembatalan (*cancelled*), dan nilai anomali di [`Preprocessing_Online_Retail_II.ipynb`](Preprocessing_Online_Retail_II.ipynb), lalu diagregasi menjadi satu baris per pelanggan dengan target biner asal negara (**UK** vs **non-UK**).

| Komponen Data | Keterangan | Peran |
| --- | --- | --- |
| Fitur Numerik & Kategorik | Enam fitur agregasi perilaku belanja pelanggan (rincian nama kolom, rentang, dan median tersimpan otomatis di `P14/metadata.json`) | **Fitur Input** |
| Asal Negara (`Country` → `UK` / `non-UK`) | Binerisasi negara asal pelanggan dengan kelas positif `non-UK` | **Target** |

## Temuan Eksplorasi dan Praproses Data

Eksplorasi dan pembersihan data dilakukan pada [`Eksploratory_Data_Online_Retail_II.ipynb`](Eksploratory_Data_Online_Retail_II.ipynb) dan [`Preprocessing_Online_Retail_II.ipynb`](Preprocessing_Online_Retail_II.ipynb):

1. **Ketidakseimbangan kelas target (Imbalanced Class):** Mayoritas pelanggan berasal dari Inggris (**UK**), sedangkan pelanggan luar Inggris (**non-UK**) merupakan kelas minoritas. Karena model yang selalu menjawab `UK` sudah menghasilkan akurasi tinggi, evaluasi berfokus pada **macro-F1**, **recall non-UK**, dan **precision non-UK** dengan pembagian data berstrata (*stratified split*).
2. **Kebutuhan penskalaan fitur untuk k-NN:** Karena **k-NN** menghitung kemiripan antarpelanggan berdasarkan jarak geometris (seperti Euclidean/Manhattan), perbedaan rentang antarfitur belanja (misalnya total nilai transaksi vs frekuensi pembelian) wajib diseragamkan menggunakan *scaler* di dalam `Pipeline`.
3. **Sinyal fitur yang saling tumpang tindih:** Distribusi perilaku belanja antara pelanggan UK dan non-UK memiliki kemiripan yang tinggi, sehingga penyetelan jumlah tetangga (`k`) dan pembobotan jarak pada k-NN menjadi krusial untuk menangkap pola lokal kelas `non-UK`.

## Struktur Repository

```text
.
├── README.md
├── Eksploratory_Data_Online_Retail_II.ipynb
├── Preprocessing_Online_Retail_II.ipynb
├── Pertemuan_12_P12A_Praproses_dan_Pembagian/
│   ├── P12A_Bersama_Praproses_dan_Pembagian_(Kelompok_9).ipynb
│   └── dasar_bersama.joblib
├── Pertemuan_13_Eksperimen_Varian/
│   ├── P12B_Varian1_kNN_Dasar.ipynb
│   ├── P12C_Varian2_Penyetelan_kNN.ipynb
│   ├── P12D_Varian3_Naive_Bayes.ipynb          # Pembanding (tidak dipakai di model akhir)
│   ├── P13_Perbandingan_Tiga_Varian.ipynb
│   ├── varian1_knn_dasar.joblib
│   ├── varian2_knn_setel.joblib
│   ├── varian3_naive_bayes.joblib
│   └── artefak_p13.joblib
├── P14/
│   ├── P14_Artefak_dan_Aplikasi.ipynb
│   ├── app.py
│   ├── model_terpilih.joblib                   # Pipeline model k-NN terpilih
│   ├── metadata.json
│   ├── requirements.txt
│   └── lima_baris_uji.csv
└── .devcontainer/
    └── devcontainer.json