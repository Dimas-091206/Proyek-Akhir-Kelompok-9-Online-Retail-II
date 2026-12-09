# Prediksi Asal Negara Pelanggan Toko Daring (UK vs non-UK) dengan k-NN dan Naïve Bayes

Proyek Akhir **Pembelajaran Mesin (INF62325)** · S1 Informatika, Fakultas Ilmu Tarbiyah dan Keguruan
Universitas Islam Negeri Siber Syekh Nurjati Cirebon · Kelas 5B · Kelompok 9 · Semester V 2026/2027

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/)

🔗 **Aplikasi web (demo langsung): <https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/>**

Repository ini membandingkan dua algoritma klasifikasi, **k-Nearest Neighbors (k-NN)** dan **Gaussian Naïve Bayes**, untuk memprediksi apakah seorang pelanggan toko daring berasal dari **Inggris (UK) atau dari luar Inggris (non-UK)** dari enam fitur perilaku belanjanya pada dataset **Online Retail II**. Model terpilih dikemas menjadi aplikasi web Streamlit.

> **Ringkasan hasil:** keenam fitur belanja hampir tidak membawa informasi tentang asal negara pelanggan. Model terpilih (k-NN hasil penyetelan, k = 3) hanya sedikit di atas model yang selalu menjawab "UK" dan baru menemukan 2 dari 104 pelanggan non-UK pada data uji, sehingga belum dapat disebut andal. Naïve Bayes tidak dipilih bukan karena jauh lebih lemah, melainkan karena skor validasi silangnya paling rendah, dan selisih antarvarian terlalu kecil untuk dibedakan dari kebetulan. Temuan ini dilaporkan apa adanya, lengkap dengan buktinya (lihat [Hasil](#hasil)).

---

## Daftar Isi

1. [Tim](#tim)
2. [Pertanyaan Analitik](#pertanyaan-analitik)
3. [Dataset](#dataset)
4. [Temuan Eksplorasi Data](#temuan-eksplorasi-data)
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

| Anggota | NIM | Peran |
| --- | --- | --- |
| Kurniawan Aji Saputra Romadhon | `[isi NIM]` | Varian 1: k-NN dasar |
| Faija Kulla Azmina | `[isi NIM]` | Varian 2: penyetelan parameter k-NN |
| Dimas Faturohman | 2488010003 | Varian 3: Naïve Bayes (algoritma pembanding) |

Eksplorasi data (Tahap 1), praproses bersama (Pertemuan 12A), tabel perbandingan dan eksperimen pemilihan fitur (Pertemuan 13), serta pengemasan model dan aplikasi web (Pertemuan 14) dikerjakan bersama satu kelompok.

## Pertanyaan Analitik

> Apakah seorang pelanggan toko daring berasal dari Inggris (UK) atau dari luar Inggris (non-UK) berdasarkan recency, frekuensi, total belanja, jumlah produk unik, jumlah item, dan jumlah pembatalan, dan algoritma mana yang lebih tepat memprediksinya: k-NN atau Naïve Bayes? Pembandingnya adalah model yang selalu menjawab "UK" (macro-F1 ≈ 0,477; akurasi ≈ 91,2%; recall non-UK 0).

## Dataset

**Online Retail II** (UCI Machine Learning Repository, lisensi CC BY 4.0). Data transaksi nyata sebuah toko daring berbasis dan terdaftar di Inggris (tanpa toko fisik) dari 1 Desember 2009 sampai 9 Desember 2011. Perusahaan ini terutama menjual barang hadiah untuk berbagai kesempatan, dan banyak pelanggannya adalah pedagang grosir.

- **Data mentah:** `online_retail_II.xlsx`, dua lembar (525.461 dan 541.910 baris), digabung menjadi **1.067.371 baris × 8 kolom** (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`). Satu baris adalah satu item pada satu faktur, bukan satu pelanggan.
- **Setelah pembersihan:** **794.165 baris** (74,4% dari data awal), lalu diagregasi menjadi **5.852 pelanggan** (satu baris per pelanggan) dengan 14 kolom, disimpan sebagai `data_bersih_pelanggan.csv`.
- **Sebaran kelas target:** 5.334 pelanggan UK (91,15%) dan 518 pelanggan non-UK (8,85%).

Berkas data tidak disertakan di repository ini. Data mentah dapat diunduh dari halaman UCI (lihat [Sumber Data](#sumber-data)), sedangkan `data_bersih_pelanggan.csv` dihasilkan oleh notebook eksplorasi dan diunduh otomatis oleh notebook berikutnya (lihat [Cara Menjalankan](#cara-menjalankan)).

Kolom yang dipakai model, seluruhnya diturunkan per pelanggan dari data transaksi:

| Kolom | Arti | Satuan | Peran |
| --- | --- | --- | --- |
| `recency` | Hari sejak pembelian terakhir (terhadap 10 Desember 2011) | hari | Fitur |
| `frekuensi` | Jumlah faktur pembelian yang berbeda | faktur | Fitur |
| `total_belanja` | Total nilai pembelian kotor, tanpa pembatalan | GBP | Fitur |
| `produk_unik` | Jumlah kode produk berbeda yang pernah dibeli | produk | Fitur |
| `total_item` | Jumlah unit seluruh pembelian | unit | Fitur |
| `n_faktur_batal` | Jumlah faktur pembatalan | faktur | Fitur |
| `kelompok_negara` | Asal negara pelanggan: `UK` (United Kingdom) atau `non-UK` (semua negara lain) | kategori | **Target** (kelas positif: `non-UK`) |

Kolom hasil agregasi yang **dibuang dari fitur**: `Customer ID` (pengenal), `negara` dan `n_negara` (menyusun target, kebocoran data), serta `tenure_hari`, `rata_nilai_faktur`, `nilai_batal`, dan `total_belanja_bersih` (tidak masuk daftar fitur proposal dan sebagian turunan langsung dari fitur lain). Kamus data lengkap dihasilkan oleh notebook eksplorasi (Langkah 7).

## Temuan Eksplorasi Data

Eksplorasi lengkap (beserta grafiknya) ada di [`Eksploratory_Data_Online_Retail_II.ipynb`](Eksploratory_Data_Online_Retail_II.ipynb). Tiga temuan yang menentukan keputusan berikutnya:

1. **Kelas target tidak seimbang.** Pelanggan non-UK hanya 8,85%. Model yang selalu menjawab "UK" sudah akurat sekitar 91%, jadi akurasi menyesatkan. Metrik utama proyek ini adalah **macro-F1**, dilengkapi recall dan precision kelas non-UK, dengan pembagian data berstrata. Kelas non-UK sendiri terdiri atas 40 negara (15 di antaranya hanya 1 sampai 2 pelanggan) yang digabung menjadi satu kelas.
2. **Mutu data mentah rendah dan banyak yang tersamar.** `Customer ID` kosong pada 243.007 baris (22,77%), dan kosongnya tidak acak (14% sampai 38% per bulan). Ada 34.335 baris duplikat, 6.202 baris `Price` nol dan 5 baris `Price` negatif, 22.950 baris `Quantity` negatif, serta 6.094 baris kode non-produk (ongkos kirim, biaya, penyesuaian) yang tidak terdeteksi oleh `isna()`. Pembersihannya: baris tanpa `Customer ID`, duplikat, kode non-produk, dan `Price` ≤ 0 dibuang. **Faktur pembatalan tidak dibuang**, melainkan dipertahankan dan dijadikan fitur `n_faktur_batal`. Pencilan nilai belanja dipertahankan karena merupakan pelanggan nyata.
3. **Fitur lemah memisahkan UK dari non-UK.** Pada diagram kotak, sebaran UK dan non-UK saling tumpang-tindih untuk `frekuensi`, `total_belanja`, `recency`, dan `produk_unik` (median `frekuensi` sama-sama 3). Korelasi terbesar fitur dengan target hanya 0,0701 (`total_item`). Di antara fitur sendiri, `total_belanja` dan `total_item` berkorelasi 0,8626. Ini sudah memberi peringatan sejak awal bahwa model sulit mengungguli tolok ukur.

Satu keputusan yang patut dicatat: total belanja dihitung **kotor** (tanpa pembatalan). Pada pelanggan 12346, total kotornya 77.353 GBP tetapi bersihnya hanya 169 GBP karena membeli lalu membatalkan 74.215 unit; versi bersih disimpan di data tetapi tidak dipakai sebagai fitur.

## Struktur Repository

```
.
├── README.md
├── Eksploratory_Data_Online_Retail_II.ipynb     # Tahap 1: eksplorasi, pembersihan, agregasi per pelanggan
├── Preprocessing_Online_Retail_II.ipynb         # praproses awal (log1p + StandardScaler); pipeline akhir ada di P12A
├── Pertemuan_12_P12A_Praproses_dan_Pembagian/
│   ├── P12A_Bersama_Praproses_dan_Pembagian_(Kelompok_9).ipynb
│   └── dasar_bersama.joblib                     # pembagian latih/uji bersama
├── Pertemuan_13_Eksperimen_Varian/
│   ├── P12B_Varian1_kNN_Dasar.ipynb
│   ├── P12C_Varian2_Penyetelan_kNN.ipynb
│   ├── P12D_Varian3_Naive_Bayes.ipynb
│   ├── P13_Perbandingan_Tiga_Varian.ipynb
│   ├── varian1_knn_dasar.joblib
│   ├── varian2_knn_setel.joblib
│   ├── varian3_naive_bayes.joblib
│   └── artefak_p13.joblib
├── P14/
│   ├── P14_Artefak_dan_Aplikasi.ipynb
│   ├── app.py                                   # aplikasi Streamlit
│   ├── model_terpilih.joblib                    # Pipeline: praproses + k-NN (Varian 2)
│   ├── metadata.json                            # fitur, rentang, median, kinerja uji
│   ├── requirements.txt
│   └── lima_baris_uji.csv                       # lima baris untuk menguji aplikasi
└── .devcontainer/devcontainer.json              # konfigurasi GitHub Codespaces
```

## Alur Kerja dan Metodologi

```
Eksplorasi ─► data_bersih_pelanggan.csv ─► P12A (praproses & pembagian) ─► P12B Varian 1 ┐
 (Tahap 1)                                        │                        P12C Varian 2 ├─► P13 perbandingan ─► P14 artefak ─► aplikasi web
                                                  └─ dasar_bersama.joblib  P12D Varian 3 ┘                                      (Streamlit)
                                                     dibaca oleh ketiga varian
```

**Prinsip yang dijaga di seluruh notebook:**

- **Satu pembagian data untuk tiga varian.** Data dibagi sekali di P12A (80% latih = 4.681 pelanggan, 20% uji = 1.171 pelanggan dengan 104 non-UK, `stratify`, `random_state=42`). Ketiga varian memuat pembagian itu, tidak membuat ulang. Sidik ringkas pembagian (**kunci data** `524748913df2`) diperiksa di P13, dan perbandingan ditolak bila kuncinya berbeda.
- **Praproses di dalam `Pipeline`.** `ColumnTransformer` (imputasi median, lalu `StandardScaler` untuk k-NN) dipasang hanya pada data latih di setiap lipatan, sehingga tidak ada kebocoran dari lipatan validasi. Semua fitur numerik, jadi tidak ada *one-hot encoding* dan hasil praproses tetap 6 kolom.
- **Kolom penyusun target tidak pernah menjadi fitur.** `negara` dan `n_negara` dikeluarkan, dan daftar fiturnya dijaga `assert`.
- **Data uji dibuka satu kali.** Pemilihan model memakai validasi silang berstrata 5 lipatan pada data latih. Model dipilih dulu, baru data uji dibuka di P13 hanya untuk melaporkan hasil.
- **Tolok ukur.** `DummyClassifier(strategy='most_frequent')`: f1_macro 0,4769, akurasi 0,9116 (validasi silang), recall non-UK 0. Model yang tidak melampaui angka ini dianggap belum belajar apa pun.

**Tiga varian:**

| Varian | Pengerja | Isi |
| --- | --- | --- |
| 1 | Kurniawan | k-NN dasar (k=5, `uniform`, `euclidean`) + uji dengan/tanpa penskalaan |
| 2 | Faija | `GridSearchCV` atas seluruh Pipeline: k = 3, 5, 7, 9, 11, 15 (bobot `uniform` dan jarak `euclidean` tetap), skor f1_macro, 5 lipatan |
| 3 | Dimas | `GaussianNB` dengan `var_smoothing` disetel (13 nilai, 1e-12 sampai 1); pemilihan varian Naïve Bayes yang sesuai; uji pengaruh penskalaan |

## Hasil

### Tabel 1: validasi silang 5 lipatan (data latih)

| Varian | f1_macro | Simp. baku | Terendah – Tertinggi | Parameter |
| --- | --- | --- | --- | --- |
| Tolok ukur (selalu "UK") | 0,4769 | – | – | – |
| 1. k-NN dasar | 0,5012 | 0,0091 | 0,4864 – 0,5111 | k=5, uniform, euclidean |
| **2. k-NN disetel** | **0,5164** | 0,0137 | 0,5023 – 0,5389 | k=3, uniform, euclidean |
| 3. Naïve Bayes | 0,4980 | 0,0219 | 0,4721 – 0,5254 | var_smoothing=1e-9 |

Selisih Varian 2 terhadap Varian 1 dihitung per lipatan: rata-rata +0,0152, simpangan baku selisih 0,0118, **rasio 1,29** (Varian 2 menang di 4 dari 5 lipatan). Rasio di antara 1 dan 2 berarti **kecenderungan, belum bukti kuat**. Selisih Varian 2 terhadap Varian 3 lebih kecil lagi dibanding sebarannya (rasio sekitar 0,6, dihitung dengan cara yang sama). Ketiga varian berada di atas tolok ukur, tetapi keunggulan Varian 3 hanya 0,0211, lebih kecil daripada simpangan bakunya sendiri (0,0219).

### Tabel 2: data uji (1.171 pelanggan, 104 non-UK), dibuka satu kali

| Varian | Akurasi | macro-F1 | Recall non-UK | Precision non-UK | F1 non-UK | Ditandai non-UK (benar) |
| --- | --- | --- | --- | --- | --- | --- |
| Tolok ukur | 0,9112 | 0,4768 | 0 | – | 0 | 0 |
| 1. k-NN dasar | 0,9061 | 0,4754 | 0,0000 | 0,0000 | 0,000 | 6 (0) |
| **2. k-NN disetel** (terpilih) | 0,8950 | 0,4880 | 0,0192 | 0,0870 | 0,031 | 23 (2) |
| 3. Naïve Bayes | 0,8992 | 0,5051 | 0,0385 | 0,1818 | 0,063 | 22 (4) |

Kolom terakhir dihitung dari akurasi dan recall. Model terpilih (Varian 2) menemukan 2 dari 104 pelanggan non-UK, tetapi menandai 23 orang sebagai non-UK sehingga 21 di antaranya salah. Precision-nya (0,087) bahkan sedikit di bawah proporsi non-UK di data uji (0,0888), jadi daya tebaknya setara tebakan acak. Skornya juga turun dari validasi silang (0,5164 menjadi 0,4880), sesuai dugaan bahwa skor validasi silang Varian 2 sedikit optimistis karena dipakai memilih parameternya. Akurasi ketiga varian semuanya di bawah atau setara tolok ukur (0,9112).

Pada data uji, Naïve Bayes secara nominal tertinggi (macro-F1 0,5051), tetapi data uji **tidak dijadikan dasar memilih model**, dan selisihnya hanya beberapa pelanggan (4 melawan 2 pelanggan non-UK yang ditemukan dari 104), sebanding dengan kebetulan.

### Penyetelan k pada Varian 2 (validasi silang)

| k | Akurasi CV (%) | f1_macro | Recall non-UK |
| --- | --- | --- | --- |
| **3** | 90,22 | **0,5164** | 0,0508 |
| 5 | 90,98 | 0,5012 | 0,0266 |
| 7 | 90,98 | 0,4810 | 0,0048 |
| 9 | 91,13 | 0,4816 | 0,0048 |
| 11 | 91,16 | 0,4769 | 0,0000 |
| 15 | 91,16 | 0,4769 | 0,0000 |

Makin besar k, akurasi naik mendekati garis dasar (91,15%) tetapi model makin sering menjawab "UK" saja (f1_macro turun ke tolok ukur 0,4769, recall non-UK menjadi 0). Karena kelasnya timpang, k dipilih dengan **f1_macro**, bukan akurasi. k terbaik (3) jatuh di tepi bawah rentang yang dicoba, sehingga nilai k yang lebih kecil tidak pernah diuji.

### Tabel 3: eksperimen pemilihan fitur (model Varian 2, validasi silang)

| Himpunan fitur | Jumlah fitur | Yang dibuang | f1_macro | Selisih dari A |
| --- | --- | --- | --- | --- |
| A. Seluruh fitur | 6 | – | 0,5164 (± 0,0137) | 0 |
| B. Tanpa `frekuensi` (paling redundan) | 5 | `frekuensi` | 0,4929 (± 0,0055) | −0,0235 |
| C. Tanpa `total_item` (paling berkait target) | 5 | `total_item` | 0,5018 (± 0,0165) | −0,0146 |

`frekuensi` adalah kolom dengan rata-rata |r| tertinggi terhadap fitur lain (0,5463), dan `total_item` paling berkait dengan target (|r| = 0,0701, sangat kecil). Kedua pembuangan menurunkan skor. Penurunan pada baris C (0,0146) hanya sedikit melampaui simpangan baku himpunan A (0,0137), jadi tipis. Kelompok **tidak menyimpulkan ada fitur yang terbukti boleh dibuang**, dan formulir aplikasi tetap memakai keenam fitur.

### Pengaruh penskalaan

| Model | Perlakuan | f1_macro |
| --- | --- | --- |
| k-NN (k=5, Varian 1) | dengan penskalaan | 0,5012 (± 0,0091) |
| k-NN (k=5, Varian 1) | tanpa penskalaan | 0,4816 (± 0,0085) |
| Naïve Bayes (Varian 3) | tanpa skala, `var_smoothing` 1e-9 | 0,4980 |
| Naïve Bayes (Varian 3) | dengan skala, `var_smoothing` sama | 0,4979 |
| Naïve Bayes (Varian 3) | dengan skala, `var_smoothing` disetel ulang | 0,4980 |

Penskalaan menaikkan f1_macro k-NN sebesar 0,0196, karena jarak antarpelanggan tanpa penskalaan hampir sepenuhnya ditentukan `total_belanja` dan `total_item` yang berskala ribuan, sedangkan `n_faktur_batal` hanya berskala satuan. Pada Naïve Bayes penskalaan tidak berpengaruh (selisih 0,0001), karena pada `var_smoothing` yang terpilih tambahan varians buatan terlalu kecil untuk berpengaruh, baik tanpa maupun dengan penskalaan. Skor Naïve Bayes hampir datar (0,4979 sampai 0,4980) untuk `var_smoothing` 1e-12 sampai 1e-9, jadi nilai "terbaik" 1e-9 tidak bermakna kuat.

### Biaya komputasi

| Varian | Ukuran berkas model | Waktu prediksi 1.600 baris* |
| --- | --- | --- |
| 1. k-NN dasar | 547,6 KB | 25,8 ms |
| 2. k-NN disetel | 547,6 KB | 199,5 ms |
| 3. Naïve Bayes | 2,6 KB | 7,6 ms |

\*Satu kali pengukuran di Google Colab; waktu bervariasi antarpengukuran (pengukuran terpisah di notebook Varian 2 mencatat 45,8 ms), jadi yang dibaca adalah urutannya. k-NN menyimpan seluruh data latih di dalam model, sedangkan Naïve Bayes hanya menyimpan rata-rata, varians, dan peluang awal per kelas.

## Kesimpulan

1. **Varian 2 (k-NN disetel, k = 3) dipilih** karena memiliki f1_macro validasi silang tertinggi (0,5164). Keunggulannya atas Varian 1 hanya kecenderungan (rasio 1,29), dan atas Varian 3 belum berarti.
2. **Tidak ada varian yang andal.** Pada data uji, model terpilih menemukan 2 dari 104 pelanggan non-UK dan macro-F1-nya (0,4880) hanya 0,0112 di atas tolok ukur (0,4768), sementara akurasinya (0,8950) di bawah tolok ukur (0,9112).
3. **Naïve Bayes tidak dipilih karena skor validasi silangnya terendah (0,4980), bukan karena jauh lebih lemah.** Keunggulannya atas tolok ukur lebih kecil daripada simpangan baku antarlipatan, dan pada data uji hasilnya nominal paling tinggi tetapi sebanding kebetulan. Asumsinya memang dilanggar (fitur tidak saling bebas: `total_belanja` dan `total_item` berkorelasi 0,86, dan sebaran sangat menceng), tetapi penyebab utama hasil yang lemah adalah sinyal fitur yang kecil. Naïve Bayes jauh lebih ringan (2,6 KB melawan 547,6 KB), sebuah pertukaran antara mutu dan ukuran yang dapat dibuka kembali bila aplikasi sulit dimuat.
4. **Yang kurang adalah sinyal, bukan algoritma.** Korelasi terbesar fitur dengan target hanya 0,07 dan sebaran kedua kelas saling tumpang-tindih, sehingga mengganti algoritma atau menyetel parameter hanya menggeser hasil sedikit.
5. **Formulir aplikasi tetap enam isian** (recency, frekuensi, total belanja, produk unik, total item, jumlah faktur batal), karena tidak ada fitur yang terbukti aman dibuang.

## Aplikasi Web

🔗 **<https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/>** (di-deploy di Streamlit Community Cloud dari folder [`P14/`](P14/), berkas utama `app.py`)

Aplikasi memuat model terpilih (Varian 2, k-NN disetel) dan tidak melatih ulang apa pun. Aplikasi terdiri atas satu halaman dengan tiga bagian:

| Bagian | Fungsi |
| --- | --- |
| **Formulir (sidebar)** | Enam isian angka. Nilai awal adalah **median** pelanggan pada data latih (bukan titik tengah rentang, karena rentang sangat lebar akibat pelanggan bernilai ekstrem), dibatasi rentang data latih, dan tiap isian memiliki keterangan satuan. Tombol **Prediksi** menampilkan kelas prediksi (`UK` atau `non-UK`) dan grafik peluang tiap kelas. |
| **Tentang model ini** | Metrik data uji (accuracy, macro-F1, recall dan precision non-UK) dibandingkan dengan model yang selalu menjawab UK, disertai peringatan merah otomatis bila recall kelas non-UK di bawah 50%. |
| **Uji banyak baris sekaligus** | Unggah CSV berisi keenam kolom fitur untuk memprediksi banyak pelanggan. Bila berkas memuat kolom `y_prediksi_colab`, aplikasi membandingkannya dengan prediksi aplikasi, dan menampilkan pesan kecocokan. Berkas contoh: [`P14/lima_baris_uji.csv`](P14/lima_baris_uji.csv). |

> **Catatan probabilitas.** Model terpilih memakai k = 3, sehingga peluang hanya bernilai 0, 1/3, 2/3, atau 1. Aplikasi menampilkan catatan bahwa angka tersebut **bukan probabilitas sebenarnya**, alih-alih memajang "skor keyakinan" yang menyesatkan.

Dengan nilai awal median, aplikasi memprediksi `UK`. Dua contoh isian yang menghasilkan `non-UK` (diambil dari `lima_baris_uji.csv`):

| recency | frekuensi | total_belanja | produk_unik | total_item | n_faktur_batal | Prediksi | Aktual |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | 2 | 2466,85 | 83 | 1169 | 0 | non-UK | non-UK |
| 602 | 1 | 329,22 | 22 | 450 | 0 | non-UK | UK (salah tebak) |

Berkas CSV masukan memakai kolom `recency, frekuensi, total_belanja, produk_unik, total_item, n_faktur_batal`.

## Keterbatasan

- Data berasal dari satu toko daring di Inggris pada 2009 sampai 2011, dan banyak pelanggannya pedagang grosir, sehingga hasil tidak dapat digeneralisasi ke toko lain.
- Hanya 518 pelanggan non-UK (104 di data uji), sehingga angka data uji sangat sensitif terhadap beberapa pelanggan saja.
- Hanya 5 lipatan validasi silang; selisih antarvarian yang kecil belum dapat dibedakan dari kebetulan.
- Kelas non-UK menggabungkan 40 negara, 15 di antaranya hanya 1 sampai 2 pelanggan.
- Fitur dan target dihitung dari jendela waktu yang sama, tanpa pemisahan waktu antara fitur dan target.
- Total belanja dihitung kotor (tanpa pembatalan). Pada pelanggan dengan banyak pembatalan, nilainya jauh berbeda dari versi bersih.
- k terbaik (3) jatuh di tepi bawah rentang yang dicoba, dan skor validasi silang Varian 2 sedikit optimistis karena dipakai memilih parameter.
- Model terpilih (k = 3) hanya menghasilkan peluang 0, 1/3, 2/3, atau 1, sehingga aplikasi tidak dapat menampilkan skor keyakinan yang bermakna.
- Hasil **tidak boleh dipakai untuk keputusan nyata** (misalnya menilai atau memperlakukan pelanggan tertentu secara berbeda).

## Cara Menjalankan

### Opsi 1: buka aplikasi yang sudah di-deploy

Cukup buka **<https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/>**. Bila aplikasi sedang tidur (Streamlit Community Cloud menidurkan aplikasi yang lama tidak dikunjungi), klik tombol untuk membangunkannya dan tunggu beberapa saat.

### Opsi 2: jalankan aplikasi di komputer sendiri

```bash
git clone https://github.com/Dimas-091206/Proyek-Akhir-Kelompok-9-Online-Retail-II.git
cd Proyek-Akhir-Kelompok-9-Online-Retail-II

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r P14/requirements.txt
pip install streamlit            # tidak ada di requirements.txt karena sudah dipasang Streamlit Cloud

streamlit run P14/app.py
```

Aplikasi terbuka di <http://localhost:8501>. Repository ini juga menyertakan konfigurasi **GitHub Codespaces** (`.devcontainer/`) yang langsung menjalankan aplikasi.

### Opsi 3: jalankan notebook

Notebook ditulis untuk **Google Colab** (tiap notebook memiliki tombol *Open in Colab*), dan hasil antarnotebook dibaca dari `MyDrive/proyek_akhir_ml/`.

**Sumber data.** Notebook eksplorasi membaca `online_retail_II.xlsx`, yang harus diunggah ke Colab (`/content/`) setelah diunduh dari halaman UCI. Notebook P12A dan sesudahnya mengunduh `data_bersih_pelanggan.csv` otomatis dari Google Drive (`gdown` dengan `FILE_ID` di notebook), sehingga tidak perlu menjalankan eksplorasi lagi.

**Versi pustaka.** Berkas `.joblib` menyimpan rujukan ke kelas internal scikit-learn, sehingga versi harus sama dengan saat model disimpan:

| Pustaka | Versi |
| --- | --- |
| scikit-learn | **1.9.1** (diperiksa dengan `assert` di tiap notebook, dan disematkan di `requirements.txt`) |
| pandas, numpy, joblib | bebas, mengikuti Python di server (notebook dijalankan dengan pandas 2.2.3 di Colab) |

**Urutan menjalankan notebook:**

1. `Eksploratory_Data_Online_Retail_II.ipynb`: menghasilkan `data_bersih_pelanggan.csv` dan kamus data.
2. `Pertemuan_12_.../P12A_Bersama_Praproses_dan_Pembagian_(Kelompok_9).ipynb`: **dijalankan satu orang saja**, lalu `dasar_bersama.joblib` dibagikan. Bila tiap anggota menjalankannya sendiri, pembagian data berbeda dan ketiga varian tidak lagi dapat dibandingkan.
3. `P12B`, `P12C`, `P12D` (tiga varian): boleh dijalankan paralel, masing-masing memuat `dasar_bersama.joblib` dan menyimpan berkas `.joblib` variannya.
4. `P13_Perbandingan_Tiga_Varian.ipynb`: membaca ketiga varian, memeriksa kunci data, membuka data uji satu kali, dan menyimpan `artefak_p13.joblib`.
5. `P14/P14_Artefak_dan_Aplikasi.ipynb`: mengemas model terpilih menjadi lima berkas aplikasi (`app.py`, `model_terpilih.joblib`, `metadata.json`, `requirements.txt`, `lima_baris_uji.csv`).

`Preprocessing_Online_Retail_II.ipynb` adalah praproses awal yang memakai transformasi log1p; tidak dipakai langsung oleh ketiga varian, yang memakai pipeline dari P12A (imputasi median dan `StandardScaler`).

**Memuat model hasil akhir:**

```python
import joblib
import pandas as pd

model = joblib.load("P14/model_terpilih.joblib")   # Pipeline: praproses + k-NN (Varian 2)

contoh = pd.DataFrame([{"recency": 95, "frekuensi": 3, "total_belanja": 848.33,
                        "produk_unik": 44, "total_item": 480, "n_faktur_batal": 0}])
print(model.predict(contoh))                        # ['UK'] atau ['non-UK']
```

> Urutan dan nama kolom harus sama dengan saat pelatihan; `ColumnTransformer` mengenali kolom berdasarkan nama.

## Status Pengerjaan

- [ ] Proposal disetujui (`00_proposal.pdf`, belum ada di repository ini)
- [x] Tahap 1: eksplorasi data
- [x] Pertemuan 12: praproses bersama dan tiga varian
- [x] Pertemuan 13: perbandingan tiga varian dan eksperimen pemilihan fitur
- [x] Pertemuan 14: pengemasan model dan aplikasi web
- [x] Deploy aplikasi: <https://prediksi--asal-pelanggan-klasifikasi.streamlit.app/>

## Sumber Data

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5CG6D>. Halaman dataset: <https://archive.ics.uci.edu/dataset/502/online+retail+ii> (lisensi CC BY 4.0).
