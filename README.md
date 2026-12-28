# Analisis Sentimen Ulasan Produk Sarana Farm Menggunakan GRU dan DistilBERT

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiGRU-EE4C2C.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT-FFD21E.svg)](https://huggingface.co/)
[![React](https://img.shields.io/badge/React-19%20%2B%20Vite-61DAFB.svg)](https://react.dev/)

---

## 1. Project Description

### Latar Belakang
Pertumbuhan e-commerce sarana pertanian dan peternakan (*farm*) — seperti pupuk, benih, pakan, nutrisi, pestisida, dan alat pertanian — menghasilkan puluhan ribu ulasan pelanggan dalam bahasa Indonesia yang tidak baku, penuh singkatan, salah ketik, dan ketidakseimbangan kelas (*class imbalance*). Pengolahan ulasan secara manual tidak efisien untuk memantau kepuasan pelanggan serta mendeteksi keluhan kualitas produk atau pengiriman secara cepat.

Proyek ini dikembangkan untuk menganalisis dan membandingkan performa arsitektur *deep learning* sekuensial (**BiGRU**) dan arsitektur *transformer* multibahasa (**DistilBERT**) dalam mengklasifikasikan ulasan produk sarana farm ke dalam **4 kelas sentimen**: `negative`, `neutral`, `positive`, dan `others`.

### Tujuan Pengembangan
1. Membangun pipeline pembersihan teks bahasa Indonesia (*normalisasi slang*, deduplikasi, resolusi konflik label, serta penanganan ketidakseimbangan kelas).
2. Melatih dan membandingkan performa model **BiGRU (2-layer)** dan **DistilBERT (`distilbert-base-multilingual-cased`)** menggunakan *Focal Loss* berbobot.
3. Menyediakan aplikasi dashboard web interaktif berbasis **Streamlit** (serta versi **React + Vite**) untuk eksplorasi distribusi dataset, perbandingan skor evaluasi & *Confusion Matrix*, analisis error dengan kalibrasi ambang batas negatif ($\tau$), uji prediksi ulasan secara langsung, dan impor dataset/artefak evaluasi dari Google Colab.

### Fitur Utama Dashboard
- **Ringkasan Evaluasi**: Kartu KPI performa, perbandingan skor model (Akurasi, Precision, Recall, F1 Macro, F1 Weighted), kurva *Validation Loss per Epoch*, dan *Confusion Matrix* 4×4 untuk BiGRU & DistilBERT.
- **Distribusi Data**: Pratinjau proses deduplikasi, deteksi konflik label, simulasi pembagian data stratifikasi **70% / 15% / 15%**, pengaturan *oversampling* minoritas, perhitungan bobot kelas teredam, pencarian/filter ulasan, dan ekspor sampel CSV.
- **Analisis Error**: Slider kalibrasi sensitivitas kelas negatif ($\tau$), filter status prediksi (`SALAH` / `BENAR` / `Semua`), pengurutan berdasarkan *confidence* atau *loss*, dan ekspor CSV prediksi.
- **Coba Prediksi**: Pengujian sentimen ulasan secara *real-time* lengkap dengan 4 tombol contoh kelas (`Positif`, `Netral`, `Negatif`, `Others`), visualisasi probabilitas tiap kelas, dan grafik kata paling berpengaruh.
- **Impor Data**: Mendukung unggah satu atau beberapa file sekaligus (`.csv`, `.xlsx`, `.xls`, `.json`) dengan deteksi *delimiter* otomatis (termasuk CSV 1 kolom), *fallback encoding* (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`), dan indikator progres.
- **4 Pilihan Tema (Terang & Gelap)**: `Eduplex Terang`, `Eduplex Gelap`, `Sarana Farm Hijau`, dan `Midnight Farm Gelap` yang dapat diganti langsung dari sidebar.

### Dataset
- **Sumber / Bentuk Data**: Ulasan produk sarana farm (`Dataset.csv`, 1 kolom `Ulasan`, **68.899 baris** non-kosong).
- **Tahap Preprocessing**:
  1. Pembersihan spasi berlebih, normalisasi kata tidak baku/slang (`SLANG_MAP`, mis. `yg` → `yang`, `tdk`/`gak`/`nggak` → `tidak`, `bgs`/`bgus` → `bagus`, `udh`/`sdh` → `sudah`).
  2. Penyaringan ulasan kosong atau terlalu pendek (`len(norm) < 2`).
  3. Deduplikasi teks ternormalisasi dan resolusi konflik label menggunakan voting terbanyak (*majority vote*).
  4. Pembagian data stratifikasi: **70% Train**, **15% Validation**, **15% Test** (`SEED = 42`).
  5. Penyeimbangan data latih: *Minority Oversampling* (`MINORITY_TARGET_RATIO = 0.50`, maks. 3× variasi aman per ulasan) dan bobot kelas teredam (`power = 0.50`, *clip* maks. `4.0`).

---

## 2. Installation Steps

### Prasyarat
- **Python 3.10+** (untuk aplikasi dashboard **Streamlit**)
- **Git**
- *(Opsional)* **Node.js 18+** & **npm** (jika ingin menjalankan versi **React + Vite**)

### A. Menjalankan Dashboard Streamlit (Rekomendasi)
1. **Clone repository**
   ```bash
   git clone https://github.com/<USERNAME>/<NAMA-REPOSITORY>.git
   cd <NAMA-REPOSITORY>
   ```
2. **Buat dan aktifkan virtual environment (opsional namun disarankan)**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
3. **Instal dependensi Python**
   ```bash
   pip install -r streamlit_app/requirements.txt
   ```
4. **Jalankan aplikasi Streamlit**
   ```bash
   streamlit run streamlit_app/app.py
   ```
5. Buka browser ke alamat yang muncul di terminal (biasanya `http://localhost:8501`).

### B. Deploy ke Streamlit Community Cloud (Gratis)
1. Push seluruh repository ini ke GitHub.
2. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **Create app** / **New app**.
4. Atur:
   - **Repository**: `<USERNAME>/<NAMA-REPOSITORY>`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app/app.py`
5. Klik **Deploy** dan tunggu proses instalasi selesai hingga URL publik aktif.

*(Catatan: File `streamlit_app/.streamlit/config.toml` hanya dibaca otomatis oleh Streamlit Cloud bila berada di root repository `.streamlit/config.toml`. Pengaturan tema warna terang/gelap tetap berjalan penuh melalui pemilih tema di dalam `streamlit_app/app.py`.)*

### C. Menjalankan Versi React + Vite (Opsional)
```bash
npm install
npm run dev
```
Aplikasi akan berjalan pada `http://localhost:3000`. Untuk build produksi:
```bash
npm run build
```

---

## 3. Model Description

Proyek ini membandingkan dua pendekatan klasifikasi teks 4 kelas (`negative`, `neutral`, `positive`, `others`) yang dilatih dengan **Focal Loss** berbobot ($\gamma = 1.5$) agar model lebih fokus mempelajari ulasan yang sulit dan kelas minoritas (terutama `negative` dan `others`).

### Model 1 — Bidirectional GRU (BiGRU)
Arsitektur jaringan saraf berulang (*recurrent neural network*) dua arah berbasis PyTorch yang membaca urutan kata dari kiri-ke-kanan dan kanan-ke-kiri, lalu menggabungkan representasi tersembunyi (*concatenated hidden state*) dari kedua arah sebelum lapisan klasifikasi linear.

| Komponen / Hiperparameter | Nilai |
| --- | --- |
| Arsitektur | `nn.Embedding` → `nn.GRU` (2 layer, bidirectional) → `Dropout` → `nn.Linear` |
| `embed_dim` | `128` |
| `hidden_dim` | `128` (output bi-directional `256`) |
| `dropout` | `0.3` |
| `MAX_LEN_GRU` | `80` token |
| `BATCH_SIZE_GRU` | `64` |
| `EPOCHS_GRU` | `6` |
| Optimizer | `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) |
| Loss Function | Weighted Focal Loss (`gamma = 1.5`) |
| Pemilihan Checkpoint | `val_macro_f1` terbaik |

### Model 2 — DistilBERT (`distilbert-base-multilingual-cased`)
Versi terdistilasi dari BERT multibahasa berbasis *transformer* yang mempertahankan konteks semantik lintas bahasa (termasuk bahasa Indonesia) dengan jumlah parameter lebih ringan dan waktu pelatihan lebih cepat.

| Komponen / Hiperparameter | Nilai |
| --- | --- |
| Pretrained Checkpoint | `distilbert-base-multilingual-cased` |
| Jumlah Kelas | `4` (`negative`, `neutral`, `positive`, `others`) |
| `MAX_LEN_BERT` | `128` token |
| `BATCH_SIZE_BERT` | `32` |
| `EPOCHS_BERT` | `3` |
| Optimizer | `AdamW` (`lr = 2e-5`, `weight_decay = 0.01`) |
| Scheduler | Linear schedule dengan warmup `10%` |
| Mixed Precision | `torch.amp` (CUDA) |
| Loss Function | Weighted Focal Loss (`gamma = 1.5`) |
| Pemilihan Checkpoint | `val_macro_f1` terbaik |

### Kalibrasi Threshold Negatif ($\tau$)
Untuk meningkatkan *recall* pada ulasan keluhan pelanggan (kelas `negative`), prediksi probabilitas DistilBERT dapat dikalibrasi menggunakan ambang $\tau$ (default `0.50`):

$$\hat{y} = \begin{cases} \text{negative}, & \text{jika } P(\text{negative}) \ge \tau \\ \arg\max_c P(c), & \text{lainnya} \end{cases}$$

### Analisis Karakteristik Performa
- **BiGRU** unggul dalam efisiensi komputasi dan ringan untuk inferensi tanpa GPU, namun representasi kata berbasis kamus lokalnya terbatas dalam menangkap konteks panjang, sinonim, dan variasi salah ketik bahasa Indonesia.
- **DistilBERT** memanfaatkan *self-attention* dan tokenisasi subword multibahasa sehingga lebih tahan terhadap variasi ejaan/slang serta lebih akurat membedakan nuansa sentimen **netral** vs **negatif** maupun **positif** vs **others**.

---

## 4. Results and Analysis

> **Catatan Transparansi Data:** Angka metrik, *Confusion Matrix*, dan kurva *validation loss* di bawah ini dihitung dari **34 data uji contoh bawaan dashboard** (cuplikan ulasan nyata produk sarana farm) yang ditampilkan sebelum artefak hasil evaluasi Google Colab diunggah. Setelah pelatihan di Colab selesai, unggah file `test_predictions_distilbert.csv`, `model_comparison.csv`, dan `model_agreement.csv` pada menu **Impor Data** untuk melihat hasil evaluasi penuh, lalu perbarui tabel di bagian ini sesuai hasil eksperimen Anda.

### Tabel Perbandingan Model (Pratinjau Data Uji Contoh, $N = 34$, $\tau = 0.50$)

| Model | Test Samples | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BiGRU (2-layer)** | 34 | 58.82% | 0.6667 | 0.5750 | 0.5828 | 0.5810 |
| **DistilBERT** | 34 | **82.35%** | **0.8674** | **0.8104** | **0.8174** | **0.8241** |
| **Selisih (DistilBERT − BiGRU)** | — | **+23.53%** | **+0.2007** | **+0.2354** | **+0.2346** | **+0.2431** |

### Visualisasi Perbandingan Skor
```text
Akurasi       BiGRU      ████████████░░░░░░░░  58.8%
              DistilBERT ████████████████░░░░  82.4%

Precision     BiGRU      █████████████░░░░░░░  66.7%
              DistilBERT █████████████████░░░  86.7%

Recall        BiGRU      ████████████░░░░░░░░  57.5%
              DistilBERT ████████████████░░░░  81.0%

F1 Macro      BiGRU      ████████████░░░░░░░░  58.3%
              DistilBERT ████████████████░░░░  81.7%

F1 Weighted   BiGRU      ████████████░░░░░░░░  58.1%
              DistilBERT ████████████████░░░░  82.4%
```

### Evaluasi Per Kelas (Pratinjau Data Uji Contoh)

| Kelas | Support | BiGRU Precision | BiGRU Recall | BiGRU F1 | DistilBERT Precision | DistilBERT Recall | DistilBERT F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `negative` | 10 | 0.6667 | 0.4000 | 0.5000 | **1.0000** | **0.7000** | **0.8235** |
| `neutral` | 8 | 0.4000 | 0.5000 | 0.4444 | **0.6364** | **0.8750** | **0.7368** |
| `positive` | 10 | 0.6000 | 0.9000 | 0.7200 | **0.8333** | **1.0000** | **0.9091** |
| `others` | 6 | 1.0000 | 0.5000 | 0.6667 | **1.0000** | **0.6667** | **0.8000** |

### Confusion Matrix (Baris = Aktual, Kolom = Prediksi)

**BiGRU**

| Aktual \ Prediksi | Negatif | Netral | Positif | Others |
| --- | ---: | ---: | ---: | ---: |
| **Negatif** | 4 | 4 | 2 | 0 |
| **Netral** | 1 | 4 | 3 | 0 |
| **Positif** | 1 | 0 | 9 | 0 |
| **Others** | 0 | 2 | 1 | 3 |

**DistilBERT**

| Aktual \ Prediksi | Negatif | Netral | Positif | Others |
| --- | ---: | ---: | ---: | ---: |
| **Negatif** | 7 | 3 | 0 | 0 |
| **Netral** | 0 | 7 | 1 | 0 |
| **Positif** | 0 | 0 | 10 | 0 |
| **Others** | 0 | 1 | 1 | 4 |

### Ringkasan Kesepakatan Model (*Model Agreement*)
- **Tingkat kesepakatan**: `73.53%`
- **Keduanya benar**: `20` sampel
- **Hanya DistilBERT benar**: `8` sampel
- **Hanya BiGRU benar**: `0` sampel
- **Keduanya salah**: `6` sampel

### Temuan & Analisis Singkat
1. **Keunggulan DistilBERT**: DistilBERT mengungguli BiGRU di seluruh metrik utama (terutama pada kelas `negative` dan `neutral`), sejalan dengan kemampuan representasi kontekstual dan subword tokenization untuk menangani bahasa Indonesia non-baku.
2. **Pola Kesalahan Umum**: Kesalahan tersisa terutama terjadi pada ulasan bernada halus atau ambigu (mis. keluhan ringan yang diawali kata netral/positif seperti *"agak kuning"*, *"kurang tebal"*, atau *"lambat pertumbuhannya"*).
3. **Peran Kalibrasi $\tau$**: Menurunkan ambang batas $\tau$ di menu **Analisis Error** membantu menangkap lebih banyak ulasan negatif yang sebelumnya condong ke kelas `neutral`.
4. **Saran Pengembangan**: Penambahan data berlabel manusia (*human annotation*), *back-translation* atau augmentasi kontekstual untuk kelas minoritas, serta pengujian model IndoBERT (`indobenchmark/indobert-base-p1`).

---

## 5. Live Demo Link

- **Streamlit Cloud (Produksi)**: `https://<NAMA-APP-ANDA>.streamlit.app` *(ganti dengan URL hasil deploy Anda di [share.streamlit.io](https://share.streamlit.io))*
- **Pratinjau Web App (React + Vite)**: [https://ais-pre-dlurrvo73mnle5bfmj72z7-182467380197.asia-southeast1.run.app](https://ais-pre-dlurrvo73mnle5bfmj72z7-182467380197.asia-southeast1.run.app)

---

## Struktur Repository

```text
.
├── streamlit_app/
│   ├── app.py                   # Aplikasi utama Streamlit (4 tema, 5 halaman, CSV importer)
│   ├── requirements.txt         # Dependensi Python untuk Streamlit
│   ├── .streamlit/
│   │   └── config.toml          # Konfigurasi tema dasar & batas upload (200 MB)
│   └── README.md                # Panduan ringkas deploy Streamlit Cloud
├── src/                         # Aplikasi dashboard versi React + Vite + TypeScript
│   ├── App.tsx
│   ├── components/
│   └── lib/
├── public/assets/aistudio/
│   ├── Dataset_976595be.csv     # Contoh dataset ulasan produk sarana farm (68.899 baris)
│   └── google_colab_v_2_76a667dd.py  # Skrip pelatihan BiGRU & DistilBERT (Google Colab)
├── index.html
├── package.json
├── vite.config.ts
└── README.md
```

## Berkas Artefak yang Didukung Menu **Impor Data**
Unggah salah satu atau beberapa berkas berikut dari Google Colab di halaman **Impor Data**:
- `Dataset.csv` (atau `.xlsx`/`.xls`) — Dataset ulasan mentah untuk memperbarui halaman **Distribusi Data**.
- `test_predictions_distilbert.csv` — Wajib memiliki kolom label aktual & prediksi (`true_label` & `pred_label` atau alias `y_true`/`y_pred`). Sertakan kolom `gru_pred` agar *Confusion Matrix* BiGRU ikut diperbarui, serta `prob_negative`, `prob_neutral`, `prob_positive`, `prob_others` untuk mengaktifkan kalibrasi $\tau$.
- `model_comparison.csv` — Tabel ringkasan skor evaluasi BiGRU & DistilBERT.
- `model_agreement.csv` — Ringkasan tingkat kesepakatan kedua model.
- `inference_config.json` — Konfigurasi ambang batas negatif (`neg_threshold`).
