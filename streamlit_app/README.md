# Deploy ke Streamlit Community Cloud

Folder `streamlit_app/` berisi versi Python/Streamlit lengkap dari dashboard **Analisis Sentimen Ulasan Produk Sarana Farm Menggunakan GRU dan DistilBERT** dengan tema Eduplex.

## Isi Folder
- `app.py` — Aplikasi utama Streamlit (Ringkasan, Distribusi Data, Analisis Error, Coba Prediksi, Impor Data).
- `requirements.txt` — Daftar library Python yang dibutuhkan.
- `.streamlit/config.toml` — Tema warna & batas upload berkas (200 MB).

## Langkah Deploy (Gratis)
1. Buat repository baru di **GitHub** (misal: `sarana-farm-sentiment-dashboard`).
2. Upload semua isi folder `streamlit_app/` ke root repository tersebut:
   - `app.py`
   - `requirements.txt`
   - `.streamlit/config.toml`
3. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
4. Klik **Create app** / **New app**.
5. Pilih repository, branch `main`, dan **Main file path**: `app.py`.
6. Klik **Deploy** dan tunggu beberapa menit hingga link publik aktif.

## Jalankan Secara Lokal (Opsional)
```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```
