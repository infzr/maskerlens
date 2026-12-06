# MaskerLens Pro — Analisis Sentimen Ulasan Masker

Aplikasi Flask berbahasa Indonesia untuk analisis sentimen ulasan masker.

## Menjalankan (Windows PowerShell)
Pastikan terminal berada di folder yang berisi `app.py` dan `requirements.txt`.
```powershell
python -m pip install -r requirements.txt
python app.py
```
Buka `http://127.0.0.1:5000`. Biarkan terminal tetap terbuka saat aplikasi digunakan.

## Melatih ulang model
Dataset `tokped_text.xlsx` sudah disertakan.
```powershell
python train.py
```
Training membuat ulang `model/nb_sentimen.joblib` dan `model/metrics.json`.
Koreksi dari tombol "Koreksi: Positif/Negatif" disimpan ke `model/feedback.csv`, lalu ikut dimasukkan ke data training ketika `python train.py` dijalankan.

## Fitur
- Prediksi satu ulasan beserta probabilitas dua kelas dan kata yang berpengaruh.
- Penanda keyakinan rendah agar hasil tidak dianggap pasti.
- Unggah CSV/XLSX (kolom `Ulasan`; pemisah koma atau titik-koma dan encoding UTF-8/Latin-1 dikenali otomatis; maksimal 1.000 baris dan 5 MB).
- Unduh hasil analisis sebagai CSV.
- Riwayat analisis lokal di browser (maksimal 20 catatan).
- Koreksi manual untuk mengumpulkan contoh berlabel; koreksi baru dipelajari setelah training ulang.
- Halaman metrik, precision/recall/F1 per kelas dan confusion matrix.

## Catatan metodologi
Label awal berasal dari rating: 1–2 = Negatif, 4–5 = Positif, rating 3 dikeluarkan. Rating dapat bertentangan dengan isi teks, sehingga audit manual sangat disarankan. Contoh augmentasi buatan membantu variasi frasa, tetapi bukan pengganti ulasan nyata yang telah diberi label oleh manusia.
Angka evaluasi adalah hasil satu pembagian data uji stratified dari data asli; jumlah kelas negatif relatif sedikit, sehingga metrik negatif masih memiliki ketidakpastian. Jangan menyebut angka akurasi sebagai jaminan untuk seluruh ulasan.

## Pengujian aplikasi
Dengan dependency sudah terpasang, jalankan dari folder proyek:
```powershell
python -m unittest discover -s tests -v
```
Ada 35 tes otomatis: preprocessing (termasuk negasi), halaman dan API prediksi, unggah file (CSV koma/titik-koma/UTF-8 BOM/Latin-1, XLSX, batas baris dan ukuran), koreksi, serta pemeriksaan kualitas model (akurasi minimum, tidak ada kebocoran data uji, confusion matrix konsisten). Hasil terakhir tersimpan di `docs/hasil_pengujian.txt`. Tes koreksi memakai file sementara sehingga tidak mengotori `model/feedback.csv`.

## Deployment website (Render)
Project sudah disiapkan dengan `render.yaml`, `Procfile`, dan Gunicorn.
1. Buat repository GitHub dan upload isi folder project ini.
2. Masuk ke Render, pilih **New + → Blueprint** atau buat **Web Service** dari repository.
3. Jika membuat Web Service manual: Build Command `pip install -r requirements.txt`; Start Command `gunicorn app:app`.
4. Deploy, tunggu status Live, lalu buka URL yang diberikan Render.
5. Uji URL `/`, `/api/health`, prediksi satu ulasan, dan upload file.
Catatan: deployment memerlukan akun GitHub/Render dan koneksi internet. File feedback lokal pada layanan gratis dapat hilang saat instance dibuat ulang; untuk penggunaan berkelanjutan gunakan database atau penyimpanan persisten.

## Dokumentasi video
Lihat `DOKUMENTASI_VIDEO.md` untuk naskah dan urutan demonstrasi 5–7 menit.
Dokumentasi teknis PDF ada di `docs/Dokumentasi_Teknis_MaskerLens.pdf` (dibuat ulang dengan `python docs/buat_pdf.py`).

## Struktur proyek
```
app.py  train.py  preprocess.py   kode aplikasi, training, preprocessing
model/                            nb_sentimen.joblib, metrics.json
templates/ static/                antarmuka web
tests/test_app.py                 35 tes otomatis
docs/                             PDF, hasil pengujian, screenshot, skrip pembuat PDF
tokped_text.xlsx                  dataset
requirements.txt                  versi library dikunci (sama dengan saat model dilatih)
```
