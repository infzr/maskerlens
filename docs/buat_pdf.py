"""Membuat Dokumentasi_Teknis_MaskerLens.pdf. Ubah NAMA, NIM, MATA_KULIAH lalu jalankan:
    python docs/buat_pdf.py        (dari folder proyek; butuh: pip install reportlab)"""
import json
import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, Preformatted)
from PIL import Image as PILImage

NAMA = "............................"
NIM = "............................"
MATA_KULIAH = "............................"
JUDUL = "Analisis Sentimen Ulasan Pengguna terhadap Produk Masker Kesehatan Menggunakan Algoritma Naive Bayes"

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(os.path.join(BASE, "model", "metrics.json"), encoding="utf-8"))
OUT = os.path.join(BASE, "docs", "Dokumentasi_Teknis_MaskerLens.pdf")
IMG = lambda n: os.path.join(BASE, "docs", "gambar", n)

NAVY, TEAL, GREY = colors.HexColor("#102a43"), colors.HexColor("#1d6a86"), colors.HexColor("#5b6b7a")
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, textColor=NAVY, spaceBefore=6, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, textColor=TEAL, spaceBefore=10, spaceAfter=4)
cap = ParagraphStyle("c", parent=body, fontSize=9, textColor=GREY, alignment=0, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=12, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
code = ParagraphStyle("code", fontName="Courier", fontSize=8.5, leading=11, backColor=colors.HexColor("#f1f4f7"), borderPadding=6, spaceAfter=10)


def P(t, s=body): return Paragraph(t, s)
def bullets(items): return [P("&bull; " + i, ParagraphStyle("li", parent=body, leftIndent=14, firstLineIndent=-10, spaceAfter=3)) for i in items]


def tabel(rows, widths, header=True):
    data = [[P(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d3dc")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef4")))
    t.setStyle(TableStyle(st))
    return t


def gambar(nama, lebar_cm, keterangan):
    w, h = PILImage.open(IMG(nama)).size
    lebar = lebar_cm * cm
    return KeepTogether([Image(IMG(nama), width=lebar, height=lebar * h / w), P(keterangan, cap)])


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(GREY)
    c.drawString(2 * cm, 1.2 * cm, "Dokumentasi Teknis MaskerLens - Analisis Sentimen Ulasan Masker")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Halaman {d.page}"); c.restoreState()


pc = lambda x: f"{x * 100:.1f}".replace(".", ",") + "%"
f2 = lambda x: f"{x:.2f}".replace(".", ",")
neg, pos = M["per_class"]["Negatif"], M["per_class"]["Positif"]
cm_ = M["confusion"]
s = []

# ---------- Sampul ----------
s += [Spacer(1, 4 * cm), P("DOKUMENTASI TEKNIS", ParagraphStyle("k", parent=h2, fontSize=11)),
      P(JUDUL, ParagraphStyle("t", parent=h1, fontSize=22, leading=28, spaceAfter=18)),
      P("Deployment model machine learning sebagai website (Flask)", ParagraphStyle("st", parent=body, fontSize=13, textColor=GREY)),
      Spacer(1, 3 * cm),
      tabel([["Nama", NAMA], ["NIM", NIM], ["Mata kuliah", MATA_KULIAH], ["Platform", "Website - Flask + Gunicorn (Render)"],
             ["Algoritma", "Naive Bayes (ComplementNB)"]], [4 * cm, 12 * cm], header=False),
      PageBreak()]

# ---------- 1 ----------
s += [P("1. Ringkasan proyek", h1),
      P("Proyek ini mengklasifikasikan ulasan pembeli produk masker kesehatan di Tokopedia menjadi sentimen <b>positif</b> atau <b>negatif</b> "
        "dengan algoritma Naive Bayes, lalu menyajikannya sebagai website agar bisa dipakai pengguna tanpa menjalankan kode. "
        "Dokumen ini membahas empat hal yang diminta pada instruksi UAS: platform yang dipilih, proses integrasi model, cara kerja antarmuka, "
        "serta hasil pengujian dan debugging."),
      P("Model dilatih dari dataset <font face='Courier'>tokped_text.xlsx</font> (ulasan asli Tokopedia). Rating 1-2 diberi label negatif, rating 4-5 positif, "
        f"dan rating 3 dikeluarkan karena ambigu. Setelah pembersihan tersisa <b>{M['n_total']}</b> ulasan: {M['class_counts']['Positif']} positif dan "
        f"{M['class_counts']['Negatif']} negatif. Data dibagi 80:20 secara stratified (random_state 42): {M['n_train']} untuk latih dan {M['n_test']} untuk uji.")]

# ---------- 2 ----------
s += [P("2. Penjelasan platform yang dipilih", h1),
      P("Platform deployment yang dipilih adalah <b>website</b> dengan framework <b>Flask</b> (Python). Alasannya:"),
      *bullets(["Modelnya dibuat dengan scikit-learn (Python), sehingga model bisa dimuat langsung di server tanpa konversi format atau bahasa lain.",
                "Flask ringan dan cukup untuk satu halaman dengan beberapa endpoint JSON.",
                "Website bisa diakses dari browser mana pun, termasuk ponsel, tanpa instalasi.",
                "Deployment mudah: aplikasi dijalankan oleh Gunicorn dan dapat di-host di Render memakai <font face='Courier'>render.yaml</font> dan <font face='Courier'>Procfile</font>."]),
      P("Dibanding Streamlit (yang diperbolehkan hanya untuk kasus sederhana), Flask memberi kendali penuh atas antarmuka dan API, sehingga fitur seperti analisis massal, "
        "koreksi pengguna, dan riwayat bisa dibuat sesuai kebutuhan.", body),
      P("Arsitektur", h2),
      tabel([["Lapisan", "Berkas", "Peran"],
             ["Antarmuka", "templates/index.html, static/app.js, static/style.css", "Form input, tampilan hasil, unggah file, riwayat (localStorage)"],
             ["Server / API", "app.py (Flask)", "Endpoint /, /api/predict, /api/batch, /api/feedback, /api/health"],
             ["Preprocessing", "preprocess.py", "Huruf kecil, buang simbol, normalisasi negasi (dipakai saat training dan prediksi)"],
             ["Model", "model/nb_sentimen.joblib, train.py", "Pipeline TF-IDF + ComplementNB; dilatih oleh train.py"],
             ["Deployment", "Procfile, render.yaml, requirements.txt", "gunicorn app:app; versi library dikunci"]],
            [3 * cm, 6.2 * cm, 6.8 * cm]),
      Spacer(1, 6)]

# ---------- 3 ----------
s += [PageBreak(), P("3. Proses integrasi model dengan platform", h1),
      P("Model dan persiapannya", h2),
      *bullets(["<b>Preprocessing</b>: huruf kecil, simbol dibuang, singkatan negasi (gak, ga, nggak, tdk, gk, kaga, enggak) dinormalisasi menjadi 'tidak'. "
                "Kata negasi sengaja <b>tidak</b> dibuang karena membalik makna ('tidak bau' berbeda dari 'bau').",
                "<b>Fitur</b>: gabungan TF-IDF kata (unigram dan bigram) dan TF-IDF karakter (2-5 gram, bobot 0,15).",
                "<b>Algoritma</b>: ComplementNB (alpha 0,3), varian Naive Bayes yang lebih stabil pada data tidak seimbang.",
                "<b>Penambahan contoh</b>: 218 kalimat keluhan dan pujian (115 negatif, 103 positif) yang ditulis manual ditambahkan <b>hanya ke data latih</b>; data uji tetap ulasan asli."]),
      P("Hasil evaluasi pada data uji", h2),
      tabel([["Kelas", "Precision", "Recall", "F1-score", "Jumlah uji"],
             ["Negatif", f2(neg["precision"]), f2(neg["recall"]), f2(neg["f1-score"]), int(neg["support"])],
             ["Positif", f2(pos["precision"]), f2(pos["recall"]), f2(pos["f1-score"]), int(pos["support"])]],
            [4 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]),
      Spacer(1, 6),
      P(f"Akurasi <b>{pc(M['accuracy'])}</b> dan F1 macro <b>{f2(M['f1_macro_test'])}</b> pada {M['n_test']} ulasan uji. "
        f"Confusion matrix (baris = aktual, kolom = prediksi): negatif benar {cm_[0][0]}, negatif salah ditebak positif {cm_[0][1]}, "
        f"positif salah ditebak negatif {cm_[1][0]}, positif benar {cm_[1][1]}."),
      P("Cara model dihubungkan ke aplikasi", h2),
      P("Model disimpan dengan joblib dan dimuat <b>sekali</b> saat server menyala (<font face='Courier'>joblib.load</font> di app.py). "
        "Alurnya untuk setiap permintaan prediksi:"),
      Preformatted("Browser --POST /api/predict {text}--> Flask\n"
                   "  1. validasi: tidak kosong, maksimal 2.000 karakter\n"
                   "  2. preprocess(text) -> bila kosong setelah dibersihkan: error 400\n"
                   "  3. model.predict_proba([text]) -> [P(Negatif), P(Positif)]\n"
                   "  4. kata berpengaruh = selisih log-probabilitas Positif-Negatif tiap kata\n"
                   "Flask --JSON {label, p_pos, p_neg, confidence, needs_review, clean, words}--> Browser", code),
      P("Endpoint API", h2),
      tabel([["Endpoint", "Metode", "Fungsi"],
             ["/", "GET", "Halaman utama beserta metrik model"],
             ["/api/predict", "POST", "Prediksi satu ulasan; mengembalikan label, probabilitas, tingkat keyakinan, dan kata berpengaruh"],
             ["/api/batch", "POST", "Prediksi banyak ulasan dari CSV/XLSX (kolom Ulasan, maks. 1.000 baris, 5 MB)"],
             ["/api/feedback", "POST", "Menyimpan koreksi label dari pengguna ke model/feedback.csv"],
             ["/api/health", "GET", "Pemeriksaan status server dan model"]],
            [3.2 * cm, 2 * cm, 10.8 * cm]),
      Spacer(1, 6),
      P("Output model diterima dan ditampilkan dengan benar: label dan probabilitas muncul pada kartu hasil, dan keluaran yang sama (JSON) dapat dipakai oleh klien lain.")]

# ---------- 4 ----------
s += [PageBreak(), P("4. Cara kerja antarmuka pengguna", h1),
      P("Antarmuka dirancang agar pengguna bisa langsung menganalisis ulasan tanpa membaca petunjuk."),
      gambar("01_beranda.png", 15.5, "Gambar 1. Beranda: kotak input ulasan, tombol contoh, dan tombol Analisis (atau Ctrl+Enter)."),
      P("Langkah penggunaan", h2),
      *bullets(["<b>Masukkan ulasan</b> pada kotak teks (maksimal 2.000 karakter; penghitung karakter tampil di bawahnya), lalu tekan <i>Analisis ulasan</i>.",
                "<b>Baca hasil</b>: kartu menampilkan sentimen, keyakinan model, dan distribusi probabilitas. Keyakinan di bawah 70% ditandai 'perlu dicek'.",
                "<b>Lihat kata berpengaruh</b>: kata atau frasa berwarna merah condong negatif, hijau condong positif. Teks yang diproses model ditampilkan di bawahnya.",
                "<b>Koreksi</b> bila hasil keliru lewat tombol 'Koreksi: Positif/Negatif'; contohnya disimpan untuk training berikutnya."]),
      gambar("02_hasil_negatif.png", 15.5, "Gambar 2. Hasil untuk ulasan negatif: keyakinan 97% dan kata berpengaruh berwarna merah."),
      gambar("03_hasil_positif.png", 15.5, "Gambar 3. Hasil untuk ulasan positif. Kata negasi ('tidak bau', 'tidak panas') ditangani dengan benar."),
      P("Analisis massal, riwayat, dan performa model", h2),
      P("Pengguna dapat mengunggah CSV atau Excel dengan kolom <b>Ulasan</b>. Aplikasi menampilkan ringkasan jumlah positif, negatif, dan perlu dicek, "
        "tabel per ulasan, serta tombol unduh hasil dalam CSV. Pemisah koma atau titik-koma dan encoding UTF-8 atau Latin-1 dikenali otomatis. "
        "Riwayat analisis disimpan di browser pengguna (localStorage) dan tidak dikirim ke server."),
      gambar("04_analisis_massal.png", 15.5, "Gambar 4. Analisis massal dari file contoh: 5 ulasan, 2 positif dan 3 negatif."),
      gambar("05_performa_model.png", 15.5, "Gambar 5. Halaman transparansi model: metrik, confusion matrix, dan kata pembeda kelas."),
      gambar("06_tampilan_ponsel.png", 6.5, "Gambar 6. Tampilan pada layar ponsel (lebar 390 px).")]

# ---------- 5 ----------
s += [PageBreak(), P("5. Hasil pengujian dan debugging", h1),
      P("5.1 Pengujian otomatis", h2),
      P("Ada 35 tes otomatis (<font face='Courier'>python -m unittest discover -s tests -v</font>). <b>Semua lolos</b>; keluaran lengkap ada di "
        "<font face='Courier'>docs/hasil_pengujian.txt</font>."),
      tabel([["Kelompok tes", "Jumlah", "Yang diperiksa"],
             ["Preprocessing", "4", "Huruf kecil dan simbol, normalisasi negasi, negasi tidak dibuang, input kosong atau simbol"],
             ["Halaman dan API prediksi", "11", "Halaman utama, metrik tampil, health, ulasan positif dan negatif, negasi, format JSON, probabilitas berjumlah 1, input kosong, hanya simbol, terlalu panjang, bukan JSON"],
             ["Unggah file", "11", "CSV koma, titik-koma, UTF-8 BOM, Latin-1, XLSX, nama kolom huruf besar, kolom tidak ada, format salah, tanpa file, batas 1.000 baris, batas 5 MB"],
             ["Koreksi pengguna", "4", "Simpan, duplikat tidak disimpan dua kali, label tidak valid, teks kosong"],
             ["Kualitas model", "5", "Akurasi minimum 85%, F1 macro minimum 0,75, latih+uji = total data, confusion matrix konsisten, dua kelas"]],
            [3.8 * cm, 1.6 * cm, 10.6 * cm]),
      P("5.2 Pengujian manual antarmuka", h2),
      P("Antarmuka diuji di browser Chromium (layar desktop 1280 px dan ponsel 390 px): mengetik ulasan lalu menekan Analisis, mengunggah file contoh, "
        "dan membuka halaman performa model. Hasilnya sesuai harapan dan tidak ada galat JavaScript pada konsol browser."),
      P("5.3 Masalah yang ditemukan dan diperbaiki", h2),
      tabel([["No", "Masalah", "Penyebab", "Perbaikan dan bukti"],
             ["1", "CSV hasil Excel Indonesia (pemisah titik-koma, lebih dari satu kolom) ditolak: 'Kolom Ulasan tidak ditemukan'", "pd.read_csv memakai pemisah koma", "Pemisah dideteksi dari baris judul. Tes: test_csv_titik_koma_hasil_excel_indonesia"],
             ["2", "CSV berencoding Latin-1 gagal dibaca", "Hanya UTF-8 yang dicoba", "Mencoba UTF-8 lalu Latin-1. Tes: test_csv_latin1"],
             ["3", "Singkatan 'kaga' tidak dinormalisasi", "Kunci kamus tertulis ' kaga' (ada spasi di depan)", "Spasi dihapus. Tes: test_normalisasi_negasi"],
             ["4", "Koreksi yang sama bisa tersimpan berulang dan file tidak dibatasi", "Tidak ada pemeriksaan", "Duplikat dilewati, batas 5.000 baris. Tes: test_koreksi_duplikat..."],
             ["5", "Pengaturan JSON_AS_ASCII tidak berpengaruh", "Flask 3 memakai app.json.ensure_ascii", "Diganti ke app.json.ensure_ascii = False"],
             ["6", "Regresi saat memperbaiki no. 1: file satu kolom gagal terbaca", "Deteksi pemisah otomatis salah memilih tanda baca di dalam teks", "Terdeteksi oleh test_batas_1000_baris dan test_csv_latin1; diganti deteksi dari baris judul, lalu semua tes lolos"],
             ["7", "Versi library tidak dikunci, risiko model gagal dimuat di server", "requirements.txt hanya berisi nama paket", "Versi dikunci sesuai lingkungan training (scikit-learn 1.9.1, dll.)"]],
            [1.0 * cm, 4.9 * cm, 4.1 * cm, 6.0 * cm]),
      P("5.4 Keterbatasan", h2),
      *bullets([f"Data uji kecil ({M['n_test']} ulasan, hanya {int(neg['support'])} negatif), sehingga metrik kelas negatif masih tidak pasti. Akurasi {pc(M['accuracy'])} tidak boleh dianggap jaminan untuk semua ulasan.",
                "Label berasal dari rating, yang kadang bertentangan dengan isi teks (misalnya rating tinggi dengan keluhan).",
                "Sebanyak 218 contoh tambahan ditulis manual dan membantu variasi frasa, tetapi tidak menggantikan ulasan nyata yang dilabeli manusia. "
                "Prediksi untuk kalimat yang mirip contoh tersebut tidak bisa dipakai sebagai bukti kualitas model.",
                "Hanya dua kelas; ulasan netral (rating 3) tidak dikenali.",
                "Koreksi disimpan di file lokal; pada Render paket gratis file ini hilang ketika instance dibuat ulang.",
                "Konfigurasi deployment (render.yaml, Procfile) sudah disiapkan, tetapi ketersediaan URL publik bergantung pada akun Render pemilik proyek."])]

# ---------- Lampiran ----------
s += [P("Lampiran: cara menjalankan", h1),
      Preformatted("python -m pip install -r requirements.txt\n"
                   "python train.py          # opsional: melatih ulang model\n"
                   "python app.py            # buka http://127.0.0.1:5000\n"
                   "python -m unittest discover -s tests -v   # menjalankan 35 tes", code)]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Dokumentasi Teknis MaskerLens", author=NAMA)
doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("OK:", OUT)
