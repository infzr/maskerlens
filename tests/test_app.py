"""Pengujian MaskerLens (unit, API, dan model).
Jalankan dari folder proyek:  python -m unittest discover -s tests -v
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app as app_module          # noqa: E402
from preprocess import preprocess  # noqa: E402


def upload(client, nama, data):
    return client.post("/api/batch", data={"file": (io.BytesIO(data), nama)},
                       content_type="multipart/form-data")


class TestPreprocess(unittest.TestCase):
    def test_huruf_kecil_dan_tanda_baca(self):
        self.assertEqual(preprocess("Masker BAGUS!!!"), "masker bagus")

    def test_normalisasi_negasi(self):
        for k in ("gak", "ga", "nggak", "ngga", "enggak", "tdk", "gk", "kaga"):
            self.assertEqual(preprocess(f"{k} bagus"), "tidak bagus", k)

    def test_kata_negasi_tidak_dibuang(self):
        self.assertIn("tidak", preprocess("masker tidak bau").split())

    def test_input_kosong_atau_simbol(self):
        self.assertEqual(preprocess(""), "")
        self.assertEqual(preprocess("!!! ???"), "")
        self.assertEqual(preprocess(None), "")


class TestHalamanDanAPI(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()

    def test_homepage(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("MaskerLens".encode(), r.data)

    def test_halaman_memuat_metrik_model(self):
        self.assertIn(b"Confusion matrix", self.client.get("/").data)

    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["status"], "ok")
        self.assertTrue(r.json["model_loaded"])

    def test_ulasan_negatif(self):
        r = self.client.post("/api/predict", json={"text": "maskernya jelek dan bau menyengat, kecewa"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["label"], "Negatif")

    def test_ulasan_positif(self):
        r = self.client.post("/api/predict", json={"text": "Barang bagus, pengiriman cepat, sesuai deskripsi"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["label"], "Positif")

    def test_negasi_membalik_sentimen(self):
        r = self.client.post("/api/predict", json={"text": "masker tidak bau dan nyaman"})
        self.assertEqual(r.json["label"], "Positif")

    def test_format_keluaran_prediksi(self):
        j = self.client.post("/api/predict", json={"text": "masker bagus"}).json
        for key in ("label", "p_pos", "p_neg", "confidence", "needs_review", "clean", "words", "confidence_level"):
            self.assertIn(key, j)
        self.assertAlmostEqual(j["p_pos"] + j["p_neg"], 1.0, places=2)
        self.assertIn(j["label"], ("Positif", "Negatif"))

    def test_ulasan_kosong_ditolak(self):
        self.assertEqual(self.client.post("/api/predict", json={"text": ""}).status_code, 400)

    def test_ulasan_hanya_simbol_ditolak(self):
        self.assertEqual(self.client.post("/api/predict", json={"text": "!!! ???"}).status_code, 400)

    def test_ulasan_terlalu_panjang_ditolak(self):
        self.assertEqual(self.client.post("/api/predict", json={"text": "a" * 2001}).status_code, 400)

    def test_body_bukan_json(self):
        self.assertEqual(self.client.post("/api/predict", data="bukan json").status_code, 400)


class TestUnggahFile(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        self.df = pd.DataFrame({"No": [1, 2, 3, 4],
                                "Ulasan": ["bagus sekali, puas", "jelek dan bau", "", "!!!"]})

    def _cek_ringkasan(self, r):
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        j = r.json
        self.assertEqual((j["n_pos"], j["n_neg"], j["n_review"]), (1, 1, 2))
        self.assertEqual(len(j["rows"]), 4)

    def test_csv_koma(self):
        self._cek_ringkasan(upload(self.client, "a.csv", self.df.to_csv(index=False).encode()))

    def test_csv_titik_koma_hasil_excel_indonesia(self):
        self._cek_ringkasan(upload(self.client, "a.csv", self.df.to_csv(index=False, sep=";").encode()))

    def test_csv_utf8_bom(self):
        self._cek_ringkasan(upload(self.client, "a.csv", self.df.to_csv(index=False).encode("utf-8-sig")))

    def test_csv_latin1(self):
        data = "Ulasan\nbagus sekali, puas\njelek dan bau\n\n!!!\n".encode("latin-1")
        r = upload(self.client, "a.csv", data)
        self.assertEqual(r.status_code, 200)

    def test_xlsx(self):
        buf = io.BytesIO()
        self.df.to_excel(buf, index=False)
        self._cek_ringkasan(upload(self.client, "a.xlsx", buf.getvalue()))

    def test_nama_kolom_tidak_peka_huruf_besar(self):
        d = self.df.rename(columns={"Ulasan": "ULASAN"})
        self._cek_ringkasan(upload(self.client, "a.csv", d.to_csv(index=False).encode()))

    def test_kolom_ulasan_tidak_ada(self):
        r = upload(self.client, "a.csv", pd.DataFrame({"x": ["bagus"]}).to_csv(index=False).encode())
        self.assertEqual(r.status_code, 400)
        self.assertIn("Ulasan", r.json["error"])

    def test_format_tidak_didukung(self):
        self.assertEqual(upload(self.client, "a.txt", b"bagus").status_code, 400)

    def test_tanpa_file(self):
        r = self.client.post("/api/batch", data={}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)

    def test_batas_1000_baris(self):
        big = pd.DataFrame({"Ulasan": ["bagus"] * 1200})
        r = upload(self.client, "b.csv", big.to_csv(index=False).encode())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json["rows"]), 1000)
        self.assertTrue(r.json["truncated"])

    def test_file_lebih_dari_5mb_ditolak(self):
        r = upload(self.client, "b.csv", b"Ulasan\n" + b"a" * (5 * 1024 * 1024 + 10))
        self.assertEqual(r.status_code, 413)


class TestKoreksi(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        self._asli = app_module.FEEDBACK_PATH
        self._tmp = tempfile.TemporaryDirectory()
        app_module.FEEDBACK_PATH = os.path.join(self._tmp.name, "feedback.csv")  # jangan mengotori data asli

    def tearDown(self):
        app_module.FEEDBACK_PATH = self._asli
        self._tmp.cleanup()

    def test_simpan_koreksi(self):
        r = self.client.post("/api/feedback", json={"text": "masker oke", "label": "Positif"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(pd.read_csv(app_module.FEEDBACK_PATH)), 1)

    def test_koreksi_duplikat_tidak_disimpan_dua_kali(self):
        for _ in range(2):
            self.client.post("/api/feedback", json={"text": "masker oke", "label": "Positif"})
        self.assertEqual(len(pd.read_csv(app_module.FEEDBACK_PATH)), 1)

    def test_label_tidak_valid(self):
        r = self.client.post("/api/feedback", json={"text": "masker oke", "label": "Netral"})
        self.assertEqual(r.status_code, 400)

    def test_teks_kosong(self):
        r = self.client.post("/api/feedback", json={"text": "", "label": "Positif"})
        self.assertEqual(r.status_code, 400)


class TestModel(unittest.TestCase):
    """Memastikan model yang dikirim memang layak: metrik tersimpan dan kualitas minimum terpenuhi."""
    @classmethod
    def setUpClass(cls):
        cls.m = json.load(open(ROOT / "model" / "metrics.json", encoding="utf-8"))

    def test_akurasi_minimum(self):
        self.assertGreaterEqual(self.m["accuracy"], 0.85)

    def test_f1_macro_minimum(self):
        self.assertGreaterEqual(self.m["f1_macro_test"], 0.75)

    def test_data_uji_tidak_bocor_ke_training(self):
        self.assertEqual(self.m["n_train"] + self.m["n_test"], self.m["n_total"])

    def test_confusion_matrix_konsisten(self):
        total = sum(sum(r) for r in self.m["confusion"])
        self.assertEqual(total, self.m["n_test"])

    def test_model_memprediksi_dua_kelas(self):
        self.assertEqual(sorted(app_module.CLASSES), ["Negatif", "Positif"])


if __name__ == "__main__":
    unittest.main()
