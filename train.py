"""Latih model sentimen ulasan masker.

Data asli: tokped_text.xlsx. Rating 1-2 = negatif, 4-5 = positif, rating 3
dikeluarkan. Data contoh tambahan yang ditulis manual hanya ditambahkan ke
bagian training (tidak ke data uji), untuk memperkaya variasi keluhan/pujian.
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from preprocess import preprocess

SEED = 42
AUG_NEG = ['masker jelek bau menyengat', 'maskernya jelek dan bau', 'masker bau plastik', 'bau kimia menyengat saat masker dipakai', 'kualitas masker buruk dan tipis', 'masker bolong jahitan tidak rapi', 'masker gampang sobek', 'masker mudah rusak', 'tali masker gampang putus', 'karet masker pendek dan sakit di telinga', 'masker bikin telinga sakit', 'masker pengap dan panas', 'masker tidak nyaman dipakai', 'tidak nyaman dipakai seharian', 'masker terasa panas dan sesak', 'masker terlalu kecil untuk wajah', 'ukuran masker sempit', 'masker tipis sekali tidak sesuai deskripsi', 'barang yang datang tidak sesuai pesanan', 'warna masker salah kirim', 'masker berbeda dari foto produk', 'barang cacat dan mengecewakan', 'produk rusak saat diterima', 'kemasan masker terbuka dan kotor', 'masker berdebu dan tidak higienis', 'pengiriman sangat lama dan barang rusak', 'kecewa kualitas masker jelek', 'masker tidak layak digunakan', 'masker bau tidak enak', 'masker berbau apek', 'masker tidak bisa dipakai karena talinya lepas', 'besi hidung masker keluar dan menusuk', 'masker jahitannya lepas', 'masker terlalu tipis dan menerawang', 'masker tidak menutup hidung dengan baik', 'masker longgar dan mudah melorot', 'masker bikin sesak napas', 'masker panas saat digunakan', 'masker kasar dan bikin iritasi', 'masker kualitas rendah', 'masker palsu tidak sesuai merek', 'jumlah masker kurang dari pesanan', 'isi paket tidak lengkap', 'seller mengirim produk yang salah', 'masker rusak semua', 'masker bau menyengat sekali', 'masker jelek tidak direkomendasikan', 'sangat kecewa masker cepat rusak', 'masker tidak nyaman dan bau', 'masker tidak bagus kualitasnya', 'masker mengecewakan dan tidak sesuai harapan', 'masker bau dan bikin pusing', 'masker terasa apek saat dibuka', 'masker tidak sesuai ukuran', 'masker karetnya copot', 'masker jahitan berantakan', 'masker terlalu kecil dan sempit', 'masker tipis seperti tisu', 'masker tidak bisa menahan debu', 'masker datang dalam keadaan penyok dan kotor', 'masker kemasan rusak', 'masker tidak sesuai iklan', 'masker warna tidak sesuai', 'masker kualitas mengecewakan', 'masker susah bernapas karena terlalu tebal', 'masker bikin wajah gatal', 'masker tali terlalu pendek', 'masker tidak menempel rapat di wajah', 'masker gampang melorot', 'masker bau menyengat ketika dipakai', 'barang kurang dan tidak lengkap', 'barang yang diterima rusak', 'produk tidak original', 'masker sangat buruk', 'masker tidak nyaman dipakai kerja', 'masker tidak layak pakai', 'masker bau apek dan pengap', 'masker cepat robek', 'masker kawat hidung lepas', 'masker tidak sesuai pesanan dan mengecewakan', 'pengiriman lama dan barang tidak sesuai', 'masker membuat telinga sakit', 'masker panas dan susah bernapas', 'masker terlalu tipis untuk dipakai', 'masker tidak higienis dan plastik terbuka', 'masker rusak sebelum digunakan', 'karet masker longgar', 'masker berbau tidak sedap', 'masker jelek sekali kualitasnya', 'masker tidak nyaman sama sekali']
AUG_POS = ['masker bagus dan nyaman dipakai', 'masker tidak bau sama sekali', 'masker tidak panas dan nyaman', 'masker kualitas bagus bahan tebal', 'masker tidak bikin telinga sakit', 'tali masker kuat dan tidak mudah putus', 'masker pas di wajah dan nyaman', 'masker sesuai foto dan deskripsi', 'barang datang sesuai pesanan', 'warna masker sesuai pilihan', 'masker rapi dan bersih', 'kemasan masker aman dan tertutup rapat', 'masker tidak pengap saat dipakai', 'masker enak dipakai seharian', 'masker lembut dan tidak kasar', 'masker tidak mudah sobek', 'masker jahitan rapi dan kuat', 'masker bagus tidak mengecewakan', 'produk diterima dalam kondisi baik', 'pengiriman cepat dan barang aman', 'masker nyaman tidak sesak', 'masker tidak berbau plastik', 'kualitas masker sangat baik', 'masker tebal dan nyaman', 'ukuran masker pas untuk wajah', 'masker menutup hidung dengan baik', 'karet masker elastis dan kuat', 'barang lengkap sesuai jumlah pesanan', 'masker bersih dan higienis', 'puas membeli masker ini', 'masker bagus harga terjangkau', 'masker sesuai deskripsi produk', 'barang bagus dan seller ramah', 'masker tidak panas dipakai', 'masker tidak bikin iritasi', 'masker awet dan tidak gampang rusak', 'masker nyaman untuk aktivitas sehari hari', 'masker tidak bau dan tidak pengap', 'kualitas sesuai harga', 'produk original dan kualitas bagus', 'masker diterima dengan baik dan rapi', 'masker bagus sekali', 'masker tidak sakit di telinga', 'masker nyaman untuk dipakai kerja', 'masker tidak tipis dan tidak menerawang', 'masker rapat dan pas', 'masker tidak mudah melorot', 'masker sesuai ekspektasi', 'barang bagus pengiriman cepat', 'masker layak dibeli dan direkomendasikan', 'sangat puas dengan kualitas masker', 'masker tidak panas dan tidak pengap', 'masker wangi dan bersih', 'masker nyaman tidak bikin sakit telinga', 'masker kuat dan awet', 'masker tidak mudah rusak', 'masker sesuai ukuran wajah', 'masker bahan bagus dan lembut', 'masker nyaman dipakai setiap hari', 'masker tidak berbau menyengat', 'pengemasan rapi dan aman', 'produk bagus sesuai harga', 'masker tidak bikin sesak', 'masker tali kuat dan elastis', 'masker tidak gatal di wajah', 'masker nyaman dan pas', 'masker datang lengkap dan bersih', 'masker kualitas premium', 'masker bagus dan recommended', 'masker tidak tipis dan nyaman', 'masker sesuai pesanan dan cepat sampai', 'masker tidak bau plastik sama sekali', 'masker nyaman untuk aktivitas luar', 'masker bahan tebal berkualitas', 'masker tidak panas saat digunakan', 'masker bersih terbungkus rapi', 'masker tidak gampang sobek', 'masker bagus puas belanja', 'masker pas dan menutup hidung', 'masker mudah digunakan dan nyaman', 'masker sangat bagus kualitasnya', 'masker tidak bikin telinga nyeri', 'masker aman dan higienis', 'masker sesuai gambar produk', 'masker nyaman tidak pengap dipakai', 'masker tidak mudah melorot saat dipakai', 'masker bagus sesuai harapan']
EXTRA_NEG = ['masker bau plastik menyengat', 'masker bau apek', 'masker sangat bau', 'masker tidak nyaman dipakai', 'masker panas dan pengap', 'masker membuat telinga sakit', 'masker bikin sesak', 'masker bikin gatal', 'masker mudah melorot', 'masker sakit di telinga']
EXTRA_POS = ['masker tidak bau', 'tidak bau plastik', 'masker bebas bau plastik', 'masker tidak berbau saat dibuka', 'masker tidak berbau saat dipakai', 'masker tidak pengap', 'masker tidak panas saat dipakai', 'masker tidak membuat telinga sakit', 'masker tidak bikin sesak', 'masker tidak bikin gatal', 'masker tidak mudah melorot', 'masker tidak sakit di telinga', 'masker tidak panas dan tidak pengap', 'masker tidak bau dan nyaman', 'masker tidak bau dipakai seharian', 'masker nyaman dan tidak berbau']
EXTRA_NEG2 = ['masker bagus tapi tali gampang putus', 'masker bagus tetapi talinya mudah putus', 'masker terlihat bagus namun bau plastik', 'masker nyaman tetapi jahitannya lepas', 'masker sesuai foto tapi kualitasnya buruk', 'masker bagus tapi terlalu tipis', 'pengiriman cepat tetapi masker rusak', 'barang bagus tapi tali masker sakit di telinga', 'masker lumayan tapi bau menyengat', 'masker bagus namun tidak nyaman dipakai', 'masker oke tapi karetnya gampang putus', 'masker bagus tapi ukurannya terlalu kecil', 'masker sesuai pesanan tapi berbau apek', 'masker terlihat bagus tapi cepat sobek', 'masker bagus tapi bikin sesak dan panas']

df = pd.read_excel("tokped_text.xlsx")
df.columns = [str(c).strip() for c in df.columns]
df = df[df["rate"].isin([1, 2, 4, 5])].copy()
df["label"] = np.where(df["rate"] >= 4, "Positif", "Negatif")
df["text"] = df["Ulasan"].fillna("").astype(str).str.strip()
df = df[df["text"].ne("")].drop_duplicates(subset=["text", "label"])
df["clean"] = df["text"].map(preprocess)
df = df[df["clean"].ne("")]

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED
)
# Augmentasi manual hanya di data training; data uji tetap berasal dari ulasan asli.
X_aug = list(X_train) + AUG_NEG + EXTRA_NEG + EXTRA_NEG2 + AUG_POS + EXTRA_POS
y_aug = list(y_train) + ["Negatif"] * (len(AUG_NEG) + len(EXTRA_NEG) + len(EXTRA_NEG2)) + ["Positif"] * (len(AUG_POS) + len(EXTRA_POS))
# Koreksi manual dari aplikasi hanya ditambahkan ke data training; data uji tetap data asli.
feedback_path = "model/feedback.csv"
feedback_added = {"Negatif": 0, "Positif": 0}
if __import__("os").path.exists(feedback_path):
    try:
        feedback = pd.read_csv(feedback_path).dropna(subset=["Ulasan", "Sentimen"])
        feedback = feedback[feedback["Sentimen"].isin(["Negatif", "Positif"])]
        feedback = feedback[feedback["Ulasan"].astype(str).str.strip().ne("")]
        for label in ("Negatif", "Positif"):
            part = feedback[feedback["Sentimen"] == label]["Ulasan"].astype(str).tolist()
            X_aug.extend(part)
            y_aug.extend([label] * len(part))
            feedback_added[label] = len(part)
    except Exception as exc:
        print("Peringatan: feedback.csv tidak dapat dibaca:", exc)
features = FeatureUnion([
    ("word", TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2),
                             sublinear_tf=True, min_df=1)),
    ("char", TfidfVectorizer(preprocessor=preprocess, analyzer="char",
                             ngram_range=(2, 5), min_df=2, max_features=30000)),
], transformer_weights={"word": 1.0, "char": 0.15})
model = Pipeline([("features", features), ("classifier", ComplementNB(alpha=0.3))])
model.fit(X_aug, y_aug)

pred = model.predict(X_test)
report = classification_report(y_test, pred, output_dict=True, zero_division=0)
labels = ["Negatif", "Positif"]
cm = confusion_matrix(y_test, pred, labels=labels)
metrics = {
    "accuracy": float(report["accuracy"]),
    "f1_macro_test": float(f1_score(y_test, pred, average="macro")),
    "per_class": {c: {k: float(report[c][k]) for k in
        ("precision", "recall", "f1-score", "support")} for c in labels},
    "confusion": cm.tolist(), "labels": labels,
    "n_total": int(len(df)), "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "class_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
     "training_augmented": {"Negatif": len(AUG_NEG) + len(EXTRA_NEG) + len(EXTRA_NEG2) + feedback_added["Negatif"], "Positif": len(AUG_POS) + len(EXTRA_POS) + feedback_added["Positif"]},
    "manual_feedback_added": feedback_added,
    "model": "ComplementNB + gabungan TF-IDF kata (1-2 gram) dan karakter (2-5 gram)",
    "note": "Data uji memakai ulasan asli dan label rating; rating dapat tidak sesuai isi teks."
}
joblib.dump(model, "model/nb_sentimen.joblib")
with open("model/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print(classification_report(y_test, pred, digits=3, zero_division=0))
print("Confusion matrix (Negatif, Positif):\n", cm)
print("Metrik:", json.dumps(metrics, ensure_ascii=False, indent=2))
