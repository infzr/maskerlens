"""Website Flask analisis sentimen ulasan masker."""
import io
import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from preprocess import preprocess

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.json.ensure_ascii = False
MAX_ROWS = 1000
MAX_FEEDBACK = 5000
KOLOM_ULASAN = ("ulasan", "review", "teks", "komentar")
FEEDBACK_PATH = os.path.join(BASE, "model", "feedback.csv")
model = joblib.load(os.path.join(BASE, "model", "nb_sentimen.joblib"))
features = model.named_steps["features"]
classifier = model.named_steps["classifier"]
CLASSES = list(classifier.classes_)
WORD_VEC = features.transformer_list[0][1]
WORD_COUNT = len(WORD_VEC.get_feature_names_out())
WORD_SCORE = (classifier.feature_log_prob_[CLASSES.index("Positif"), :WORD_COUNT]
              - classifier.feature_log_prob_[CLASSES.index("Negatif"), :WORD_COUNT])

try:
    with open(os.path.join(BASE, "model", "metrics.json"), encoding="utf-8") as f:
        METRICS = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    METRICS = None

def top_words(n=12):
    names = WORD_VEC.get_feature_names_out()
    order = sorted(range(len(names)), key=lambda i: WORD_SCORE[i])
    return [names[i] for i in order[:n]], [names[i] for i in reversed(order[-n:])]

TOP_NEG, TOP_POS = top_words()

def analyse(text):
    clean = preprocess(text)
    if not clean:
        raise ValueError("Ulasan harus berisi huruf atau angka yang bisa dianalisis.")
    proba = model.predict_proba([text])[0]
    words, seen = [], set()
    transformed = WORD_VEC.transform([text])
    active = transformed.indices
    for idx in active:
        term = WORD_VEC.get_feature_names_out()[idx]
        if term not in seen:
            seen.add(term)
            words.append({"kata": term, "skor": round(float(WORD_SCORE[idx]), 3)})
    words.sort(key=lambda item: abs(item["skor"]), reverse=True)
    ip, ine = CLASSES.index("Positif"), CLASSES.index("Negatif")
    label = CLASSES[int(proba.argmax())]
    confidence = float(proba.max())
    return {"label": label, "p_pos": round(float(proba[ip]), 4),
            "p_neg": round(float(proba[ine]), 4), "confidence": round(confidence, 4),
             "needs_review": confidence < 0.70, "clean": clean, "words": words[:12],
            "confidence_level": ("Tinggi" if confidence >= 0.85 else "Sedang" if confidence >= 0.70 else "Rendah") }


def baca_tabel(f):
    """Baca CSV/XLSX. CSV: pemisah (, ; tab) dan encoding (UTF-8/Latin-1) dideteksi otomatis."""
    nama = f.filename.lower()
    raw = f.read()
    if nama.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(raw))
    for enc in ("utf-8-sig", "latin-1"):
        try:
            teks = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        baris_judul = teks.lstrip("\ufeff").split("\n", 1)[0]  # pemisah dideteksi dari baris judul kolom
        pemisah = max((",", ";", "\t"), key=baris_judul.count)
        if baris_judul.count(pemisah) == 0:
            pemisah = ","  # file satu kolom
        return pd.read_csv(io.StringIO(teks), sep=pemisah)
    raise ValueError("encoding tidak dikenali")


def cari_kolom_ulasan(df):
    for c in df.columns:
        if str(c).strip().lower() in KOLOM_ULASAN:
            return c
    return None

@app.route("/")
def index():
    feedback_count = 0
    if os.path.exists(FEEDBACK_PATH):
        try:
            feedback_count = len(pd.read_csv(FEEDBACK_PATH))
        except Exception:
            feedback_count = 0
    return render_template("index.html", m=METRICS, top_pos=TOP_POS, top_neg=TOP_NEG,
                           feedback_count=feedback_count)

@app.post("/api/predict")
def api_predict():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text:
        return jsonify(error="Tulis ulasan terlebih dahulu."), 400
    if len(text) > 2000:
        return jsonify(error="Ulasan terlalu panjang. Maksimal 2.000 karakter."), 400
    try:
        return jsonify(analyse(text))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

@app.get("/api/health")
def api_health():
    return jsonify(status="ok", model_loaded=True,
                   model_name=(METRICS or {}).get("model", "Model sentimen"),
                   feedback_count=(len(pd.read_csv(FEEDBACK_PATH)) if os.path.exists(FEEDBACK_PATH) else 0))

@app.post("/api/feedback")
def api_feedback():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    label = str(payload.get("label", "")).strip()
    if not text or len(text) > 2000:
        return jsonify(error="Teks ulasan wajib diisi (maksimal 2.000 karakter)."), 400
    if label not in ("Positif", "Negatif"):
        return jsonify(error="Label koreksi harus Positif atau Negatif."), 400
    os.makedirs(os.path.dirname(FEEDBACK_PATH), exist_ok=True)
    if os.path.exists(FEEDBACK_PATH):
        try:
            lama = pd.read_csv(FEEDBACK_PATH)
        except Exception:
            lama = pd.DataFrame(columns=["Ulasan", "Sentimen"])
        if len(lama) >= MAX_FEEDBACK:
            return jsonify(error="Penyimpanan koreksi penuh."), 429
        if ((lama["Ulasan"].astype(str) == text) & (lama["Sentimen"] == label)).any():
            return jsonify(ok=True, message="Koreksi yang sama sudah tersimpan sebelumnya.")
    row = pd.DataFrame([{"Ulasan": text, "Sentimen": label}])
    row.to_csv(FEEDBACK_PATH, mode="a", header=not os.path.exists(FEEDBACK_PATH),
               index=False, encoding="utf-8-sig")
    return jsonify(ok=True, message="Koreksi tersimpan untuk bahan pelatihan berikutnya.")

@app.post("/api/batch")
def api_batch():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Pilih file CSV atau XLSX."), 400
    if not f.filename.lower().endswith((".csv", ".xlsx")):
        return jsonify(error="Format file harus CSV atau XLSX."), 400
    try:
        df = baca_tabel(f)
    except Exception:
        return jsonify(error="File tidak bisa dibaca. Gunakan format CSV atau XLSX."), 400
    col = cari_kolom_ulasan(df)
    if col is None:
        return jsonify(error="Kolom 'Ulasan' tidak ditemukan. Ganti nama kolom teks menjadi Ulasan."), 400
    texts = df[col].fillna("").astype(str).tolist()[:MAX_ROWS]
    valid = [t for t in texts if preprocess(t)]
    results = {}
    if valid:
        probs = model.predict_proba(valid)
        results = {t: p for t, p in zip(valid, probs)}
    ip = CLASSES.index("Positif")
    rows = []
    for t in texts:
        if t in results:
            p = results[t]
            rows.append({"ulasan": t, "label": CLASSES[int(p.argmax())],
                         "p_pos": round(float(p[ip]), 4), "confidence": round(float(p.max()), 4)})
        else:
            rows.append({"ulasan": t, "label": "Tidak cukup teks", "p_pos": None, "confidence": None})
    n_pos = sum(r["label"] == "Positif" for r in rows)
    n_neg = sum(r["label"] == "Negatif" for r in rows)
    return jsonify(rows=rows, n_pos=n_pos, n_neg=n_neg,
                   n_review=len(rows)-n_pos-n_neg, truncated=len(df)>MAX_ROWS)

if __name__ == "__main__":
    app.run(debug=False)
