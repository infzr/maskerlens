"""Normalisasi teks ulasan Bahasa Indonesia.

Penting: kata negasi seperti tidak, bukan, kurang, dan jangan sengaja dipertahankan
karena mengubah polaritas sentimen. Fungsi ini dipakai saat training dan prediksi.
"""
import re

_NEGATION_MAP = {
    "ga": "tidak", "gak": "tidak", "ngga": "tidak", "nggak": "tidak",
    "enggak": "tidak", "tdk": "tidak", "gk": "tidak", "kaga": "tidak",
}
def preprocess(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = []
    for token in text.split():
        token = _NEGATION_MAP.get(token, token)
        tokens.append(token)
    return " ".join(tokens)
