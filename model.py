"""Shared feature extraction: TF-IDF over word + character n-grams (NumPy only)."""
import json, re
from collections import Counter
from pathlib import Path
import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")

def normalize(text):
    return " ".join(TOKEN.findall(text.lower()))

def features(text):
    words = normalize(text).split()
    feats = list(words)
    feats += [f"{a}_{b}" for a, b in zip(words, words[1:])]
    joined = " " + " ".join(words) + " "
    for n in (3, 4, 5):
        feats += [f"#{joined[i:i+n]}" for i in range(len(joined) - n + 1)]
    return feats

class Tfidf:
    def __init__(self, min_df=2, max_features=20000):
        self.min_df, self.max_features = min_df, max_features
        self.vocab, self.idf = {}, None

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(features(t)))
        terms = [t for t, c in df.items() if c >= self.min_df]
        terms.sort(key=lambda t: -df[t])
        terms = terms[: self.max_features]
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = len(texts)
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1.0 for t in terms],
                            dtype=np.float32)
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for f, c in Counter(features(t)).items():
                j = self.vocab.get(f)
                if j is not None:
                    X[r, j] = (1.0 + np.log(c)) * self.idf[j]
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(norms, 1e-9)

def save_model(path, tfidf, W, b, labels, meta):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "weights.npz", W=W, b=b, idf=tfidf.idf)
    (path / "model.json").write_text(json.dumps(
        {"labels": labels, "vocab": tfidf.vocab, "meta": meta},
        ensure_ascii=False), encoding="utf-8")

def load_model(path):
    path = Path(path)
    data = json.loads((path / "model.json").read_text(encoding="utf-8"))
    z = np.load(path / "weights.npz")
    tfidf = Tfidf(); tfidf.vocab = data["vocab"]; tfidf.idf = z["idf"]
    return tfidf, z["W"], z["b"], data["labels"], data.get("meta", {})

def predict_proba(tfidf, W, b, texts):
    logits = tfidf.transform(texts) @ W + b
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)
