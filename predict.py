"""CLI demo: python3 predict.py "kak harganya berapa?" [teks lain...]"""
import sys
from pathlib import Path
from model import load_model, predict_proba

def main():
    texts = sys.argv[1:]
    if not texts:
        print('Pakai: python3 predict.py "kak, sepatu running masih ready?"')
        return
    tfidf, W, b, labels, _ = load_model(Path(__file__).parent / "model")
    proba = predict_proba(tfidf, W, b, texts)
    for text, p in zip(texts, proba):
        order = p.argsort()[::-1][:3]
        top = ", ".join(f"{labels[i]} {p[i]:.1%}" for i in order)
        print(f"{text!r}\n  -> {labels[order[0]]} ({p[order[0]]:.1%}) | alternatif: {top}")

if __name__ == "__main__":
    main()
