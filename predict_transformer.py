"""CLI inferensi IntentKu v2 (IndoBERT-lite hasil fine-tuning).

Butuh folder model-v2/ (hasil train_transformer.py) dan paket
torch + transformers. Contoh:
  .venv/bin/python predict_transformer.py "kak harganya berapa?"
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, BertTokenizer

ROOT = Path(__file__).parent


def main():
    texts = sys.argv[1:]
    if not texts:
        print('Pakai: python3 predict_transformer.py "kak, sepatu running masih ready?"')
        return
    model_dir = ROOT / "model-v2"
    if not model_dir.exists():
        print("model-v2/ belum ada — latih dulu: .venv/bin/python train_transformer.py")
        return
    tok = BertTokenizer(vocab_file=str(model_dir / "vocab.txt"), do_lower_case=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    enc = tok(texts, truncation=True, max_length=64, padding=True, return_tensors="pt")
    with torch.no_grad():
        proba = torch.softmax(model(**enc).logits, dim=-1)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    for text, p in zip(texts, proba):
        order = p.argsort(descending=True)[:3].tolist()
        top = ", ".join(f"{labels[i]} {p[i]:.1%}" for i in order)
        print(f"{text!r}\n  -> {labels[order[0]]} ({p[order[0]]:.1%}) | alternatif: {top}")


if __name__ == "__main__":
    main()
