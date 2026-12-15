"""Train IntentKu: TF-IDF (word+char n-grams) + multinomial logistic
regression implemented in NumPy (full-batch Adam, L2). Evaluates on the
held-out test split whose template families were never seen in training.
"""
import csv, json, time
from pathlib import Path
import numpy as np
from model import Tfidf, save_model, predict_proba

ROOT = Path(__file__).parent
SEED = 42

def load(split):
    rows = list(csv.DictReader((ROOT / "data/dataset.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["split"] == split]
    return [r["text"] for r in rows], [r["intent"] for r in rows]

def metrics(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1
    acc = float(np.trace(cm) / cm.sum())
    f1s, per = [], {}
    for i, l in enumerate(labels):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per[l] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(f1), 4), "support": int(cm[i].sum())}
    return acc, float(np.mean(f1s)), cm, per

def draw_confusion(cm, labels, path):
    from PIL import Image, ImageDraw, ImageFont
    n = len(labels); cell, left, top = 56, 190, 60
    W, H = left + n * cell + 20, top + n * cell + 130
    img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
        bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = small = bold = ImageFont.load_default()
    d.text((left, 16), "Confusion Matrix — Test Set (template belum pernah dilihat)",
           fill="#111827", font=bold)
    mx = max(cm.max(), 1)
    for i in range(n):
        d.text((8, top + i * cell + cell // 2 - 8), labels[i], fill="#111827", font=font)
        for j in range(n):
            v = cm[i, j] / mx
            color = (int(255 - 190 * v), int(255 - 120 * v), int(255 - 30 * v)) \
                if i == j else (255, int(255 - 150 * v), int(255 - 150 * v))
            x, y = left + j * cell, top + i * cell
            d.rectangle([x, y, x + cell - 2, y + cell - 2], fill=color)
            if cm[i, j]:
                d.text((x + cell // 2 - 8, y + cell // 2 - 8), str(cm[i, j]),
                       fill="#111827", font=font)
    for j, l in enumerate(labels):
        x = left + j * cell
        d.text((x + 2, top + n * cell + 8), l.replace("_", "\n"), fill="#374151", font=small)
    img.save(path)

def main():
    t0 = time.time()
    Xtr_t, ytr = load("train"); Xva_t, yva = load("val"); Xte_t, yte = load("test")
    labels = sorted(set(ytr)); idx = {l: i for i, l in enumerate(labels)}
    y = np.array([idx[v] for v in ytr])
    tfidf = Tfidf().fit(Xtr_t)
    X = tfidf.transform(Xtr_t)
    print(f"train={len(Xtr_t)} val={len(Xva_t)} test={len(Xte_t)} "
          f"features={X.shape[1]} classes={len(labels)}")
    rng = np.random.default_rng(SEED)
    W = (rng.standard_normal((X.shape[1], len(labels))) * 0.01).astype(np.float32)
    b = np.zeros(len(labels), dtype=np.float32)
    Y = np.eye(len(labels), dtype=np.float32)[y]
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    lr, l2, epochs = 0.08, 1e-4, 350
    for ep in range(1, epochs + 1):
        logits = X @ W + b; logits -= logits.max(1, keepdims=True)
        P = np.exp(logits); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(X)
        gW = X.T @ G + l2 * W; gb = G.sum(0)
        for param, grad, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad ** 2
            mh = m / (1 - 0.9 ** ep); vh = v / (1 - 0.999 ** ep)
            param -= lr * mh / (np.sqrt(vh) + 1e-8)
        if ep % 50 == 0:
            acc = float((P.argmax(1) == y).mean())
            print(f"epoch {ep} train_acc={acc:.4f}")
    results = {}
    for name, texts, gold in (("val", Xva_t, yva), ("test", Xte_t, yte)):
        proba = predict_proba(tfidf, W, b, texts)
        pred = [labels[i] for i in proba.argmax(1)]
        acc, macro, cm, per = metrics(gold, pred, labels)
        results[name] = {"accuracy": round(acc, 4), "macro_f1": round(macro, 4),
                         "per_class": per}
        print(name, results[name]["accuracy"], results[name]["macro_f1"])
        if name == "test":
            (ROOT / "results").mkdir(exist_ok=True)
            draw_confusion(cm, labels, ROOT / "results/confusion_matrix.png")
            examples = []
            for t, g, p, pr in zip(texts, gold, pred, proba):
                examples.append({"text": t, "gold": g, "pred": p,
                                 "confidence": round(float(pr.max()), 4)})
            wrong = [e for e in examples if e["gold"] != e["pred"]][:10]
            right = [e for e in examples if e["gold"] == e["pred"]][:10]
            (ROOT / "results/examples.json").write_text(json.dumps(
                {"correct": right, "wrong": wrong}, ensure_ascii=False, indent=2),
                encoding="utf-8")
    meta = {"method": "TF-IDF word+char n-grams + multinomial logistic regression (NumPy)",
            "dataset": "synthetic templates, family-based split",
            "train_seconds": round(time.time() - t0, 1)}
    save_model(ROOT / "model", tfidf, W, b, labels, meta)
    out = {"labels": labels, "sizes": {"train": len(Xtr_t), "val": len(Xva_t),
           "test": len(Xte_t)}, "features": int(X.shape[1]), **results, "meta": meta}
    (ROOT / "results/metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("sizes", "features")}, indent=2))

if __name__ == "__main__":
    main()
