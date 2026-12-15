"""IntentKu v2 — fine-tuning IndoBERT-lite untuk klasifikasi intent chat UMKM.

Dataset & split sama persis dengan baseline klasik (v1) agar perbandingan adil:
data/dataset.csv, split berbasis keluarga template (train/val/test).

Jalankan: .venv/bin/python train_transformer.py
Butuh: torch (CPU), transformers, numpy, pillow, scikit-learn.
Bobot hasil fine-tuning disimpan ke model-v2/ (tidak di-push ke GitHub,
ukurannya >100MB — latih ulang dengan script ini).
"""
import csv, json, random, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from huggingface_hub import hf_hub_download
from transformers import (AutoModelForSequenceClassification, BertTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = Path(__file__).parent
BASE_MODEL = "indobenchmark/indobert-lite-base-p1"
SEED = 42
EPOCHS = 4
BATCH = 32
LR = 2e-5
MAX_LEN = 64
DEMO = [
    "kak sepatu running hitam ukuran 42 masih ada ga?",
    "min ongkir ke Surabaya berapa ya",
    "barang saya kok belum sampai, resinya mana?",
    "bisa bayar pakai QRIS ga kak?",
    "kecewa, barang datang rusak parah",
]


def load_split():
    rows = list(csv.DictReader(open(ROOT / "data/dataset.csv", encoding="utf-8")))
    labels = sorted({r["intent"] for r in rows})
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    return labels, splits


class ChatDataset(Dataset):
    def __init__(self, rows, tok, label2id):
        self.items = []
        for r in rows:
            enc = tok(r["text"], truncation=True, max_length=MAX_LEN)
            self.items.append((enc["input_ids"], label2id[r["intent"]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    maxlen = max(len(ids) for ids, _ in batch)
    input_ids, attn, labels = [], [], []
    for ids, label in batch:
        pad = maxlen - len(ids)
        input_ids.append(ids + [0] * pad)
        attn.append([1] * len(ids) + [0] * pad)
        labels.append(label)
    return {"input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attn),
            "labels": torch.tensor(labels)}


def evaluate(model, loader):
    model.eval()
    preds, golds, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits.float()
            p = torch.softmax(logits, dim=-1)
            probs.extend(p.tolist())
            preds.extend(p.argmax(-1).tolist())
            golds.extend(batch["labels"].tolist())
    return np.array(golds), np.array(preds), np.array(probs)


def metrics(golds, preds, labels):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(
        golds, preds, labels=range(len(labels)), zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(golds, preds)), 4),
        "macro_f1": round(float(f1_score(golds, preds, average="macro", zero_division=0)), 4),
        "per_class": {labels[i]: {"precision": round(float(p[i]), 4),
                                  "recall": round(float(r[i]), 4),
                                  "f1": round(float(f[i]), 4),
                                  "support": int(s[i])} for i in range(len(labels))},
    }


def draw_confusion(golds, preds, labels, path):
    from PIL import Image, ImageDraw
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for g, p in zip(golds, preds):
        cm[g, p] += 1
    cell, left, top = 52, 150, 40
    W, H = left + n * cell + 20, top + n * cell + 90
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((left, 10), "IntentKu v2 (IndoBERT-lite) — confusion matrix (test)", fill="black")
    mx = max(cm.max(), 1)
    for i in range(n):
        d.text((10, top + i * cell + 18), labels[i], fill="black")
        for j in range(n):
            v = cm[i, j]
            shade = int(255 - 200 * (v / mx)) if v else 245
            d.rectangle([left + j * cell, top + i * cell,
                         left + (j + 1) * cell - 2, top + (i + 1) * cell - 2],
                        fill=(shade, shade, 255))
            d.text((left + j * cell + 18, top + i * cell + 18), str(v),
                   fill="white" if v / mx > 0.5 else "black")
    for j in range(n):
        d.text((left + j * cell + 4, top + n * cell + 8), labels[j][:12], fill="black")
    img.save(path)
    return cm.tolist()


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(4)
    labels, splits = load_split()
    label2id = {l: i for i, l in enumerate(labels)}
    print("labels:", labels)
    print({k: len(v) for k, v in splits.items()})

    # Repo IndoBERT-lite hanya menyediakan vocab.txt (WordPiece); AutoTokenizer
    # di transformers>=5 gagal memuatnya dan menghasilkan semua [UNK].
    vocab_file = hf_hub_download(BASE_MODEL, "vocab.txt")
    tok = BertTokenizer(vocab_file=vocab_file, do_lower_case=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(labels),
        id2label={i: l for i, l in enumerate(labels)}, label2id=label2id)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"base={BASE_MODEL} params={n_params/1e6:.1f}M")

    loaders = {s: DataLoader(ChatDataset(splits[s], tok, label2id),
                             batch_size=BATCH, shuffle=(s == "train"), collate_fn=collate)
               for s in splits}
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(loaders["train"]) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_val_f1, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in loaders["train"]:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total_loss += out.loss.item()
        g, p, _ = evaluate(model, loaders["val"])
        vm = metrics(g, p, labels)
        history.append({"epoch": epoch + 1, "train_loss": round(total_loss / len(loaders["train"]), 4),
                        "val_accuracy": vm["accuracy"], "val_macro_f1": vm["macro_f1"]})
        print(f"epoch {epoch+1}: loss={history[-1]['train_loss']} "
              f"val_acc={vm['accuracy']:.4f} val_macro_f1={vm['macro_f1']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if vm["macro_f1"] > best_val_f1:
            best_val_f1 = vm["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
    train_seconds = time.time() - t0

    model.load_state_dict(best_state)
    g_val, p_val, _ = evaluate(model, loaders["val"])
    g_test, p_test, prob_test = evaluate(model, loaders["test"])
    val_m, test_m = metrics(g_val, p_val, labels), metrics(g_test, p_test, labels)
    print("best_epoch", best_epoch, "val", val_m["accuracy"], val_m["macro_f1"])
    print("test", test_m["accuracy"], test_m["macro_f1"])

    out_dir = ROOT / "model-v2"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    size_mb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e6

    cm = draw_confusion(g_test, p_test, labels, ROOT / "results/confusion_matrix_v2.png")

    # contoh benar/salah + demo
    examples = {"correct": [], "wrong": []}
    for r, g, p, pr in zip(splits["test"], g_test, p_test, prob_test):
        item = {"text": r["text"], "gold": labels[g], "pred": labels[p],
                "confidence": round(float(pr[p]), 4)}
        bucket = "correct" if g == p else "wrong"
        if len(examples[bucket]) < 10:
            examples[bucket].append(item)
    demo_rows = [{"text": t, "split": "demo", "intent": labels[0]} for t in DEMO]
    demo_loader = DataLoader(ChatDataset(demo_rows, tok, label2id), batch_size=BATCH, collate_fn=collate)
    _, demo_pred, demo_prob = evaluate(model, demo_loader)
    demo = [{"text": t, "pred": labels[p], "confidence": round(float(pr[p]), 4)}
            for t, p, pr in zip(DEMO, demo_pred, demo_prob)]
    for d in demo:
        print("DEMO", d)

    result = {
        "model_name": "IntentKu v2",
        "base_model": BASE_MODEL,
        "base_model_url": f"https://huggingface.co/{BASE_MODEL}",
        "labels": labels,
        "sizes": {k: len(v) for k, v in splits.items()},
        "hyperparameters": {"epochs": EPOCHS, "batch_size": BATCH, "lr": LR,
                            "max_len": MAX_LEN, "seed": SEED, "best_epoch": best_epoch,
                            "precision": "bf16 autocast (CPU)"},
        "history": history,
        "val": val_m,
        "test": test_m,
        "confusion_matrix": cm,
        "demo": demo,
        "meta": {"method": f"Fine-tuning {BASE_MODEL} (IntentKu v2)",
                 "params_millions": round(n_params / 1e6, 1),
                 "model_size_mb": round(size_mb, 1),
                 "train_seconds": round(train_seconds, 1),
                 "dataset": "synthetic templates, family-based split (same as v1)"},
    }
    (ROOT / "results/metrics_transformer.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "results/examples_v2.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"test_accuracy": test_m["accuracy"],
                      "test_macro_f1": test_m["macro_f1"],
                      "train_seconds": round(train_seconds, 1),
                      "model_size_mb": round(size_mb, 1)}))


if __name__ == "__main__":
    main()
