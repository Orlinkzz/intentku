"""Ekspor bobot model v1 klasik ke docs/model-v1.json untuk demo browser."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parent
data = json.loads((ROOT / "model/model.json").read_text(encoding="utf-8"))
z = np.load(ROOT / "model/weights.npz")
out = {
    "labels": data["labels"],
    "vocab": data["vocab"],
    "idf": [round(float(x), 5) for x in z["idf"]],
    "W": [[round(float(x), 5) for x in row] for row in z["W"]],
    "b": [round(float(x), 5) for x in z["b"]],
}
docs = ROOT / "docs"
docs.mkdir(exist_ok=True)
(docs / "model-v1.json").write_text(
    json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("docs/model-v1.json", (docs / "model-v1.json").stat().st_size, "bytes")
