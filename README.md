# IntentKu — Klasifikasi Intent Chat UMKM Bahasa Indonesia

Model klasifikasi intent untuk chat pelanggan UMKM Indonesia (gaya WhatsApp:
singkatan, bahasa santai, typo ringan). Tujuannya: inbox UMKM bisa
mengarahkan pesan otomatis — pertanyaan harga dijawab katalog, komplain
diteruskan ke manusia, status pengiriman dijawab template resi, dan
seterusnya. Project ini dirancang sebagai fondasi fitur routing/smart-reply
untuk universal inbox seperti Unibox.

## Intent (10 kelas)

`tanya_harga`, `tanya_stok`, `cara_order`, `status_pengiriman`, `komplain`,
`retur_refund`, `tanya_ongkir`, `jam_operasional`, `pembayaran`,
`sapaan_lainnya`.

## Dataset — jujur soal asal data

**Dataset ini sintetis**, dibuat sendiri dari template + variasi slot
(produk, warna, ukuran, kota, sapaan, singkatan, typo) di
`generate_dataset.py`. Bukan data pelanggan asli dan tidak mengandung data
pribadi. Total **2.780 contoh** (train 1.850 / val 372 / test 558),
relatif seimbang per kelas, seed tetap (42) sehingga bisa direproduksi.

Split dilakukan **berbasis keluarga template**: template kalimat di test
set tidak pernah muncul di training. Ini sengaja dibuat sulit agar metriknya
jujur — model diuji pada redaksi yang belum pernah dilihat, bukan menghafal
template yang sama.

## Metode

TF-IDF (word unigram+bigram dan character 3–5 gram, 8.924 fitur) +
**multinomial logistic regression** yang dilatih dari nol dengan NumPy
(full-batch Adam, regularisasi L2). Character n-gram membantu menghadapi
typo dan singkatan khas chat ("brp", "ga", "udah").

Pendekatan klasik ini ringan (model 320 KB, inferensi <1 ms, jalan di
browser/CPU kecil tanpa GPU) — demo landing page memakai model ini.

### IntentKu v2 — fine-tuning IndoBERT-lite

**IntentKu v2** adalah hasil fine-tuning
[indobenchmark/indobert-lite-base-p1](https://huggingface.co/indobenchmark/indobert-lite-base-p1)
(ALBERT, 11,7 jt parameter) pada dataset dan split yang sama persis:
4 epoch, batch 32, lr 2e-5, max_len 64, seed 42, bf16 autocast di CPU
(±18 menit), checkpoint terbaik dipilih dari val macro F1 (epoch 4).
Bobot hasil fine-tuning 47 MB dan **tidak di-commit** ke repo
(`model-v2/` di-.gitignore) — latih ulang dengan `train_transformer.py`.

Catatan teknis: repo IndoBERT-lite hanya menyediakan `vocab.txt`
(WordPiece). `AutoTokenizer` di transformers ≥5 gagal memuatnya dan
menghasilkan semua `[UNK]`, jadi script memakai `BertTokenizer` dengan
vocab tersebut dan `requirements-transformer.txt` mem-pin
`transformers<5`.

## Hasil evaluasi (test set sama, redaksi belum pernah dilihat)

| Metrik | v1 Klasik | IntentKu v2 (IndoBERT-lite) |
|---|---|---|
| Accuracy | 76,3% | **90,3%** |
| Macro F1 | 75,9% | **89,7%** |
| Ukuran model | 320 KB | 47 MB |
| Inferensi | browser / CPU <1 ms | CPU server |

IntentKu v2 unggul jauh di kelas yang butuh pemahaman konteks:
`komplain` (F1 0,49 → 1,00), `sapaan_lainnya` (0,44 → 0,96),
`retur_refund` (0,65 → 0,98), `cara_order` (0,69 → 0,89). Tetapi v1
klasik menang di kelas berkata kunci eksplisit: `tanya_ongkir`
(1,00 → 0,86), `status_pengiriman` (0,99 → 0,79), `tanya_stok`
(0,72 → 0,65) — TF-IDF memang kuat menangkap kata penanda seperti
"ongkir" dan "resi". Detail: `results/metrics.json` (v1),
`results/metrics_transformer.json` (v2), confusion matrix
`results/confusion_matrix.png` dan `results/confusion_matrix_v2.png`,
contoh prediksi di `results/examples.json` / `examples_v2.json`.

Angka ini apa adanya dari dataset sintetis — performa di chat pelanggan
asli akan berbeda dan perlu data berlabel nyata untuk diukur.

## Cara menjalankan

Butuh Python 3.10+ dan NumPy (Pillow hanya untuk menggambar confusion
matrix saat training).

```bash
python3 generate_dataset.py   # buat ulang dataset (seed tetap)
python3 train.py              # latih + evaluasi + simpan model
python3 predict.py "kak sepatu running hitam ukuran 42 masih ada ga?"
python3 predict.py "min ongkir ke Surabaya berapa ya" "bisa bayar pakai QRIS ga kak?"
```

IntentKu v2 (butuh PyTorch CPU + transformers, unduh model base dari
HuggingFace saat training pertama):

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-transformer.txt
.venv/bin/python train_transformer.py     # fine-tuning + evaluasi -> model-v2/
.venv/bin/python predict_transformer.py "kak harganya berapa?"
```

Landing page + demo browser ada di `docs/` (GitHub Pages).

Contoh output:

```
'kak sepatu running hitam ukuran 42 masih ada ga?'
  -> tanya_stok (89.8%) | alternatif: tanya_stok 89.8%, tanya_harga 3.1%, cara_order 1.3%
'barang saya kok belum sampai, resinya mana?'
  -> status_pengiriman (91.3%) | alternatif: status_pengiriman 91.3%, komplain 2.8%, retur_refund 2.2%
```

## Struktur

```
generate_dataset.py   generator dataset sintetis (template + variasi)
model.py              TF-IDF + simpan/muat model
train.py              training + evaluasi + confusion matrix
predict.py            CLI inferensi v1 klasik
train_transformer.py  fine-tuning IntentKu v2 (IndoBERT-lite)
predict_transformer.py CLI inferensi IntentKu v2
export_v1_json.py     ekspor bobot v1 ke docs/model-v1.json (demo browser)
docs/                 landing page + demo interaktif (GitHub Pages)
data/dataset.csv      dataset (text, intent, split, family)
model/                bobot v1 terlatih (320 KB)
model-v2/             bobot IntentKu v2 (47 MB, tidak di-commit)
results/              metrics + confusion matrix + examples (v1 & v2)
```

## Keterbatasan & rencana

- Data sintetis: kosakata dan pola kalimat terbatas pada template.
- Satu intent per pesan; pesan multi-intent ("harga berapa, ongkir ke
  Bandung?") belum ditangani.
- Belum ada ambang confidence untuk eskalasi ke manusia (rencana: di bawah
  0,6 diteruskan ke agen).
- Rencana: data chat nyata berlabel (dengan izin), ensemble v1+v2
  (kata kunci eksplisit dari TF-IDF + konteks dari IndoBERT),
  integrasi routing otomatis di inbox.

## Lisensi

MIT.
