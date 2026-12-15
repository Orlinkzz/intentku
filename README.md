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

Catatan: ini **bukan** fine-tuning transformer. Pendekatan klasik dipilih
karena ringan (model 320 KB, inferensi <1 ms, jalan di CPU kecil tanpa GPU)
dan cukup untuk 10 intent yang relatif terpisah. Langkah berikutnya yang
direncanakan: fine-tuning IndoBERT-lite dan membandingkannya pada test set
yang sama.

## Hasil evaluasi (test set, redaksi belum pernah dilihat)

| Metrik | Nilai |
|---|---|
| Accuracy | **76,3%** |
| Macro F1 | **75,9%** |

Per kelas terkuat: `tanya_ongkir` (F1 1,00), `status_pengiriman` (0,99),
`pembayaran` (0,97), `jam_operasional` (0,97). Terlemah: `sapaan_lainnya`
(0,44 — kelas penampung yang memang ambigu), `komplain` (0,49 — sering
tertukar dengan `retur_refund`), `retur_refund` (0,65). Detail lengkap di
`results/metrics.json`, confusion matrix di `results/confusion_matrix.png`,
contoh prediksi benar/salah di `results/examples.json`.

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
predict.py            CLI inferensi
data/dataset.csv      dataset (text, intent, split, family)
model/                bobot model terlatih (320 KB)
results/              metrics.json, confusion_matrix.png, examples.json
```

## Keterbatasan & rencana

- Data sintetis: kosakata dan pola kalimat terbatas pada template.
- Satu intent per pesan; pesan multi-intent ("harga berapa, ongkir ke
  Bandung?") belum ditangani.
- Belum ada ambang confidence untuk eskalasi ke manusia (rencana: di bawah
  0,6 diteruskan ke agen).
- Rencana: data chat nyata berlabel (dengan izin), fine-tuning
  IndoBERT-lite sebagai pembanding, integrasi routing otomatis di inbox.

## Lisensi

MIT.
