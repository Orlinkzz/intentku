"""Generate a synthetic Indonesian UMKM customer-chat intent dataset.

The data is written from templates + slot variations. It is NOT real
customer data. Each template is a "family"; train/val/test splits are made
by family so the test set contains phrasings never seen during training.
"""
import csv, random, re
from pathlib import Path

SEED = 42
PRODUCTS = ["sepatu running", "hijab voal", "kopi arabika 200gr", "baju batik",
            "skincare serum", "tas kulit", "kue kering nastar", "madu hutan",
            "kaos polos", "sambal botol", "mainan edukasi", "parfum 30ml",
            "keripik singkong", "gamis syari", "jam tangan", "lipstik matte"]
COLORS = ["hitam", "putih", "merah", "biru navy", "coklat", "pink", "hijau", "abu"]
SIZES = ["S", "M", "L", "XL", "ukuran 40", "ukuran 42", "all size"]
CITIES = ["Jakarta", "Surabaya", "Bandung", "Semarang", "Yogyakarta", "Medan",
          "Makassar", "Palembang", "Depok", "Bekasi", "Bogor", "Tangerang"]
NAMES = ["kak", "min", "admin", "mbak", "mas", "bang", "sis", "gan"]
QTY = ["1", "2", "3", "5", "10", "satu", "dua", "tiga"]

# Each list entry is one template family. {p}=product {c}=color {s}=size
# {city}=city {n}=addressing {q}=qty
TEMPLATES = {
"tanya_harga": [
 "{n} {p} harganya berapa ya?",
 "berapa harga {p} {c}?",
 "{p} nya brp {n}?",
 "mau tanya harga {p} dong",
 "harga {p} per pcs berapa?",
 "{n} kalau ambil {q} {p} dapat harga berapa?",
 "price list {p} ada {n}?",
 "{p} {s} berapa duit?",
 "info harga {p} terbaru dong {n}",
 "{n} {p} lagi promo ga? harganya jadi berapa?",
 "berapa ya {p} yang {c} itu",
 "tanya harga dulu boleh {n}, {p} berapa?",
 "{p} dijual berapa {n}?",
 "harga grosir {p} mulai berapa {n}?",
 "{n} budget saya terbatas, {p} harganya kisaran berapa?",
 "cek harga {p} {c} {s}",
 "mahalkah {p} nya {n}?",
 "{n} tolong info harga {p} ya",
 "berapa rupiah {p} nya?",
 "{p} nya berapa sih {n}, dari tadi scroll ga nemu harga",
],
"tanya_stok": [
 "{n} {p} {c} masih ready?",
 "stok {p} {s} masih ada ga?",
 "{p} nya ready stock atau PO {n}?",
 "masih ada {p} warna {c}?",
 "{n} {p} kosong ya? kapan restock?",
 "cek stok {p} dong {n}",
 "ada {p} {s} ga {n}?",
 "{p} {c} sisa berapa {n}?",
 "ready ga {n} {p} nya, mau ambil {q}",
 "stoknya aman ga buat order {q} pcs {p}?",
 "{n} {p} yang {c} udah sold out belum?",
 "masih bisa order {p} hari ini {n}? stoknya ada?",
 "info ketersediaan {p} {s} dong",
 "{p} nya masih dijual ga {n}?",
 "kalau {p} {c} habis, warna lain ready apa aja?",
],
"cara_order": [
 "{n} cara order {p} gimana?",
 "mau pesan {p} {c} {q} pcs, gimana caranya?",
 "order lewat sini bisa {n}?",
 "gimana cara belinya {n}?",
 "{n} saya mau checkout {p}, langkahnya apa aja?",
 "pesan {p} lewat WA bisa langsung?",
 "format ordernya gimana {n}?",
 "mau beli {p}, harus isi form dulu?",
 "{n} link order {p} dong",
 "cara pesannya gimana ya, saya baru pertama kali",
 "bisa order {p} sekarang {n}?",
 "saya mau ambil {p} {s}, prosesnya gimana?",
 "{n} order manual aja bisa? ga punya marketplace",
 "gimana cara jadi reseller sekalian order {p}?",
 "tolong pandu cara ordernya {n}",
],
"status_pengiriman": [
 "{n} paket saya sudah dikirim belum?",
 "resi pengiriman saya mana {n}?",
 "pesanan saya sampai mana ya?",
 "{n} orderan kemarin statusnya gimana?",
 "kapan paket saya sampai {n}? udah 3 hari",
 "cek resi dong {n}, paket belum datang",
 "pengiriman ke {city} berapa lama {n}? paket saya belum gerak",
 "{n} barang saya sudah di jalan?",
 "kok paketnya belum sampai-sampai ya {n}",
 "status order saya tolong dicek {n}",
 "kurirnya sudah pickup belum {n}?",
 "estimasi sampai kapan {n} untuk orderan saya?",
 "paket saya nyangkut di gudang ya {n}?",
 "{n} saya belum terima barangnya, tolong cek",
 "pengiriman hari ini jalan ga {n}? order saya belum dikirim",
],
"komplain": [
 "{n} barang yang datang rusak, gimana ini?",
 "kecewa banget, {p} yang dikirim beda warna",
 "saya komplain, kualitas {p} nya jelek",
 "{n} pesanan saya salah kirim, bukan ini yang saya pesan",
 "barang cacat {n}, ada bagian yang sobek",
 "pelayanannya lambat banget, chat ga dibalas-balas",
 "{n} {p} nya bau dan kotor pas sampai",
 "saya tidak puas, {p} tidak sesuai foto",
 "ini gimana sih {n}, kemasan hancur semua",
 "tolong tanggung jawab, barang datang dalam keadaan pecah",
 "{n} ukuran yang dikirim salah, saya pesan {s}",
 "sudah bayar tapi responnya lama sekali, mengecewakan",
 "produknya mengecewakan {n}, baru dipakai sekali rusak",
 "saya mau komplain soal {p} yang saya terima kemarin",
 "adminnya jutek banget, saya kapok belanja di sini",
],
"retur_refund": [
 "{n} bisa retur ga kalau ukurannya ga pas?",
 "saya mau refund, barangnya tidak sesuai",
 "cara tukar barang gimana {n}?",
 "boleh tukar warna {c} ga {n}?",
 "{n} pengembalian dana prosesnya berapa lama?",
 "saya mau kembalikan {p} nya, prosedurnya apa?",
 "garansi retur berapa hari {n}?",
 "kalau barang rusak bisa diganti baru ga?",
 "{n} refund ke rekening saya bisa?",
 "tukar size {s} bisa ga {n}?",
 "saya batalkan pesanan, uang kembali full ga?",
 "proses retur ongkirnya siapa yang tanggung {n}?",
 "{n} mau return karena salah beli, bisa?",
 "syarat pengembalian barang apa aja {n}?",
 "dana saya kapan baliknya {n} setelah retur?",
],
"tanya_ongkir": [
 "ongkir ke {city} berapa {n}?",
 "{n} kirim ke {city} ongkosnya berapa?",
 "cek ongkir {p} ke {city} dong",
 "gratis ongkir ga {n} untuk ke {city}?",
 "ongkos kirimnya mahal ga ke {city}?",
 "{n} kalau order {q} pcs ongkir ke {city} berapa?",
 "bisa COD ke {city} {n}? ongkirnya?",
 "pengiriman ke {city} pakai ekspedisi apa {n}?",
 "ongkirnya dihitung per kg ya {n}?",
 "ke {city} kena berapa {n} kirimnya?",
 "ada subsidi ongkir ga {n}?",
 "{n} total sama ongkir ke {city} jadi berapa?",
 "kirim ke luar pulau ongkirnya berapa {n}?",
 "ongkir sameday ke {city} bisa {n}?",
 "berat {p} berapa gram {n} buat hitung ongkir?",
],
"jam_operasional": [
 "{n} tokonya buka jam berapa?",
 "hari minggu buka ga {n}?",
 "jam operasionalnya sampai jam berapa {n}?",
 "{n} malam ini masih bisa order? tutup jam berapa?",
 "buka tiap hari ya {n}?",
 "libur lebaran tutup ga tokonya {n}?",
 "{n} admin online jam berapa aja?",
 "sabtu minggu tetap kirim barang ga {n}?",
 "toko offline nya buka sampai malam ga?",
 "jam berapa mulai balas chat {n}?",
 "hari ini buka ga {n}?",
 "pengiriman terakhir jam berapa {n} tiap harinya?",
 "kalau order malam diproses besok ya {n}?",
 "{n} tanggal merah tetap buka?",
 "operasionalnya 24 jam ga {n}?",
],
"pembayaran": [
 "{n} bayarnya bisa pakai apa aja?",
 "bisa transfer bank ga {n}?",
 "pembayaran lewat QRIS bisa?",
 "{n} nomor rekeningnya dong buat bayar",
 "bisa bayar pakai e-wallet {n}?",
 "COD bisa ga {n}?",
 "saya sudah transfer, konfirmasi ke mana {n}?",
 "{n} bisa cicilan ga bayarnya?",
 "virtual account ada {n}?",
 "bayar pakai kartu kredit bisa {n}?",
 "DP dulu bisa ga {n}, sisanya pas barang sampai?",
 "bukti transfer dikirim ke sini ya {n}?",
 "{n} pembayaran atas nama siapa?",
 "bisa bayar di minimarket ga {n}?",
 "link pembayaran dong {n} buat order saya",
],
"sapaan_lainnya": [
 "halo {n}, selamat pagi",
 "permisi {n}, mau tanya-tanya dulu boleh?",
 "hai {n} 👋",
 "assalamualaikum {n}",
 "pagi {n}, tokonya ini jualan apa aja ya?",
 "halo, ini toko {p} ya?",
 "{n} ada katalog produknya ga?",
 "selamat siang {n}, saya lihat dari instagram",
 "permisi, apakah ini nomor admin toko?",
 "halo {n}, boleh minta info produknya?",
 "malam {n}, maaf ganggu",
 "hai kak, aku mau konsultasi dulu sebelum beli",
 "{n} produk best seller nya apa aja?",
 "halo, saya mau tanya soal produknya",
 "p {n}",
],
}

PREFIX = ["", "", "", "halo ", "hai ", "permisi ", "kak, ", "min, ", "pagi kak, "]
SUFFIX = ["", "", " ya", " dong", " kak", " min", " 🙏", " terima kasih", " makasih sebelumnya"]
TYPO = [("berapa", "brp"), ("tidak", "ga"), ("sudah", "udah"), ("saya", "aku"),
        ("mau", "pengen"), ("bagaimana", "gimana"), ("terima kasih", "makasih")]

def render(tpl, rng):
    text = tpl.format(p=rng.choice(PRODUCTS), c=rng.choice(COLORS),
                      s=rng.choice(SIZES), city=rng.choice(CITIES),
                      n=rng.choice(NAMES), q=rng.choice(QTY))
    if rng.random() < 0.35:
        text = rng.choice(PREFIX) + text
    if rng.random() < 0.35:
        text = text.rstrip("?.!") + rng.choice(SUFFIX)
    for a, b in TYPO:
        if rng.random() < 0.25:
            text = text.replace(a, b)
    if rng.random() < 0.2:
        text = text.lower()
    if rng.random() < 0.1:
        text = re.sub(r"([aeiou])\1*", r"\1\1", text, count=1)  # elongated vowel
    return text.strip()

def main(per_family=18):
    rng = random.Random(SEED)
    rows = []
    for intent, templates in TEMPLATES.items():
        idx = list(range(len(templates)))
        rng.shuffle(idx)
        n_test = max(2, round(len(idx) * 0.2))
        n_val = max(2, round(len(idx) * 0.15))
        test_f, val_f = set(idx[:n_test]), set(idx[n_test:n_test + n_val])
        for fi, tpl in enumerate(templates):
            split = "test" if fi in test_f else "val" if fi in val_f else "train"
            seen = set()
            for _ in range(per_family * 3):
                if len(seen) >= per_family:
                    break
                text = render(tpl, rng)
                if text in seen:
                    continue
                seen.add(text)
                rows.append({"text": text, "intent": intent,
                             "split": split, "family": f"{intent}#{fi}"})
    rng.shuffle(rows)
    out = Path(__file__).parent / "data" / "dataset.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "intent", "split", "family"])
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(len(rows), Counter(r["split"] for r in rows))
    print(Counter(r["intent"] for r in rows))

if __name__ == "__main__":
    main()
