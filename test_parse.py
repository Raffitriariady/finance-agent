import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.parse_text import proses_teks_pengeluaran, format_konfirmasi

teks = "beli bakso 15rb dan ojek 8rb"
print("Input :", teks)
print("Proses... (tunggu sebentar)")

hasil = proses_teks_pengeluaran(teks)

if hasil.get("error"):
    print("ERROR:", hasil["error"])
else:
    print("Berhasil! Jumlah transaksi:", len(hasil["transaksi"]))
    for t in hasil["transaksi"]:
        print(f"  - {t['nama']}  Rp {t['total']:,.0f}  [{t['kategori_saran']}]")
    print("Total: Rp", f"{hasil['total_keseluruhan']:,.0f}")
    print()
    print("=== Pesan ke Telegram ===")
    print(format_konfirmasi(hasil))

print("Selesai.")
