# -*- coding: utf-8 -*-
"""
tools/parse_receipt.py
─────────────────────────────────────────────────────────
Membaca foto struk belanja menggunakan LLM Vision (Ollama).

Alur kerja:
  1. Terima gambar (bytes dari Telegram atau path file)
  2. Kompres ke JPEG bytes
  3. Kirim ke model vision (Ollama)
  4. Parse JSON respons
  5. Kembalikan data terstruktur siap simpan ke DB
─────────────────────────────────────────────────────────
"""

import os
import sys
from datetime import date
from typing import Optional, Union

import ollama
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(override=True)
from agent.prompts import PARSE_RECEIPT_PROMPT
from tools.json_utils import ekstrak_json
from tools.metrics import catat_performa_llm

# ── KONFIGURASI ───────────────────────────────────────────────
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")


# ═════════════════════════════════════════════════════════════
# HELPER: Konversi Gambar ke Base64 (dengan Kompresi jika bisa)
# ═════════════════════════════════════════════════════════════

def _kompres_gambar_ke_bytes(sumber: Union[str, bytes], max_size: int = 1600) -> bytes:
    """
    Konversi gambar ke bytes JPEG dengan memperkecil resolusi
    menggunakan Pillow jika terinstal untuk menghemat visual tokens.
    """
    try:
        from PIL import Image
        import io
        
        # Load image
        if isinstance(sumber, bytes):
            img = Image.open(io.BytesIO(sumber))
        else:
            img = Image.open(sumber)
            
        # Convert to RGB jika PNG/RGBA untuk menghindari masalah alpha channel
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
            
        # Kalkulasi rasio resize jika melebihi batas
        w, h = img.size
        if w > max_size or h > max_size:
            if w > h:
                new_w = max_size
                new_h = int(h * (max_size / w))
            else:
                new_h = max_size
                new_w = int(w * (max_size / h))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
        # Simpan hasil kompresi ke bytes JPEG
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()
    except Exception:
        # Fallback jika Pillow tidak terinstal atau gagal
        if isinstance(sumber, bytes):
            return sumber
        with open(sumber, "rb") as f:
            return f.read()


# ═════════════════════════════════════════════════════════════
# PARSE GAMBAR STRUK → DATA TRANSAKSI
# ═════════════════════════════════════════════════════════════

def baca_struk_foto(gambar: Union[str, bytes]) -> dict:
    """
    Kirim foto struk ke model vision dan langsung ekstrak data transaksi
    menjadi format JSON terstruktur dalam satu langkah.

    Args:
        gambar: path file gambar (str) atau raw bytes dari Telegram

    Returns:
        dict hasil ekstraksi terstruktur
    """
    try:
        img_bytes = _kompres_gambar_ke_bytes(gambar)
    except Exception as e:
        return {"error": f"Gagal memproses gambar: {e}", "items": []}

    print(f"[VISION] Menganalisis struk menggunakan {VISION_MODEL}...")
    pesan = [
        {
            "role"   : "user",
            "content": PARSE_RECEIPT_PROMPT + "\n\nAnalisis foto struk ini dan kembalikan JSON.",
            "images" : [img_bytes],
        }
    ]

    try:
        response = ollama.chat(
            model=VISION_MODEL,
            messages=pesan,
            options={
                "num_ctx": 4096,
                "num_predict": 1024,
                "temperature": 0.1,
            }
        )
        try:
            catat_performa_llm(VISION_MODEL, response)
        except Exception as me:
            print(f"[METRICS] Gagal mencatat: {me}")
        isi = response.message.content.strip()

        hasil = ekstrak_json(isi)
        if hasil is None:
            return {
                "error"  : f"Model vision {VISION_MODEL} tidak mengembalikan JSON yang valid.",
                "raw"    : isi,
                "items"  : [],
            }

        # Isi nilai default jika tidak ada
        if "items" not in hasil:
            hasil["items"] = []
        if not hasil.get("tanggal"):
            hasil["tanggal"] = date.today().isoformat()
        # Validasi total secara matematis
        total_items = sum(float(item.get("subtotal", 0)) for item in hasil.get("items", []))
        diskon = float(hasil.get("diskon", 0))
        pajak = float(hasil.get("pajak", 0))
        total_kalkulasi = round(total_items - diskon + pajak, 2)
        
        total_parsed = float(hasil.get("total", 0)) if hasil.get("total") is not None else 0.0
        
        # Jika total kosong, 0, atau melenceng jauh dari total item (beda > Rp 50), koreksi otomatis
        if total_parsed == 0.0 or abs(total_parsed - total_kalkulasi) > 50:
            print(f"[VISION] Koreksi total belanja: dari {total_parsed} menjadi {total_kalkulasi} berdasarkan kalkulasi item.")
            hasil["total"] = total_kalkulasi

        return hasil

    except Exception as e:
        return {"error": str(e), "items": []}



# ═════════════════════════════════════════════════════════════
# KONVERSI KE FORMAT TRANSAKSI (kompatibel dengan database.py)
# ═════════════════════════════════════════════════════════════

def konversi_ke_transaksi(hasil_struk: dict) -> list[dict]:
    """
    Ubah hasil baca_struk_foto() ke format list transaksi
    yang bisa langsung disimpan via database.tambah_banyak_transaksi().

    Returns:
        list of dict [{nama, harga, qty, total, kategori_saran, catatan}]
    """
    merchant = hasil_struk.get("merchant", "")
    transaksi = []

    for item in hasil_struk.get("items", []):
        nama      = item.get("nama", item.get("nama_asli_struk", "Item tidak dikenal"))
        harga_raw = item.get("harga_satuan")
        qty_raw   = item.get("qty")
        sub_raw   = item.get("subtotal")
        
        harga     = float(harga_raw) if harga_raw is not None else 0.0
        qty       = float(qty_raw) if qty_raw is not None else 1.0
        subtotal  = float(sub_raw) if sub_raw is not None else (harga * qty)

        transaksi.append({
            "nama"          : nama,
            "harga"         : harga,
            "qty"           : qty,
            "total"         : subtotal,
            "kategori_saran": _tebak_kategori(nama),
            "catatan"       : f"dari struk {merchant}".strip() if merchant else "dari struk",
        })

    return transaksi


def _tebak_kategori(nama_item: str) -> str:
    """
    Tebak kategori berdasarkan nama item (rule-based sederhana,
    tanpa LLM agar lebih cepat untuk banyak item di struk).
    """
    nama_lower = nama_item.lower()

    makanan_keywords = [
        "indomie", "mie", "nasi", "ayam", "ikan", "telur", "beras",
        "roti", "susu", "teh", "kopi", "aqua", "air mineral", "minuman",
        "snack", "keripik", "biskuit", "coklat", "permen", "minyak goreng",
        "gula", "garam", "kecap", "saos", "sambal",
    ]
    kebersihan_keywords = [
        "sabun", "shampoo", "detergen", "rinso", "softener", "sikat gigi",
        "pasta gigi", "pembalut", "popok", "tissue", "tisu", "pel",
        "karbol", "baygon", "lifebuoy", "dove",
    ]
    kesehatan_keywords = [
        "obat", "vitamin", "masker", "hand sanitizer", "betadine",
        "perban", "plester", "parasetamol", "antangin",
    ]

    for k in makanan_keywords:
        if k in nama_lower:
            return "Makanan & Minuman"
    for k in kebersihan_keywords:
        if k in nama_lower:
            return "Belanja & Kebutuhan Rumah"
    for k in kesehatan_keywords:
        if k in nama_lower:
            return "Kesehatan"

    return "Belanja & Kebutuhan Rumah"  # default untuk struk minimarket


# ─────────────────────────────────────────────────────────────
# FORMAT PESAN KONFIRMASI TELEGRAM
# ─────────────────────────────────────────────────────────────

def format_konfirmasi_struk(hasil: dict) -> str:
    """
    Buat pesan konfirmasi untuk dikirim ke user Telegram
    setelah berhasil membaca struk.
    """
    if hasil.get("error"):
        return (
            "Maaf, saya kesulitan membaca struk ini.\n"
            f"Alasan: {hasil['error']}\n\n"
            "Tips: Pastikan foto terang, tidak buram, dan struk tidak terlipat."
        )

    items  = hasil.get("items", [])
    if not items:
        return (
            "Saya bisa melihat fotonya, tapi tidak menemukan item belanja.\n"
            "Coba foto ulang dengan pencahayaan lebih baik ya!"
        )

    merchant = hasil.get("merchant", "toko")
    total    = hasil.get("total", 0)
    tanggal  = hasil.get("tanggal", date.today().isoformat())
    conf     = hasil.get("confidence", "medium")
    catatan  = hasil.get("catatan", "")

    baris = []
    for item in items[:15]:  # tampilkan max 15 item agar tidak terlalu panjang
        nama     = item.get("nama", "?")
        qty      = item.get("qty", 1)
        subtotal = item.get("subtotal", 0)
        if qty > 1:
            baris.append(f"  - {nama} x{int(qty)}  =>  Rp {subtotal:,.0f}")
        else:
            baris.append(f"  - {nama}  Rp {subtotal:,.0f}")

    sisa = len(items) - 15
    pesan  = f"Struk dari *{merchant}* berhasil dibaca!\n"
    pesan += f"Terdeteksi {len(items)} item:\n\n"
    pesan += "\n".join(baris)
    if sisa > 0:
        pesan += f"\n  ... dan {sisa} item lainnya"
    pesan += f"\n\n*Total: Rp {total:,.0f}*"
    pesan += f"\nTanggal: {tanggal}"

    if conf == "low":
        pesan += "\n\n*Catatan:* Kualitas foto kurang baik, ada beberapa item yang mungkin tidak terbaca dengan akurat."
    if catatan:
        pesan += f"\n{catatan}"

    pesan += "\n\nSimpan semua item? (ya/tidak)"

    return pesan


# ─────────────────────────────────────────────────────────────
# TEST MANUAL
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=== Test Parse Receipt (qwen3-vl) ===\n")
    print(f"Vision Model : {VISION_MODEL}")

    # Cek argumen: python parse_receipt.py path/gambar.jpg
    if len(sys.argv) > 1:
        path_gambar = sys.argv[1]
        if not os.path.exists(path_gambar):
            print(f"ERROR: File tidak ditemukan: {path_gambar}")
            sys.exit(1)

        print(f"Gambar       : {path_gambar}")
        print("Memproses... (bisa 30-60 detik)\n")

        hasil = baca_struk_foto(path_gambar)

        if hasil.get("error"):
            print("ERROR:", hasil["error"])
            if hasil.get("raw"):
                print("Raw output LLM:", hasil["raw"][:300])
        else:
            print(f"Merchant     : {hasil.get('merchant', '-')}")
            print(f"Tanggal      : {hasil.get('tanggal', '-')}")
            print(f"Total        : Rp {hasil.get('total', 0):,.0f}")
            print(f"Confidence   : {hasil.get('confidence', '-')}")
            print(f"Jumlah item  : {len(hasil.get('items', []))}")
            print()
            for item in hasil.get("items", []):
                print(f"  {item.get('nama', '?'):30s} x{item.get('qty', 1)}  Rp {item.get('subtotal', 0):>10,.0f}")

            print()
            print("=== Pesan ke Telegram ===")
            print(format_konfirmasi_struk(hasil))

    else:
        print("Cara penggunaan:")
        print("  python tools/parse_receipt.py path/ke/foto_struk.jpg")
        print()
        print("Contoh:")
        print("  python tools/parse_receipt.py test_images/struk_indomaret.jpg")
        print()
        print("Untuk test, siapkan foto struk lalu jalankan perintah di atas.")
