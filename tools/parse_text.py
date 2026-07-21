# -*- coding: utf-8 -*-
"""
tools/parse_text.py
─────────────────────────────────────────────────────────
Mengubah teks natural bahasa Indonesia menjadi data
transaksi terstruktur menggunakan LLM (Ollama).

Contoh input : "beli bakso 15rb, ojek ke kampus 8rb, kopi 10rb"
Contoh output: list of dict dengan nama, harga, qty, total, kategori
─────────────────────────────────────────────────────────
"""

import json
import re
import os
import sys
from datetime import date
from typing import Optional

import ollama

from dotenv import load_dotenv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(override=True)

from agent.prompts import PARSE_TEXT_PROMPT, CATEGORIZE_PROMPT
from tools.metrics import catat_performa_llm

# ── KONFIGURASI ───────────────────────────────────────────────
TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")


# ═════════════════════════════════════════════════════════════
# HELPER: Ekstrak JSON dari respons LLM
# ═════════════════════════════════════════════════════════════

def _ekstrak_json(teks: str) -> Optional[dict]:
    """
    Ekstrak JSON dari respons LLM.
    Mendukung pencocokan kurung kurawal terluar (brace-matching),
    pembersihan trailing commas, dan fallback ast.literal_eval untuk Python dict.
    """
    if not teks or not teks.strip():
        return None

    teks_clean = teks.strip()
    
    # Coba parse langsung dulu
    try:
        return json.loads(teks_clean)
    except json.JSONDecodeError:
        pass

    # 1. Cari kurung kurawal pertama '{'
    start_idx = teks_clean.find('{')
    if start_idx == -1:
        return None

    # 2. Lakukan brace matching untuk mencari pasangan kurung kurawal '}' terluar
    brace_count = 0
    in_string = False
    escape = False
    json_str = None

    for i in range(start_idx, len(teks_clean)):
        char = teks_clean[i]
        
        # Tangani string quotes untuk menghindari pencocokan di dalam string literal
        if char == '"' and not escape:
            in_string = not in_string
        elif char == '\\' and in_string:
            escape = not escape
            continue
            
        if not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_str = teks_clean[start_idx:i+1]
                    break
        escape = False

    if not json_str:
        # Fallback jika brace-matching gagal, gunakan regex greedy
        match = re.search(r"\{.*\}", teks_clean, re.DOTALL)
        if match:
            json_str = match.group(0)
        else:
            return None

    # 3. Parsing JSON string yang berhasil diekstrak
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # 4. Fallback A: Bersihkan trailing commas (khas kesalahan model LLM)
    try:
        # Hapus koma di akhir array/object (misal [1, 2, ] -> [1, 2] atau {"a": 1, } -> {"a": 1})
        clean_str = re.sub(r',\s*([\]}])', r'\1', json_str)
        return json.loads(clean_str)
    except json.JSONDecodeError:
        pass

    # 5. Fallback B: Evaluasi sebagai dict Python (menggunakan ast.literal_eval)
    # Berguna jika LLM menggunakan single-quotes atau None/True/False (Python format)
    try:
        import ast
        parsed_dict = ast.literal_eval(json_str)
        if isinstance(parsed_dict, dict):
            return parsed_dict
    except Exception:
        pass

    return None


# ═════════════════════════════════════════════════════════════
# PARSE TEKS NATURAL → TRANSAKSI
# ═════════════════════════════════════════════════════════════

def parse_teks_pengeluaran(teks: str) -> dict:
    """
    Kirim teks ke LLM dan ekstrak daftar transaksi dari dalamnya.

    Args:
        teks: Input teks natural dari user (bahasa Indonesia)

    Returns:
        dict dengan key:
          - transaksi    : list of dict [{nama, harga, qty, total, kategori_saran, catatan}]
          - tanggal      : string 'YYYY-MM-DD' atau None
          - total_keseluruhan : float
          - perlu_klarifikasi : string pertanyaan atau None
          - error        : string pesan error atau None
    """
    if not teks or not teks.strip():
        return {"error": "Teks kosong", "transaksi": []}

    # Susun prompt untuk LLM dengan menyertakan tanggal hari ini sebagai referensi waktu
    pesan = [
        {"role": "system", "content": PARSE_TEXT_PROMPT},
        {"role": "user",   "content": f"Hari ini tanggal: {date.today().isoformat()}\nEkstrak transaksi dari teks berikut:\n\n{teks}"},
    ]

    try:
        response = ollama.chat(model=TEXT_MODEL, messages=pesan, format="json")
        try:
            catat_performa_llm(TEXT_MODEL, response)
        except Exception as me:
            print(f"[METRICS] Gagal mencatat: {me}")
        isi      = response.message.content.strip()

        hasil = _ekstrak_json(isi)
        if hasil is None:
            return {
                "error"     : "LLM tidak mengembalikan JSON yang valid.",
                "raw"       : isi,
                "transaksi" : [],
            }

        # Pastikan field wajib ada
        if "transaksi" not in hasil:
            hasil["transaksi"] = []

        # Tambahkan tanggal default jika tidak disebutkan
        if not hasil.get("tanggal"):
            hasil["tanggal"] = date.today().isoformat()

        # Hitung ulang total_keseluruhan untuk keamanan
        total = 0.0
        for t in hasil["transaksi"]:
            harga_raw = t.get("harga")
            qty_raw = t.get("qty")
            total_raw = t.get("total")
            
            harga = float(harga_raw) if harga_raw is not None else 0.0
            qty = float(qty_raw) if qty_raw is not None else 1.0
            
            if total_raw is not None:
                total += float(total_raw)
            else:
                total += harga * qty
                
        hasil["total_keseluruhan"] = round(total, 2)

        return hasil

    except Exception as e:
        return {"error": str(e), "transaksi": []}


# ═════════════════════════════════════════════════════════════
# KATEGORISASI OTOMATIS (panggil LLM per item jika belum ada)
# ═════════════════════════════════════════════════════════════

def kategorikan_item(nama_item: str) -> str:
    """
    Minta LLM menentukan kategori untuk satu item.
    Digunakan sebagai fallback jika parse_teks tidak memberi kategori.
    """
    KATEGORI_VALID = [
        "Makanan & Minuman", "Transportasi", "Belanja & Kebutuhan Rumah",
        "Kesehatan", "Pendidikan", "Hiburan & Rekreasi", "Pakaian & Fashion",
        "Tagihan & Utilitas", "Pulsa & Internet", "Tempat Tinggal", "Lain-lain",
    ]

    pesan = [
        {"role": "system", "content": CATEGORIZE_PROMPT},
        {"role": "user",   "content": nama_item},
    ]

    try:
        response = ollama.chat(model=TEXT_MODEL, messages=pesan)
        try:
            catat_performa_llm(TEXT_MODEL, response)
        except Exception as me:
            print(f"[METRICS] Gagal mencatat: {me}")
        hasil    = response.message.content.strip()

        # Cek apakah hasilnya salah satu kategori valid
        for k in KATEGORI_VALID:
            if k.lower() in hasil.lower():
                return k

        return "Lain-lain"
    except Exception:
        return "Lain-lain"


# ═════════════════════════════════════════════════════════════
# WRAPPER UTAMA: Parse + Lengkapi Kategori
# ═════════════════════════════════════════════════════════════

def proses_teks_pengeluaran(teks: str) -> dict:
    """
    Fungsi utama yang dipanggil oleh agent.
    Melakukan parse teks + pastikan setiap item punya kategori.

    Returns:
        dict hasil parse yang sudah bersih dan siap disimpan ke DB.
    """
    hasil = parse_teks_pengeluaran(teks)

    if hasil.get("error"):
        return hasil

    # Heuristic check untuk tanggal relatif (karena LLM kecil kurang andal dalam aritmatika tanggal)
    teks_lower = teks.lower()
    if hasil.get("tanggal") == date.today().isoformat():
        from datetime import timedelta
        if "kemarin lusa" in teks_lower:
            hasil["tanggal"] = (date.today() - timedelta(days=2)).isoformat()
        elif "kemarin" in teks_lower:
            hasil["tanggal"] = (date.today() - timedelta(days=1)).isoformat()

    # Pastikan setiap item punya kategori_saran
    for item in hasil.get("transaksi", []):
        if not item.get("kategori_saran"):
            item["kategori_saran"] = kategorikan_item(item.get("nama", ""))

        # Normalisasi nilai numerik (pastikan float, bukan string, aman dari None/null)
        harga_raw = item.get("harga")
        qty_raw = item.get("qty")
        
        harga = float(harga_raw) if harga_raw is not None else 0.0
        qty = float(qty_raw) if qty_raw is not None else 1.0
        
        item["harga"] = harga
        item["qty"] = qty
        
        total_raw = item.get("total")
        if total_raw is not None:
            item["total"] = float(total_raw)
        else:
            item["total"] = harga * qty

    return hasil


# ─────────────────────────────────────────────────────────────
# FORMAT UNTUK TELEGRAM
# ─────────────────────────────────────────────────────────────

def format_konfirmasi(hasil: dict) -> str:
    """
    Buat pesan konfirmasi yang akan dikirim ke user Telegram
    setelah berhasil parse teks.
    """
    if hasil.get("error"):
        return f"Maaf, ada kendala: {hasil['error']}"

    transaksi = hasil.get("transaksi", [])
    if not transaksi:
        return "Hmm, saya tidak menemukan pengeluaran di pesan kamu. Coba tulis lebih detail ya!"

    baris = []
    for i, t in enumerate(transaksi, 1):
        nama  = t.get("nama", "?")
        total = t.get("total", 0)
        cat   = t.get("kategori_saran", "Lain-lain")
        baris.append(f"  {i}. {nama} — Rp {total:,.0f}  [{cat}]")

    total_all = hasil.get("total_keseluruhan", 0)
    tanggal   = hasil.get("tanggal", date.today().isoformat())
    klarif    = hasil.get("perlu_klarifikasi")

    pesan  = f"Saya menangkap {len(transaksi)} pengeluaran:\n"
    pesan += "\n".join(baris)
    pesan += f"\n\nTotal: Rp {total_all:,.0f}"
    pesan += f"\nTanggal: {tanggal}"

    if klarif:
        pesan += f"\n\nNB: {klarif}"

    pesan += "\n\nSimpan semua? (ya/tidak)"

    return pesan


# ─────────────────────────────────────────────────────────────
# TEST MANUAL (jalankan: python tools/parse_text.py)
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    # Set encoding untuk Windows console
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    test_cases = [
        "tadi beli bakso 15rb, ojek ke kampus 8rb, sama kopi di kantin 10rb",
        "belanja Indomaret 87500, sama beli pulsa 50ribu",
        "makan siang nasi padang 18000 dan es teh 5000",
        "kemarin beli obat batuk 25rb di apotek",
    ]

    print("=== Test Parse Text ===\n")
    print(f"Model: {TEXT_MODEL}\n")

    for i, teks in enumerate(test_cases, 1):
        print(f"--- Test {i} ---")
        print(f"Input : {teks}")
        hasil = proses_teks_pengeluaran(teks)

        if hasil.get("error"):
            print(f"ERROR : {hasil['error']}")
        else:
            print(f"Output: {len(hasil['transaksi'])} transaksi, total Rp {hasil['total_keseluruhan']:,.0f}")
            for t in hasil["transaksi"]:
                print(f"  - {t['nama']:25s} Rp {t['total']:>10,.0f}  [{t['kategori_saran']}]")

        print()

    print("Test selesai!")
