# -*- coding: utf-8 -*-
"""
tools/report.py
─────────────────────────────────────────────────────────
Modul untuk membuat laporan keuangan (singkat & detail)
serta melakukan analisis keuangan interaktif dengan LLM.
─────────────────────────────────────────────────────────
"""

import os
import sys
import json
import ollama
from datetime import datetime, date
from typing import Optional

from dotenv import load_dotenv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(override=True)

from tools import database
from agent.prompts import REPORT_PROMPT, ANALISIS_PROMPT
from tools.metrics import catat_performa_llm

# ── KONFIGURASI ───────────────────────────────────────────────
TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")


def _format_rupiah(nominal: float) -> str:
    """Format angka ke Rupiah dengan pemisah ribuan."""
    return f"Rp {nominal:,.0f}".replace(",", ".")


def _kalkulasi_selisih_persen(saat_ini: float, sebelumnya: float) -> str:
    """Menghitung selisih persentase antara dua periode."""
    if sebelumnya == 0:
        if saat_ini == 0:
            return "0%"
        return "+100% (baru mulai mencatat)"
    
    selisih = saat_ini - sebelumnya
    persen = (selisih / sebelumnya) * 100
    
    if persen >= 0:
        return f"+{persen:.1f}%"
    else:
        return f"{persen:.1f}%"


def buat_laporan(periode: str = "hari_ini", format_tipe: str = "singkat") -> str:
    """
    Membuat laporan keuangan berdasarkan database.
    - format_tipe 'singkat': Dihasilkan cepat dengan Python.
    - format_tipe 'detail': Menggunakan LLM gemma4 untuk analisis & rekomendasi mendalam.
    """
    # 1. Ambil ringkasan periode saat ini
    ringkasan = database.ringkasan_periode(periode)
    total = ringkasan["total"]
    
    # Tentukan periode pembanding
    periode_lalu = "kemarin"
    if periode == "minggu_ini":
        periode_lalu = "minggu_lalu"
    elif periode == "bulan_ini":
        periode_lalu = "bulan_lalu"
        
    ringkasan_lalu = database.ringkasan_periode(periode_lalu)
    total_lalu = ringkasan_lalu["total"]
    
    # Hitung selisih
    selisih_str = _kalkulasi_selisih_persen(total, total_lalu)
    
    # 2. Tampilkan laporan singkat langsung via template Python (cepat & reliable)
    if format_tipe == "singkat" or format_tipe != "detail":
        # Mapping nama periode ke bahasa Indonesia untuk display
        display_periode = {
            "hari_ini": "Hari Ini",
            "kemarin": "Kemarin",
            "minggu_ini": "Minggu Ini",
            "bulan_ini": "Bulan Ini",
            "semua": "Semua Transaksi"
        }.get(periode, periode)
        
        emoji_periode = {
            "hari_ini": "📅",
            "kemarin": "🗓️",
            "minggu_ini": "🗓️",
            "bulan_ini": "📅",
            "semua": "🗃️"
        }.get(periode, "📊")
        
        # Cari Kategori Terbesar & Terkecil
        kat_terbesar = "-"
        nom_terbesar = 0
        kat_terkecil = "-"
        nom_terkecil = float('inf')
        
        per_kat = ringkasan["per_kategori"]
        if per_kat:
            kat_terbesar = per_kat[0]["kategori"]
            nom_terbesar = per_kat[0]["subtotal"]
            
            # Cari yang terkecil (yang subtotal > 0)
            valid_kat = [k for k in per_kat if k["subtotal"] > 0]
            if valid_kat:
                kat_terkecil = valid_kat[-1]["kategori"]
                nom_terkecil = valid_kat[-1]["subtotal"]
        
        # Build baris per kategori
        baris_kategori = []
        # Mapping emoji kategori
        emoji_kategori = {
            "Makanan & Minuman": "🍽️",
            "Transportasi": "🚗",
            "Belanja & Kebutuhan Rumah": "🛒",
            "Kesehatan": "💊",
            "Pendidikan": "📚",
            "Hiburan & Rekreasi": "🎮",
            "Pakaian & Fashion": "👗",
            "Tagihan & Utilitas": "💡",
            "Pulsa & Internet": "📱",
            "Tempat Tinggal": "🏠",
            "Lain-lain": "💸"
        }
        
        for k in per_kat:
            kat_name = k["kategori"]
            sub = k["subtotal"]
            pct = (sub / total * 100) if total > 0 else 0
            emoji = emoji_kategori.get(kat_name, "📁")
            baris_kategori.append(f"  {emoji} {kat_name}: {_format_rupiah(sub)} ({pct:.1f}%)")
            
        baris_kat_str = "\n".join(baris_kategori) if baris_kategori else "  (Belum ada transaksi)"
        
        terbesar_str = f"{kat_terbesar} ({_format_rupiah(nom_terbesar)})" if nom_terbesar > 0 else "-"
        terkecil_str = f"{kat_terkecil} ({_format_rupiah(nom_terkecil)})" if nom_terkecil != float('inf') and nom_terkecil > 0 else "-"
        
        laporan_singkat = (
            f"📊 *Laporan {display_periode}*\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"💰 *Total Pengeluaran:* {_format_rupiah(total)}\n"
            f"📈 vs {periode_lalu}: {selisih_str}\n\n"
            f"🏆 Terbesar: {terbesar_str}\n"
            f"📉 Terkecil: {terkecil_str}\n\n"
            f"📁 *Per Kategori:*\n"
            f"{baris_kat_str}\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"💡 Ingin analisis mendalam? Ketik pertanyaan seperti:\n"
            f"_\"berikan saran penghematan bulan ini\"_ atau _\"apakah aku boros?\"_"
        )
        return laporan_singkat

    # 3. Laporan Detail (Menggunakan LLM gemma4 untuk analisis kustom)
    else:
        # Siapkan payload data keuangan terstruktur untuk dikirim ke LLM
        data_llm = {
            "periode": periode,
            "saat_ini": {
                "total": total,
                "jumlah_transaksi": ringkasan["jumlah_transaksi"],
                "per_kategori": ringkasan["per_kategori"],
                "hari_terboros": ringkasan["hari_terboros"],
                "top_pengeluaran": ringkasan["top_pengeluaran"]
            },
            "sebelumnya": {
                "periode": periode_lalu,
                "total": total_lalu,
                "jumlah_transaksi": ringkasan_lalu["jumlah_transaksi"]
            }
        }
        
        prompt_input = (
            f"{REPORT_PROMPT}\n\n"
            f"Berikut adalah data keuangan terstruktur untuk periode '{periode}':\n"
            f"```json\n{json.dumps(data_llm, indent=2)}\n```\n\n"
            f"Buat laporan DETAIL berdasarkan instruksi di atas."
        )
        
        try:
            response = ollama.chat(
                model=TEXT_MODEL,
                messages=[{"role": "user", "content": prompt_input}]
            )
            try:
                catat_performa_llm(TEXT_MODEL, response)
            except Exception as me:
                print(f"[METRICS] Gagal mencatat: {me}")
            return response.message.content.strip()
        except Exception as e:
            return (
                f"❌ Gagal memproses analisis mendalam dengan LLM.\n"
                f"Detail: {e}\n\n"
                f"Berikut Laporan Singkat kamu sebagai cadangan:\n\n" + buat_laporan(periode, "singkat")
            )


def analisis_keuangan(pertanyaan: str, periode: str = "bulan_ini") -> str:
    """
    Menjawab pertanyaan finansial pengguna menggunakan LLM gemma4.
    Mengambil data dari database sebagai konteks.
    """
    # Ambil data transaksi periode relevan
    data_transaksi = database.lihat_transaksi(periode, limit=100)
    ringkasan = database.ringkasan_periode(periode)
    budget = database.get_semua_budget()
    
    # Siapkan data konteks
    konteks = {
        "periode": periode,
        "ringkasan": {
            "total_pengeluaran": ringkasan["total"],
            "jumlah_transaksi": ringkasan["jumlah_transaksi"],
            "per_kategori": ringkasan["per_kategori"],
            "hari_terboros": ringkasan["hari_terboros"],
            "top_pengeluaran": ringkasan["top_pengeluaran"]
        },
        "budget": budget,
        "transaksi_terbaru": [
            {
                "tanggal": t["tanggal"],
                "nama": t["nama"],
                "total": t["total"],
                "kategori": t["kategori"]
            }
            for t in data_transaksi[:30] # batasi 30 transaksi terbaru agar tidak melebihi konteks window
        ]
    }
    
    prompt_input = (
        f"{ANALISIS_PROMPT}\n\n"
        f"Konteks Data Keuangan Pengguna:\n"
        f"```json\n{json.dumps(konteks, indent=2)}\n```\n\n"
        f"Pertanyaan Pengguna: \"{pertanyaan}\"\n\n"
        f"Berikan jawaban singkat, akurat, dan ramah sesuai data di atas."
    )
    
    try:
        response = ollama.chat(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt_input}]
        )
        try:
            catat_performa_llm(TEXT_MODEL, response)
        except Exception as me:
            print(f"[METRICS] Gagal mencatat: {me}")
        return response.message.content.strip()
    except Exception as e:
        return f"❌ Maaf, saya tidak bisa melakukan analisis saat ini.\nDetail: {e}"


# ─────────────────────────────────────────────────────────────
# TEST MANUAL
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    # Set encoding untuk Windows console
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== Test Report & Analytics ===\n")
    print(f"Model Teks : {TEXT_MODEL}")
    
    # Test Laporan Singkat
    print("\n--- TEST: Laporan Singkat (Hari Ini) ---")
    print(buat_laporan("hari_ini", "singkat"))
    
    print("\n--- TEST: Laporan Singkat (Bulan Ini) ---")
    print(buat_laporan("bulan_ini", "singkat"))
    
    # Test Analisis Keuangan
    print("\n--- TEST: Tanya Bebas (Aku boros ga?) ---")
    print("Memproses... (bisa 20-30 detik)")
    jawaban = analisis_keuangan("Aku boros ga bulan ini? breakdown singkat ya")
    print(jawaban)
