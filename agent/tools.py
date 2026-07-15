# -*- coding: utf-8 -*-
"""
agent/tools.py
─────────────────────────────────────────────────────────
Definisi dan dispatcher tools untuk ReAct Agent.
Menghubungkan LLM ke modul-modul di folder tools/.
─────────────────────────────────────────────────────────
"""

import os
import sys
import json
from datetime import date
from typing import Union, List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import database
from tools import parse_text
from tools import parse_receipt
from tools import report
from tools import export


# ═════════════════════════════════════════════════════════════
# DEFINISI FUNGSI TOOLS
# ═════════════════════════════════════════════════════════════

def format_rupiah_shorthand(nominal: float) -> str:
    """Mengubah nominal rupiah ke bentuk singkat seperti 15rb atau 1jt."""
    if nominal >= 1_000_000 and nominal % 100_000 == 0:
        val = nominal / 1_000_000
        if val.is_integer():
            return f"{int(val)}jt"
        return f"{val:.1f}jt".replace(".", ",")
    elif nominal >= 1000 and nominal % 1000 == 0:
        return f"{int(nominal // 1000)}rb"
    else:
        return f"{nominal:,.0f}".replace(",", ".")


def bersihkan_kategori(kategori: str) -> str:
    """Ubah nama kategori menjadi versi singkat berhuruf kecil."""
    k_lower = kategori.lower()
    mapping = {
        "makanan & minuman": "makanan",
        "transportasi": "transportasi",
        "belanja & kebutuhan rumah": "belanja",
        "kesehatan": "kesehatan",
        "pendidikan": "pendidikan",
        "hiburan & rekreasi": "hiburan",
        "pakaian & fashion": "pakaian",
        "tagihan & utilitas": "tagihan",
        "pulsa & internet": "pulsa",
        "tempat tinggal": "tempat tinggal",
        "lain-lain": "lain-lain"
    }
    return mapping.get(k_lower, k_lower)


def format_sukses_pencatatan(transaksi: list, total_keseluruhan: float, tanggal: str) -> str:
    """Format daftar rincian barang beserta kategorinya dalam format list."""
    baris = []
    for t in transaksi:
        nama = t.get("nama", "item").lower()
        harga_raw = t.get("harga", 0)
        harga_str = format_rupiah_shorthand(harga_raw)
        kat = bersihkan_kategori(t.get("kategori_saran", t.get("kategori", "Lain-lain")))
        baris.append(f"{nama} - {harga_str} ({kat})")
        
    pesan = f"✅ {len(transaksi)} transaksi berhasil dicatat!\n\n"
    pesan += "\n".join(baris)
    pesan += f"\n\n📅 Tanggal: {tanggal}"
    
    total_str = f"Rp {total_keseluruhan:,.0f}".replace(",", ".")
    pesan += f"\n💰 Total: {total_str}"
    return pesan


def tool_catat_pengeluaran(
    items: List[Dict[str, Any]],
    kategori: str = "Lain-lain",
    tanggal: str = None,
    catatan: str = None,
    sumber: str = "teks",
    merchant: str = None
) -> str:
    """Menyimpan satu atau banyak transaksi ke database."""
    try:
        # Normalisasi tanggal ke format YYYY-MM-DD
        from datetime import timedelta
        if not tanggal:
            tanggal = date.today().isoformat()
        else:
            import re
            tgl_lower = str(tanggal).lower().strip()
            if tgl_lower in ["hari ini", "today", "now", "sekarang", "null", "none", ""]:
                tanggal = date.today().isoformat()
            elif tgl_lower in ["kemarin", "yesterday"]:
                tanggal = (date.today() - timedelta(days=1)).isoformat()
            elif not re.match(r"^\d{4}-\d{2}-\d{2}$", tgl_lower):
                tanggal = date.today().isoformat()
            
        # Normalisasi items jika dikirim sebagai satu item (dict) bukan list
        if isinstance(items, dict):
            items = [items]
            
        transaksi_list = []
        for item in items:
            harga_raw = item.get("harga")
            qty_raw = item.get("qty")
            transaksi_list.append({
                "nama": item.get("nama", "Tidak diketahui"),
                "harga": float(harga_raw) if harga_raw is not None else 0.0,
                "qty": float(qty_raw) if qty_raw is not None else 1.0,
                "kategori_saran": item.get("kategori_saran") or item.get("kategori") or kategori,
                "catatan": catatan or item.get("catatan")
            })
            
        ids = database.tambah_banyak_transaksi(
            transaksi_list,
            tanggal=tanggal,
            sumber=sumber,
            merchant=merchant
        )
        
        # Sinkronisasi ke Google Sheets secara real-time
        try:
            from tools import google_sheets
            google_sheets.ekspor_transaksi_ke_sheet(
                transaksi_list,
                tanggal=tanggal,
                merchant=merchant,
                sumber=sumber
            )
        except Exception as ex:
            print(f"[GOOGLE SHEETS ERROR] {ex}")
        
        total_pengeluaran = sum(float(item.get("harga", 0)) * float(item.get("qty", 1)) for item in items)
        
        return format_sukses_pencatatan(transaksi_list, total_pengeluaran, tanggal)
    except Exception as e:
        return f"Terjadi kesalahan saat mencatat transaksi: {e}"


def tool_catat_pengeluaran_dari_teks(teks: str) -> str:
    """Mengekstrak transaksi keuangan dari teks natural dan langsung menyimpannya ke database."""
    try:
        hasil = parse_text.proses_teks_pengeluaran(teks)
        
        if hasil.get("error"):
            return f"Gagal mencatat transaksi: {hasil['error']}"
            
        transaksi = hasil.get("transaksi", [])
        if not transaksi:
            return "Tidak ada transaksi yang terdeteksi dalam teks."
            
        tanggal = hasil.get("tanggal")
        # Normalisasi tanggal ke format YYYY-MM-DD
        from datetime import timedelta
        if not tanggal:
            tanggal = date.today().isoformat()
        else:
            import re
            tgl_lower = str(tanggal).lower().strip()
            if tgl_lower in ["hari ini", "today", "now", "sekarang", "null", "none", ""]:
                tanggal = date.today().isoformat()
            elif tgl_lower in ["kemarin", "yesterday"]:
                tanggal = (date.today() - timedelta(days=1)).isoformat()
            elif not re.match(r"^\d{4}-\d{2}-\d{2}$", tgl_lower):
                tanggal = date.today().isoformat()

        ids = database.tambah_banyak_transaksi(
            transaksi,
            tanggal=tanggal,
            sumber="teks"
        )
        
        total_all = hasil.get("total_keseluruhan", 0)
        
        # Sinkronisasi ke Google Sheets secara real-time
        try:
            from tools import google_sheets
            google_sheets.ekspor_transaksi_ke_sheet(
                transaksi,
                tanggal=tanggal,
                merchant=None,
                sumber="teks"
            )
        except Exception as ex:
            print(f"[GOOGLE SHEETS ERROR] {ex}")
            
        return format_sukses_pencatatan(transaksi, total_all, tanggal)
    except Exception as e:
        return f"Terjadi kesalahan saat mencatat transaksi: {e}"


def tool_baca_teks_pengeluaran(teks: str) -> str:
    """Mengekstrak transaksi keuangan dari teks natural (hanya parsing)."""
    try:
        hasil = parse_text.proses_teks_pengeluaran(teks)
        return json.dumps(hasil)
    except Exception as e:
        return json.dumps({"error": str(e), "transaksi": []})


def tool_baca_struk_foto(path_gambar: str) -> str:
    """Membaca foto struk belanja menggunakan LLM vision (LLaVA)."""
    try:
        if not os.path.exists(path_gambar):
            return json.dumps({"error": f"File gambar tidak ditemukan di path: {path_gambar}"})
        hasil = parse_receipt.baca_struk_foto(path_gambar)
        return json.dumps(hasil)
    except Exception as e:
        return json.dumps({"error": str(e), "items": []})


def tool_lihat_transaksi(periode: str = "hari_ini", kategori: str = None, limit: int = 10) -> str:
    """Mengambil riwayat transaksi dari database."""
    try:
        rows = database.lihat_transaksi(periode, kategori, limit)
        # Konversi rows ke list of dict murni agar bisa diserialisasi ke JSON
        clean_rows = []
        for r in rows:
            clean_rows.append({
                "id": r["id"],
                "nama": r["nama"],
                "harga": r["harga"],
                "qty": r["qty"],
                "total": r["total"],
                "kategori": r["kategori"],
                "tanggal": r["tanggal"],
                "catatan": r["catatan"],
                "sumber": r["sumber"],
                "merchant": r["merchant"]
            })
        return json.dumps(clean_rows)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_buat_laporan(periode: str = "hari_ini", format: str = "singkat") -> str:
    """Membuat laporan keuangan singkat atau detail menggunakan LLM."""
    try:
        hasil = report.buat_laporan(periode, format)
        return hasil
    except Exception as e:
        return f"Gagal membuat laporan: {e}"


def tool_analisis_pengeluaran(pertanyaan: str, periode: str = "bulan_ini") -> str:
    """Menganalisis pengeluaran dan memberikan saran keuangan menggunakan LLM."""
    try:
        hasil = report.analisis_keuangan(pertanyaan, periode)
        return hasil
    except Exception as e:
        return f"Gagal menganalisis pengeluaran: {e}"


def tool_export_excel(periode: str = "bulan_ini") -> str:
    """Mengekspor transaksi ke file Excel."""
    try:
        filepath = export.export_ke_excel(periode)
        return json.dumps({
            "status": "sukses",
            "filepath": filepath,
            "filename": os.path.basename(filepath)
        })
    except Exception as e:
        return json.dumps({"status": "error", "pesan": str(e)})


def tool_hapus_transaksi(id_transaksi: int) -> str:
    """Menghapus transaksi berdasarkan ID."""
    try:
        # Cek dulu apakah data ada
        tx = database.lihat_satu_transaksi(id_transaksi)
        if not tx:
            return json.dumps({"status": "gagal", "pesan": f"Transaksi dengan ID {id_transaksi} tidak ditemukan."})
            
        sukses = database.hapus_transaksi(id_transaksi)
        if sukses:
            return json.dumps({
                "status": "sukses", 
                "pesan": f"Transaksi ID {id_transaksi} ({tx['nama']} - Rp {tx['total']:,.0f}) berhasil dihapus."
            })
        else:
            return json.dumps({"status": "gagal", "pesan": "Gagal menghapus transaksi dari database."})
    except Exception as e:
        return json.dumps({"status": "error", "pesan": str(e)})


def tool_hapus_semua_transaksi() -> str:
    """Menghapus seluruh transaksi baik dari database SQLite lokal maupun dari Google Sheet."""
    try:
        db_sukses = database.hapus_semua_transaksi()
        
        sheet_sukses = False
        sheet_pesan = ""
        try:
            from tools import google_sheets
            if google_sheets.SHEET_ID and google_sheets.SHEET_ID != "your_google_sheet_id_here":
                sheet_sukses = google_sheets.hapus_semua_di_sheet()
                if sheet_sukses:
                    sheet_pesan = " dan Google Sheets"
                else:
                    sheet_pesan = " (gagal menghapus di Google Sheets)"
            else:
                sheet_pesan = " (Google Sheets tidak terkonfigurasi)"
        except Exception as ex:
            sheet_pesan = f" (error Google Sheets: {ex})"
            
        if db_sukses:
            return json.dumps({
                "status": "sukses",
                "pesan": f"Semua riwayat transaksi berhasil dihapus dari database lokal{sheet_pesan}."
            })
        else:
            return json.dumps({
                "status": "gagal",
                "pesan": "Gagal menghapus riwayat transaksi dari database lokal."
            })
    except Exception as e:
        return json.dumps({"status": "error", "pesan": str(e)})


def tool_set_budget(kategori: str, nominal: float) -> str:
    """Menetapkan budget bulanan per kategori."""
    try:
        database.set_budget(kategori, nominal)
        return json.dumps({
            "status": "sukses",
            "pesan": f"Budget untuk kategori '{kategori}' berhasil diatur ke Rp {nominal:,.0f}."
        })
    except Exception as e:
        return json.dumps({"status": "error", "pesan": str(e)})


# ═════════════════════════════════════════════════════════════
# DISPATCHER UTAMA
# ═════════════════════════════════════════════════════════════

# Pemetaan nama tool (sesuai prompts.py) ke fungsi python
MAP_TOOLS = {
    "catat_pengeluaran": tool_catat_pengeluaran,
    "catat_pengeluaran_dari_teks": tool_catat_pengeluaran_dari_teks,
    "baca_teks_pengeluaran": tool_baca_teks_pengeluaran,
    "baca_struk_foto": tool_baca_struk_foto,
    "lihat_transaksi": tool_lihat_transaksi,
    "buat_laporan": tool_buat_laporan,
    "analisis_pengeluaran": tool_analisis_pengeluaran,
    "export_excel": tool_export_excel,
    "hapus_transaksi": tool_hapus_transaksi,
    "hapus_semua_transaksi": tool_hapus_semua_transaksi,
    "set_budget": tool_set_budget
}


def jalankan_tool(nama_tool: str, params: Dict[str, Any]) -> str:
    """
    Dispatcher untuk menjalankan tool berdasarkan nama dan parameter.
    Mengembalikan respons dalam bentuk string text/JSON.
    """
    if nama_tool not in MAP_TOOLS:
        return json.dumps({"error": f"Tool '{nama_tool}' tidak ditemukan."})
        
    fungsi = MAP_TOOLS[nama_tool]
    
    # Normalisasi tipe data parameter agar sesuai dengan tanda tangan fungsi
    # Beberapa LLM mungkin mengirim string angka ("15000") padahal butuh float (15000.0)
    import inspect
    sig = inspect.signature(fungsi)
    params_bersih = {}
    
    for nama_param, param in sig.parameters.items():
        if nama_param in params:
            val = params[nama_param]
            # Konversi jika perlu
            if param.annotation == float or param.annotation == Union[float, int]:
                try:
                    val = float(val)
                except (ValueError, TypeError):
                    pass
            elif param.annotation == int:
                try:
                    val = int(val)
                except (ValueError, TypeError):
                    pass
            params_bersih[nama_param] = val
        elif param.default != inspect.Parameter.empty:
            # Gunakan nilai default jika ada
            params_bersih[nama_param] = param.default
            
    try:
        # Panggil fungsi dengan parameter
        return fungsi(**params_bersih)
    except Exception as e:
        return json.dumps({"error": f"Error saat menjalankan tool {nama_tool}: {e}"})
