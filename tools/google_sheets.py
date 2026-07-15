# -*- coding: utf-8 -*-
"""
tools/google_sheets.py
─────────────────────────────────────────────────────────
Mengintegrasikan FinBot dengan Google Sheets.
Menyimpan transaksi yang telah berhasil dicatat ke spreadsheet online.
─────────────────────────────────────────────────────────
"""

import os
import gspread
from google.oauth2.service_account import Credentials
from datetime import datetime
from typing import List, Dict, Any

# Load environment variables (akan di-load oleh main.py / dotenv)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CREDENTIALS_PATH_ENV = os.getenv("GOOGLE_SHEETS_CREDENTIALS_PATH", "credentials.json")
if not os.path.isabs(CREDENTIALS_PATH_ENV):
    CREDENTIALS_PATH = os.path.join(BASE_DIR, CREDENTIALS_PATH_ENV)
else:
    CREDENTIALS_PATH = CREDENTIALS_PATH_ENV
SHEET_ID = os.getenv("GOOGLE_SHEET_ID")


def dapatkan_worksheet() -> Any:
    """
    Melakukan autentikasi menggunakan service account dan mengembalikan worksheet pertama.
    Akan membuat header kolom jika sheet masih kosong.
    """
    if not SHEET_ID or SHEET_ID == "your_google_sheet_id_here":
        raise ValueError("GOOGLE_SHEET_ID belum diatur dengan benar di file .env!")
        
    if not os.path.exists(CREDENTIALS_PATH):
        raise FileNotFoundError(
            f"File kredensial Google Sheets tidak ditemukan di: {CREDENTIALS_PATH}\n"
            "Harap letakkan file JSON credentials Anda di root folder dan konfigurasikan .env."
        )

    # Definisikan scope akses
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive"
    ]

    # Load credentials & authenticate
    creds = Credentials.from_service_account_file(CREDENTIALS_PATH, scopes=scopes)
    client = gspread.authorize(creds)

    # Buka spreadsheet berdasarkan ID
    spreadsheet = client.open_by_key(SHEET_ID)
    
    # Pilih sheet pertama (default)
    worksheet = spreadsheet.get_worksheet(0)
    
    # Periksa apakah sheet masih kosong, jika ya buat header kolom
    try:
        values = worksheet.get_all_values()
    except Exception:
        values = []
        
    if not values or len(values) == 0:
        # Tulis baris header
        header = [
            "Tanggal", 
            "Nama Barang", 
            "Harga Satuan", 
            "QTY", 
            "Total", 
            "Kategori", 
            "Merchant", 
            "Sumber", 
            "Waktu Catat"
        ]
        worksheet.append_row(header)
        
    return worksheet


def ekspor_transaksi_ke_sheet(
    items: List[Dict[str, Any]], 
    tanggal: str, 
    merchant: str = None, 
    sumber: str = "struk"
) -> bool:
    """
    Menyimpan list transaksi ke Google Sheet secara real-time.
    
    Args:
        items: List of dict [{nama, harga, qty, kategori_saran/kategori, catatan}]
        tanggal: string format "YYYY-MM-DD"
        merchant: nama toko/merchant (opsional)
        sumber: "struk" atau "teks"
        
    Returns:
        bool: True jika berhasil, False jika gagal.
    """
    # Cek kelengkapan konfigurasi untuk mencegah crash
    if not SHEET_ID or SHEET_ID == "your_google_sheet_id_here":
        print("[GOOGLE SHEETS] GOOGLE_SHEET_ID belum diatur di .env. Sinkronisasi dilewati.")
        return False
        
    if not os.path.exists(CREDENTIALS_PATH):
        print(f"[GOOGLE SHEETS] File kredensial {CREDENTIALS_PATH} tidak ditemukan. Sinkronisasi dilewati.")
        return False

    try:
        worksheet = dapatkan_worksheet()
        if not worksheet:
            return False
            
        rows_to_append = []
        waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        for item in items:
            nama = item.get("nama", "Tidak diketahui")
            harga_raw = item.get("harga")
            qty_raw = item.get("qty")
            total_raw = item.get("total")
            
            harga = float(harga_raw) if harga_raw is not None else 0.0
            qty = float(qty_raw) if qty_raw is not None else 1.0
            total = float(total_raw) if total_raw is not None else (harga * qty)
            
            # Kategori
            kategori = item.get("kategori_saran", item.get("kategori", "Lain-lain"))
            
            # Format row data sesuai dengan header kolom
            row = [
                tanggal,
                nama,
                harga,
                qty,
                total,
                kategori,
                merchant or "-",
                sumber,
                waktu_sekarang
            ]
            rows_to_append.append(row)
            
        # Append all rows at once to optimize API calls and speed
        worksheet.append_rows(rows_to_append, value_input_option="USER_ENTERED")
        print(f"[GOOGLE SHEETS] Berhasil mengekspor {len(rows_to_append)} baris ke sheet.")
        return True
    except Exception as e:
        print(f"[GOOGLE SHEETS] Gagal mengekspor transaksi ke sheet: {e}")
        return False


def hapus_semua_di_sheet() -> bool:
    """
    Menghapus seluruh baris transaksi di Google Sheet kecuali header (baris 1).
    Mengembalikan True jika berhasil.
    """
    # Cek kelengkapan konfigurasi
    if not SHEET_ID or SHEET_ID == "your_google_sheet_id_here":
        return False
        
    if not os.path.exists(CREDENTIALS_PATH):
        return False

    try:
        worksheet = dapatkan_worksheet()
        if not worksheet:
            return False
            
        # Ambil semua data di worksheet
        values = worksheet.get_all_values()
        if len(values) > 1:
            # Hapus baris dari baris ke-2 hingga terakhir (row index di gspread adalah 1-indexed)
            worksheet.delete_rows(2, len(values))
            print(f"[GOOGLE SHEETS] Berhasil menghapus {len(values) - 1} baris transaksi di sheet.")
        return True
    except Exception as e:
        print(f"[GOOGLE SHEETS] Gagal menghapus data di sheet: {e}")
        return False
