# -*- coding: utf-8 -*-
"""
tools/export.py
─────────────────────────────────────────────────────────
Mengekspor data transaksi dari database SQLite ke format Excel (.xlsx)
menggunakan openpyxl dengan styling profesional.
─────────────────────────────────────────────────────────
"""

import os
import sys
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import database

# ── KONFIGURASI PATH ──────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT_DIR = os.path.join(BASE_DIR, "exports")


def export_ke_excel(periode: str = "bulan_ini") -> str:
    """
    Ekstrak transaksi dari database berdasarkan periode dan ekspor ke Excel.
    Mengembalikan path file Excel yang dihasilkan.
    """
    # 1. Ambil data dari database
    # Gunakan limit besar karena ini untuk export
    transaksi_list = database.lihat_transaksi(periode, limit=1000)
    
    # 2. Buat workbook dan sheet
    wb = Workbook()
    ws = wb.active
    ws.title = "Riwayat Keuangan"
    
    # Aktifkan gridlines
    ws.views.sheetView[0].showGridLines = True
    
    # 3. Definisikan Style
    font_judul = Font(name="Segoe UI", size=16, bold=True, color="1B365D")
    font_subjudul = Font(name="Segoe UI", size=10, italic=True, color="555555")
    font_header = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    font_data = Font(name="Segoe UI", size=11)
    font_total = Font(name="Segoe UI", size=11, bold=True, color="1B365D")
    
    fill_header = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    fill_total = PatternFill(start_color="F2F4F8", end_color="F2F4F8", fill_type="solid")
    
    border_tipis = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )
    border_total = Border(
        top=Side(style='thin', color='1B365D'),
        bottom=Side(style='double', color='1B365D')
    )
    
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")
    
    # 4. Tulis Judul Laporan
    display_periode = {
        "hari_ini": "Hari Ini",
        "kemarin": "Kemarin",
        "minggu_ini": "Minggu Ini",
        "bulan_ini": "Bulan Ini",
        "semua": "Semua Periode"
    }.get(periode, periode)
    
    ws["A1"] = "LAPORAN TRANSAKSI PENGELUARAN"
    ws["A1"].font = font_judul
    
    waktu_cetak = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    ws["A2"] = f"Periode: {display_periode}  |  Diekspor pada: {waktu_cetak}"
    ws["A2"].font = font_subjudul
    
    # Baris kosong
    ws.append([])
    
    # 5. Header Tabel
    headers = [
        "ID", 
        "Tanggal", 
        "Nama Item / Pengeluaran", 
        "Kategori", 
        "Harga Satuan", 
        "Jumlah (Qty)", 
        "Total Pengeluaran", 
        "Toko / Merchant", 
        "Sumber", 
        "Catatan"
    ]
    ws.append(headers)
    
    header_row = 4
    for col_idx, header in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=col_idx)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_center
        cell.border = border_tipis
    
    # Set tinggi baris header
    ws.row_dimensions[header_row].height = 28
    
    # 6. Tulis Data Transaksi
    row_start = 5
    for item in transaksi_list:
        row_data = [
            item["id"],
            item["tanggal"],
            item["nama"],
            item["kategori"],
            item["harga"],
            item["qty"],
            item["total"],
            item["merchant"] if item["merchant"] else "-",
            item["sumber"].upper(),
            item["catatan"] if item["catatan"] else ""
        ]
        ws.append(row_data)
        
        current_row = ws.max_row
        ws.row_dimensions[current_row].height = 20
        
        # Beri border & styling per sel
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=current_row, column=col_idx)
            cell.font = font_data
            cell.border = border_tipis
            
            # Alignment & Format Angka khusus
            if col_idx in [1, 2, 9]:  # ID, Tanggal, Sumber
                cell.alignment = align_center
            elif col_idx in [5, 7]:   # Harga Satuan, Total
                cell.alignment = align_right
                cell.number_format = '#,##0' # Format ribuan Rupiah
            elif col_idx == 6:        # Qty
                cell.alignment = align_center
                cell.number_format = '0.##'
            else:
                cell.alignment = align_left
                
    row_end = ws.max_row
    
    # 7. Tambahkan Baris Total (Jika ada data)
    if len(transaksi_list) > 0:
        total_row = row_end + 1
        ws.row_dimensions[total_row].height = 24
        
        # Merge cell untuk label "TOTAL"
        ws.merge_cells(start_row=total_row, start_column=1, end_row=total_row, end_column=6)
        cell_label = ws.cell(row=total_row, column=1)
        cell_label.value = "TOTAL PENGELUARAN"
        cell_label.font = font_total
        cell_label.alignment = align_right
        cell_label.fill = fill_total
        
        # Tulis rumus SUM di kolom Total
        cell_sum = ws.cell(row=total_row, column=7)
        cell_sum.value = f"=SUM(G{row_start}:G{row_end})"
        cell_sum.font = font_total
        cell_sum.alignment = align_right
        cell_sum.number_format = '#,##0'
        cell_sum.fill = fill_total
        
        # Beri border total ke seluruh kolom di baris total
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=total_row, column=col_idx)
            c.border = border_total
            if col_idx > 7:
                c.fill = fill_total
    
    # 8. Auto-adjust lebar kolom
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        
        # Cek baris 4 ke bawah saja untuk menentukan lebar kolom agar baris judul tidak mengacaukan lebar
        for cell in col[3:]:
            val = str(cell.value or '')
            # formatting currency string mockup length
            if cell.column in [5, 7] and isinstance(cell.value, (int, float)):
                val = f"Rp {cell.value:,.0f}"
            if len(val) > max_len:
                max_len = len(val)
                
        # Tambahkan padding
        ws.column_dimensions[col_letter].width = max(max_len + 3, 12)
        
    # Lebar khusus untuk kolom deskripsi barang
    ws.column_dimensions['C'].width = 30
    
    # 9. Simpan file ke folder exports/
    os.makedirs(EXPORT_DIR, exist_ok=True)
    filename = f"laporan_keuangan_{periode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    filepath = os.path.join(EXPORT_DIR, filename)
    
    wb.save(filepath)
    wb.close()
    
    return filepath


# ─────────────────────────────────────────────────────────────
# TEST MANUAL
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Test Export to Excel ===\n")
    
    try:
        path = export_ke_excel("hari_ini")
        print("SUCCESS: Berhasil membuat file Excel!")
        print(f"Path file: {path}")
        print(f"Ukuran   : {os.path.getsize(path)} bytes")
    except Exception as e:
        print(f"ERROR: {e}")
