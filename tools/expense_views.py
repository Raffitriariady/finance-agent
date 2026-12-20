"""Views share the exact confirmed totals. No legacy database or Sheets imports."""

import uuid
from decimal import Decimal
from pathlib import Path

from tools.expense_validation import rupiah


def format_draft(draft):
    if draft["status"] != "pending":
        return "Draf ini sudah selesai; tidak ada pencatatan baru."
    if draft["kind"] == "delete":
        payload = draft["payload"]
        return (f"Hapus {len(payload['expense_ids'])} transaksi milikmu "
                f"dengan total {rupiah(payload['total_minor'])}?\n"
                "Penghapusan bersifat permanen. Pilih Hapus atau balas ya untuk menyetujui; Batal/tidak untuk membatalkan.")
    expenses = draft["payload"]["expenses"]
    lines = [f"DRAF — {len(expenses)} transaksi, belum disimpan sebagai pengeluaran."]
    for expense in expenses:
        lines.extend(["", expense["nama"], f"Tanggal: {expense['tanggal']}",
                      f"Kategori transaksi: {expense['kategori']}"])
        if expense.get("ekstraksi"):
            lines.append(f"Jumlah baris prediksi: {expense['ekstraksi']['menu_items_count']}")
        for item in expense["items"]:
            qty = f" × {item['qty']}" if item.get("qty") is not None else ""
            lines.append(f"• {item['nama']}{qty}" if expense.get("ekstraksi")
                         else f"• {item['nama']}{qty}: {rupiah(item.get('subtotal_minor'))}")
            if item.get("nama_asli") and item["nama_asli"] != item["nama"]:
                lines.append(f"  Asli: {item['nama_asli']}")
        for component in expense["komponen"]:
            derived = " [dihitung dari persen]" if component["dihitung_dari_persen"] else ""
            lines.append(f"• {component['label_asli']}: {rupiah(component['nominal_minor'])} ({component['perlakuan']}){derived}")
        lines.extend([f"Nominal yang akan dicatat: {rupiah(expense['total_minor'])}",
                      f"Validasi: {expense['validasi']['status']}"])
        if expense["sumber"] == "struk":
            lines.append(f"Total kalkulasi rincian: {rupiah(expense['validasi']['total_kalkulasi_minor'])}")
        lines.extend("⚠ " + warning for warning in expense["validasi"]["peringatan"])
    lines.extend(["", "Konsistensi hitungan bukan jaminan pembacaan benar. Periksa hasil sebelum menyimpan.",
                  "Pilih Simpan/Batal atau balas ya/tidak."])
    return "\n".join(lines)


def format_saved(result):
    if result["kind"] == "delete":
        return f"Penghapusan selesai: {result['deleted_count']} transaksi milikmu."
    return (f"Tersimpan: {len(result['expense_ids'])} transaksi.\n"
            f"ID: {', '.join(map(str, result['expense_ids']))}\n"
            f"Total: {rupiah(result['total_minor'])}.\nGunakan /riwayat atau /detail [id].")


def format_history(store, user_id, period="bulan_ini", category=None):
    rows = store.list_expenses(user_id, period, category=category, limit=10)
    if not rows:
        return "Belum ada transaksi milikmu pada periode/kategori tersebut."
    return "Riwayat transaksi milikmu:\n\n" + "\n".join(
        f"[{row['id']}] {row['tanggal']} — {row['nama']}: {rupiah(row['total_minor'])} ({row['kategori']})"
        for row in rows)


def format_detail(store, user_id, expense_id):
    row = store.get_expense(user_id, expense_id)
    if row is None:
        return "Transaksi tidak ditemukan pada akunmu."
    expense = row["data"]
    preview = format_draft({"status": "pending", "kind": "expense", "payload": {"expenses": [expense]}})
    return (preview.replace("DRAF — 1 transaksi, belum disimpan sebagai pengeluaran.", f"TRANSAKSI TERSIMPAN [{row['id']}]")
            .replace("Nominal yang akan dicatat:", "Nominal tersimpan:")
            .replace("Periksa hasil sebelum menyimpan.", "")
            .replace("Pilih Simpan/Batal atau balas ya/tidak.", ""))


def make_report(store, user_id, period="bulan_ini"):
    summary = store.summary(user_id, period)
    lines = [f"Laporan pengeluaran — {period.replace('_', ' ')}",
             f"Jumlah transaksi: {summary['jumlah_transaksi']}",
             f"Total: {rupiah(summary['total_minor'])}", "", "Per kategori transaksi:"]
    for category, amount in sorted(summary["per_kategori"].items(), key=lambda pair: pair[1], reverse=True):
        lines.append(f"• {category}: {rupiah(amount)}")
    if not summary["per_kategori"]:
        lines.append("Belum ada transaksi.")
    return "\n".join(lines)


def export_excel(store, user_id, period, directory):
    """Export every matching transaction and details, without formula injection."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    rows = store.list_expenses(user_id, period, limit=None)
    workbook = Workbook()
    transactions = workbook.active
    transactions.title = "Transaksi"
    transactions.append(["ID", "Tanggal", "Deskripsi", "Kategori", "Merchant", "Sumber", "Total Pengeluaran", "Validasi"])
    items_sheet = workbook.create_sheet("Rincian Item")
    items_sheet.append(["ID Transaksi", "Baris", "Nama Asli", "Nama Normalisasi", "Qty", "Harga Satuan", "Subtotal"])
    components_sheet = workbook.create_sheet("Komponen Biaya")
    components_sheet.append(["ID Transaksi", "Label Asli", "Jenis", "Nominal", "Perlakuan"])

    def money(value):
        return None if value is None else Decimal(value) / 100

    def append(sheet, values):
        sheet.append(values)
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"

    for row in rows:
        append(transactions, [row["id"], row["tanggal"], row["nama"], row["kategori"], row["merchant"],
                              row["sumber"], money(row["total_minor"]), row["validation_status"]])
        for index, item in enumerate(row["data"]["items"], 1):
            append(items_sheet, [row["id"], index, item.get("nama_asli"), item["nama"], item.get("qty"),
                                 money(item.get("harga_minor")), money(item.get("subtotal_minor"))])
        for component in row["data"]["komponen"]:
            append(components_sheet, [row["id"], component["label_asli"], component["jenis"],
                                      money(component["nominal_minor"]), component["perlakuan"]])
    append(transactions, [None, None, "TOTAL", None, None, None, money(sum(row["total_minor"] for row in rows))])
    for sheet in workbook:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = min(60, max(15, max(len(str(c.value or "")) for c in column) + 2))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"pengeluaran_{uuid.uuid4().hex}.xlsx"
    workbook.save(path)
    workbook.close()
    return path
