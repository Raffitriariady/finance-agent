"""Format expense previews, history, reports, and Excel exports."""

import uuid
from decimal import Decimal
from pathlib import Path

from .validation import rupiah


def _expense_lines(expense, *, detailed):
    is_receipt = expense["sumber"] == "struk"
    validation = expense["validasi"]
    estimated = validation["status"] == "estimasi"
    needs_total = validation["status"] == "perlu_total"
    user_total = validation["status"] == "nominal_pengguna"
    lines = [expense["nama"], f"{expense['tanggal']} · {expense['kategori']}"]
    items = expense["items"]
    # A single item with the same name and amount need not repeat the heading/total.
    simple = (not is_receipt and len(items) == 1 and items[0]["nama"] == expense["nama"]
              and items[0].get("qty") == "1" and items[0].get("subtotal_minor") == expense["total_minor"])
    visible_items = [] if simple and not detailed else items
    for item in visible_items:
        quantity = item.get("qty")
        qty = f" × {quantity}" if quantity is not None and (detailed or quantity != "1") else ""
        subtotal = item.get("subtotal_minor")
        suffix = f" — {rupiah(subtotal)}" if subtotal is not None else ""
        if not suffix and item.get("subtotal_dihitung_minor") is not None:
            suffix = f" — {rupiah(item['subtotal_dihitung_minor'])} (harga × jumlah)"
        if detailed and not suffix:
            suffix = " — subtotal belum diketahui"
        lines.append(f"• {item['nama']}{qty}{suffix}")
        if item.get("harga_minor") is not None and (detailed or quantity not in (None, "1")):
            lines.append(f"  Harga satuan: {rupiah(item['harga_minor'])}")
        if detailed and item.get("nama_asli") and item["nama_asli"] != item["nama"]:
            lines.append(f"  Nama di struk: {item['nama_asli']}")
    if estimated:
        base_label = "Subtotal dari item" if validation.get("dasar_estimasi") == "jumlah_item" else "Subtotal"
        lines.append(f"{base_label}: {rupiah(validation['subtotal_dasar_minor'])}")
    elif needs_total and validation.get("jumlah_item_terbaca_minor"):
        lines.append(f"Subtotal item yang terbaca: {rupiah(validation['jumlah_item_terbaca_minor'])}")
    for component in expense["komponen"]:
        derived = " [dihitung dari persen]" if component["dihitung_dari_persen"] else ""
        treatment = {"tambah": "ditambah", "kurang": "dikurangi", "termasuk": "sudah termasuk"}.get(
            component["perlakuan"], "belum jelas")
        lines.append(f"• {component['label_asli']}: {rupiah(component['nominal_minor'])} ({treatment}){derived}")

    if not needs_total:
        total_label = ("Total dari kamu" if user_total else "Total perkiraan" if estimated
                       else "Total di struk (baca ulang)" if validation.get("total_dari_baca_ulang")
                       else "Total di struk" if is_receipt else "Total")
        lines.append(f"{total_label}: {rupiah(expense['total_minor'])}")
    if estimated:
        lines.append("Baris total akhir tidak terbaca. Ini hasil hitung dari angka yang tersedia.")
    elif needs_total:
        lines.append("Belum cukup untuk menghitung total akhir.")
    elif (user_total and validation.get("total_tercetak_minor") is not None
          and validation["total_tercetak_minor"] != expense["total_minor"]):
        lines.append(f"Total di struk: {rupiah(validation['total_tercetak_minor'])}. Catatan mengikuti nominal dari kamu.")
    elif validation["status"] == "tidak_konsisten":
        calculated = validation["total_kalkulasi_minor"]
        if calculated is not None and calculated != expense["total_minor"]:
            lines.append(f"⚠ Hitungan rincian {rupiah(calculated)}, berbeda dari total di struk.")
        else:
            lines.append("⚠ Ada angka di rincian yang tidak cocok. Coba cek struknya lagi.")
    elif validation["status"] == "belum_terverifikasi" and not detailed:
        lines.append("Sebagian rincian belum bisa dipastikan. Cek lagi sebelum menyimpan.")
    if detailed:
        extraction = expense.get("ekstraksi")
        if extraction:
            lines.append(f"Jumlah baris prediksi: {extraction['menu_items_count']}")
        mode = expense.get("pipeline", {}).get("mode")
        if mode:
            lines.append("Mode foto: " + ("Satu tahap — SS-FT" if mode == "single" else "Dua tahap — SS-FT + Qwen"))
        lines.append(f"Validasi: {validation['status']}")
        if is_receipt and not estimated:
            lines.append(f"Total kalkulasi rincian: {rupiah(validation['total_kalkulasi_minor'])}")
        lines.extend("⚠ " + warning for warning in validation["peringatan"])
    else:
        if expense.get("tanggal_pengganti") and is_receipt:
            lines.append("Tanggal di struk belum terbaca; kupakai tanggal pencatatan.")
        if expense.get("mata_uang_sumber") == "pengaturan_IDR":
            lines.append("Pastikan ini struk rupiah, ya.")
    return "\n".join(lines)


def format_draft(draft, *, detailed=False):
    if draft["status"] != "pending":
        return "Draf ini sudah selesai; tidak ada pencatatan baru."
    if draft["kind"] == "delete":
        payload = draft["payload"]
        count = len(payload["expense_ids"])
        scope = payload.get("scope")
        if scope == "semua":
            scope = "seluruh riwayat"
        label = f" ({scope})" if scope else ""
        lines = [f"Hapus {count} transaksi{label} dengan total {rupiah(payload['total_minor'])}?"]
        preview = payload.get("preview", [])
        for row in preview:
            lines.append(f"• #{row['id']} · {row['tanggal']} · {row['nama']} — {rupiah(row['total_minor'])}")
        if preview and count > len(preview):
            lines.append(f"… dan {count - len(preview)} transaksi lagi.")
        lines.append("\nPenghapusan permanen. Tekan Hapus atau balas “ya hapus” kalau sudah yakin.")
        return "\n".join(lines)
    if change := draft["payload"].get("category_change"):
        return (f"Ubah kategori transaksi #{change['expense_id']} · {change['nama']}?\n\n"
                f"{change['from']} → {change['to']}\nNominal tetap sama.")
    expenses = draft["payload"]["expenses"]
    if len(expenses) == 1:
        expense = expenses[0]
        if expense["sumber"] == "struk":
            intro = "Ini yang terbaca dari strukmu 📸"
        elif len(expense["items"]) > 1:
            intro = "Aku rangkum jadi satu pengeluaran, ya:"
        else:
            intro = "Ini yang akan kucatat:"
    else:
        intro = f"Aku tangkap ada {len(expenses)} pengeluaran terpisah:"
    blocks = [intro, *(_expense_lines(expense, detailed=detailed) for expense in expenses)]
    if len(expenses) > 1:
        blocks.append(f"Total semuanya: {rupiah(sum(expense['total_minor'] for expense in expenses))}")
    if any(expense["validasi"]["status"] == "perlu_total" for expense in expenses):
        blocks.append("Pilih Baca ulang, atau kirim foto lanjutan dengan caption “bagian bawah struk”. "
                      "Kalau tahu nominalnya, ketik “totalnya Rp90.544”.")
    else:
        blocks.append("Belum masuk catatanmu. Mau kusimpan?")
    return "\n\n".join(blocks)


def format_saved(result):
    if result["kind"] == "delete":
        return f"Penghapusan selesai: {result['deleted_count']} transaksi milikmu."
    if result["kind"] == "category_change":
        return f"Kategori transaksi #{result['expense_id']} sudah kuubah ke {result['kategori']} ✅"
    count = len(result["expense_ids"])
    return (f"Sudah kusimpan ✅ {count} transaksi, total {rupiah(result['total_minor'])}.\n"
            f"ID: {', '.join(map(str, result['expense_ids']))}")


def format_history(store, user_id, period="bulan_ini", category=None, *, term=None, rows=None):
    if rows is None:
        rows = store.list_expenses(user_id, period, category=category, limit=10, term=term)
    scope = ("seluruh riwayat" if period == "semua" else period.replace("_", " ")) + (f" — {category}" if category else "")
    if term is not None:
        scope = f"“{term}” di {scope}"
    if not rows:
        if term is not None:
            return f"Aku belum menemukan transaksi yang cocok dengan {scope}."
        return f"Belum ada pengeluaran yang tercatat untuk {scope}."
    return f"Ini catatan pengeluaranmu untuk {scope} (maksimal 10 terbaru):\n\n" + "\n".join(
        f"[{row['id']}] {row['tanggal']} — {row['nama']}: {rupiah(row['total_minor'])}"
        f"{_total_note(row['validation_status'])} ({row['kategori']})"
        for row in rows)


def _total_note(status):
    return {"estimasi": " (perkiraan struk)", "nominal_pengguna": " (nominal dari pengguna)"}.get(status, "")


def format_detail(store, user_id, expense_id):
    row = store.get_expense(user_id, expense_id)
    if row is None:
        return "Transaksi tidak ditemukan pada akunmu."
    return f"Catatan #{row['id']}\n\n" + _expense_lines(row["data"], detailed=True)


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


def export_excel(store, user_id, period, directory, *, category=None):
    """Export every matching transaction and details, without formula injection."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    rows = store.list_expenses(user_id, period, category=category, limit=None)
    workbook = Workbook()
    transactions = workbook.active
    transactions.title = "Transaksi"
    transactions.append(["ID", "Tanggal", "Deskripsi", "Kategori", "Merchant", "Sumber", "Total Pengeluaran", "Validasi"])
    items_sheet = workbook.create_sheet("Rincian Item")
    items_sheet.append(["ID Transaksi", "Baris", "Nama Asli", "Nama Tampilan/Saran", "Qty", "Harga Satuan", "Subtotal",
                        "Subtotal Hitung (jika tidak terbaca)"])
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
                                 money(item.get("harga_minor")), money(item.get("subtotal_minor")),
                                 money(item.get("subtotal_dihitung_minor"))])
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
