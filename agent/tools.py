"""User-scoped ReAct tools. Recording tools prepare drafts, never commit them.

The trusted ToolContext is supplied by Telegram and is deliberately not part of
any model-facing tool signature. Legacy database/Sheets modules are not imported.
"""

import inspect
import json

from tools.expense_service import current_context
from tools.expense_validation import CATEGORIES, money_minor
from tools.expense_views import format_draft, make_report


def tool_catat_pengeluaran(items, kategori="Lain-lain", tanggal=None,
                           catatan=None, sumber="teks", merchant=None):
    context = current_context()
    if sumber != "teks":
        raise ValueError("Foto hanya dapat diproses melalui handler foto aplikasi.")
    draft = context.service.stage_structured_text(
        context.user_id, items, context.request_key, tanggal=tanggal, kategori=kategori)
    return format_draft(draft)


def tool_catat_pengeluaran_dari_teks(teks):
    context = current_context()
    draft = context.service.stage_text(context.user_id, teks, context.request_key)
    return format_draft(draft)


def tool_lihat_transaksi(periode="hari_ini", kategori=None, limit=10):
    context = current_context()
    rows = context.service.store.list_expenses(context.user_id, periode, category=kategori, limit=int(limit))
    # Keep the agent's existing JSON display contract; calculations use integer
    # minor units in the store, not these presentation-only numeric values.
    return json.dumps([{
        "id": row["id"], "nama": row["nama"], "tanggal": row["tanggal"],
        "total": row["total_minor"] / 100, "total_minor": row["total_minor"], "kategori": row["kategori"],
        "merchant": row["merchant"], "sumber": row["sumber"],
    } for row in rows], ensure_ascii=False)


def tool_buat_laporan(periode="hari_ini", format="singkat"):
    context = current_context()
    return make_report(context.service.store, context.user_id, periode)


def tool_analisis_pengeluaran(pertanyaan, periode="bulan_ini"):
    # Deterministic summary is the supported v2 baseline. No second unbounded
    # inference over private records, or reuse of globally shared legacy data.
    return tool_buat_laporan(periode)


def tool_export_excel(periode="bulan_ini"):
    current_context()
    return "Gunakan /export untuk bulan ini atau /export_semua untuk menerima berkas Excel milikmu."


def tool_hapus_transaksi(id_transaksi):
    current_context()
    return f"Gunakan /hapus {int(id_transaksi)} untuk memeriksa dan mengonfirmasi penghapusan."


def tool_hapus_semua_transaksi():
    current_context()
    return "Gunakan /hapus_semua untuk memeriksa dan mengonfirmasi penghapusan data milikmu."


def tool_set_budget(kategori, nominal):
    context = current_context()
    if kategori not in CATEGORIES:
        raise ValueError("Kategori tidak dikenali. Gunakan /kategori.")
    context.service.store.set_budget(context.user_id, kategori, money_minor(nominal, "Budget"))
    return "Budget kategori milikmu berhasil diperbarui."


MAP_TOOLS = {
    "catat_pengeluaran": tool_catat_pengeluaran,
    "catat_pengeluaran_dari_teks": tool_catat_pengeluaran_dari_teks,
    "lihat_transaksi": tool_lihat_transaksi,
    "buat_laporan": tool_buat_laporan,
    "analisis_pengeluaran": tool_analisis_pengeluaran,
    "export_excel": tool_export_excel,
    "hapus_transaksi": tool_hapus_transaksi,
    "hapus_semua_transaksi": tool_hapus_semua_transaksi,
    "set_budget": tool_set_budget,
}


def jalankan_tool(nama_tool, params):
    """Reject unexpected identity/confirmation parameters, rather than ignoring them."""
    try:
        current_context()
        if nama_tool not in MAP_TOOLS:
            raise ValueError("Tool tidak tersedia.")
        if not isinstance(params, dict):
            raise ValueError("Parameter tool harus berupa objek.")
        function = MAP_TOOLS[nama_tool]
        signature = inspect.signature(function)
        signature.bind(**params)
        return function(**params)
    except (ValueError, TypeError) as exc:
        # Validation messages contain no model output, secret values, or raw data.
        return json.dumps({"error": str(exc)}, ensure_ascii=False)
    except Exception:
        return json.dumps({"error": "Tool gagal diproses. Tidak ada konfirmasi penyimpanan baru."})
