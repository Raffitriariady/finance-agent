"""Single-stage SS-FT adapter; no LLM interpretation or research imports.

The prompt and CORD-style field selection follow the frozen thesis protocol
(skripsi/receipt_experiment/protocol.py and metrics.py). Application monetary
validation is deliberately stricter than metric normalization: do not strip
arbitrary text into an amount or invent financial detail from three attributes.
"""

import copy
import json
import re
from decimal import Decimal

from tools.expense_validation import build_receipt_expense, money_minor


SSFT_PROMPT = ("Extract the receipt from the image into a structured JSON. "
               "Your output should contain ONLY correct JSON!")


def _reject(value):
    raise ValueError("JSON tidak valid.")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Kunci JSON berulang.")
        result[key] = value
    return result


def parse_object(text):
    """Allow fences/explanatory wrappers, but no JSON repair or Python literals."""
    decoder = json.JSONDecoder(parse_constant=_reject, object_pairs_hook=_unique_keys)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Keluaran SS-FT kosong.")
    try:
        # Do not skip a broken/error outer object and accept one of its children.
        start = text.index("{")
        value, _ = decoder.raw_decode(text[start:])
        if isinstance(value, dict) and value and not value.get("error"):
            return value
    except ValueError:
        pass
    raise ValueError("SS-FT tidak menghasilkan objek JSON yang dapat digunakan.")


def _scalar(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, list):
        return next((v for x in value if (v := _scalar(x)) not in (None, "")), None)
    return value if isinstance(value, (str, int, float)) else None


def _total(obj):
    for key in ("total_price", "grand_total", "total_amount", "total_sales", "total"):
        value = obj.get(key)
        value = _total(value) if isinstance(value, dict) else _scalar(value)
        if value not in (None, ""):
            return value
    for value in obj.values():
        if isinstance(value, dict):
            found = _total(value)
            if found not in (None, ""):
                return found
    return None


def _names_and_count(obj):
    if "item_names" in obj:
        names = obj["item_names"]
        names = [names] if isinstance(names, str) else names
        if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("Daftar nama item SS-FT tidak valid.")
        return [n.strip() for n in names], obj.get("menu_items_count", len(names))
    for key in ("menu", "items", "item"):
        if key not in obj:
            continue
        rows = obj[key]
        rows = [rows] if isinstance(rows, dict) else rows
        if not isinstance(rows, list):
            raise ValueError("Daftar menu SS-FT tidak valid.")
        names = []
        for row in rows:
            name = row if isinstance(row, str) else None
            if isinstance(row, dict):
                for name_key in ("nm", "name", "description", "item_name", "product_name"):
                    if name_key in row:
                        name = row[name_key]
                        if isinstance(name, list) and all(isinstance(x, str) for x in name):
                            name = " ".join(name)
                        break
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Nama salah satu baris SS-FT tidak terbaca; coba foto lebih jelas.")
            names.append(name.strip())
        return names, obj.get("menu_items_count", len(rows))
    for value in obj.values():
        if isinstance(value, dict):
            found = _names_and_count(value)
            if found is not None:
                return found
    return None


def canonical_total(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Total akhir tidak terbaca; draf tidak dibuat.")
    if isinstance(value, (int, float)):
        result = str(value)
    elif isinstance(value, str):
        raw = re.sub(r"^(?:rp\.?|idr)\s*", "", value.strip(), flags=re.I).strip()
        # CORD commonly prints 156,000 or 156.000. Require valid grouping;
        # arbitrary characters, signs, two amounts, and malformed groups fail.
        if re.fullmatch(r"\d+", raw):
            result = raw
        elif re.fullmatch(r"\d+[.,]\d{1,2}", raw):
            result = raw.replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", raw):
            result = raw.replace(",", "")
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", raw):
            result = raw.replace(".", "").replace(",", ".")
        else:
            raise ValueError("Format total SS-FT tidak dapat dipastikan; draf tidak dibuat.")
    else:
        raise ValueError("Total SS-FT bukan angka yang valid.")
    if money_minor(result, "Total SS-FT") <= 0:
        raise ValueError("Total akhir harus lebih besar dari nol.")
    return result


def build_ssft_expense(raw, *, currency, today=None):
    if currency != "IDR":
        raise ValueError("Profil SS-FT memerlukan FINANCE_RECEIPT_CURRENCY=IDR untuk data uji rupiah yang diketahui.")
    if not isinstance(raw, dict) or raw.get("error"):
        raise ValueError("Keluaran SS-FT tidak valid.")
    for key in ("mata_uang", "currency"):
        if raw.get(key) not in (None, "", "IDR", "Rp", "rupiah"):
            raise ValueError("Mata uang keluaran model berbeda dari profil uji IDR; draf tidak dibuat.")
    fields = _names_and_count(raw)
    if fields is None:
        raise ValueError("Daftar item SS-FT tidak tersedia; draf tidak dibuat.")
    names, count = fields
    if not names or len(names) > 200 or any(len(n) > 500 for n in names):
        raise ValueError("Jumlah/panjang nama item SS-FT tidak didukung.")
    if isinstance(count, bool) or not re.fullmatch(r"\d+(?:\.0+)?", str(count)):
        raise ValueError("Jumlah baris SS-FT tidak valid.")
    count = int(Decimal(str(count)))
    total = canonical_total(_total(raw))
    mapped = {"mata_uang": currency, "total": total, "tanggal": None, "merchant": None,
              "subtotal": None, "rincian_lengkap": False, "komponen": [],
              "items": [{"nama_asli_struk": name, "qty": None, "harga_satuan": None,
                         "subtotal": None} for name in names]}
    expense = build_receipt_expense(mapped, today=today)
    expense["asli"] = copy.deepcopy(raw)
    expense["ekstraksi"] = {"total_price": total, "item_names": names, "menu_items_count": count}
    expense["mata_uang_sumber"] = "konfigurasi_operator_IDR"
    warnings = expense["validasi"]["peringatan"]
    warnings.insert(0, "IDR berasal dari konfigurasi uji, bukan deteksi mata uang. Pastikan struk rupiah sebelum menyimpan.")
    warnings.append("SS-FT hanya dipetakan ke total, nama, dan jumlah baris. Harga item, pajak/diskon, merchant, dan tanggal tidak diverifikasi.")
    if count != len(names):
        warnings.append("Jumlah baris prediksi berbeda dari banyak nama; duplikat dipertahankan, tidak dikoreksi otomatis.")
    return expense
