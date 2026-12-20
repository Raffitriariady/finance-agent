"""Rich single-stage receipt extraction with optional, non-financial enrichment."""

import copy
import hashlib
import io
import json
import os
import re
from datetime import date
from decimal import Decimal
from time import perf_counter
from pathlib import Path

from .. import models, VERSION
from ..agent.prompts import RECEIPT_PROMPT, LABEL_PROMPT, TEXT_PROMPT
from .validation import build_receipt_expense, build_text_expenses, CATEGORIES, money_minor

OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024}
USER_MONEY = r"(?:rp\.?\s*|idr\s*)?\d{1,18}(?:[.,]\d{1,18}){0,6}(?:\s*(?:ribu|rb|k|juta|jt|rupiah))?"
_MONEY_MULTIPLIERS = {"rb": 1000, "ribu": 1000, "k": 1000, "jt": 1000000, "juta": 1000000}
MEAL_LIST = re.compile(
    r"(?:(hari ini|tadi|kemarin lusa|kemarin)\s+)?(?:aku\s+)?(?:habis\s+)?"
    r"(makan (?:siang|malam|pagi)|sarapan)\s*:?\s+(.+)", re.I
)
PRICED_ITEM = re.compile(
    r"([^\W\d_]+(?:[ '\-]+[^\W\d_]+)*?)\s+(?:rp\.?\s*)?"
    r"(\d+(?:[.,]\d+)*)(?:\s*(rb|ribu|k|jt|juta|rupiah))?", re.I
)
MEAL_ITEM = re.compile(
    r"^(?:nasi|mi|mie|bihun|kwetiau|soto|bakso|ayam|rendang|ikan|sayur|tempe|tahu|roti|sate|"
    r"es|teh|kopi|jus|susu|air mineral|gorengan|sambal|kerupuk|pasta)\b", re.I
)
PURCHASE_MARKERS = re.compile(
    r"\b(?:beli|bayar|pesan|parkir|ojek|transport|lalu|terus|setelah|total|"
    r"makan|sarapan|siang|malam|pagi|sore|hari|kemarin|besok|porsi|gelas|masing-masing|"
    r"atau|bukan|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|belas)\b", re.I
)


def _invalid(_):
    raise ValueError("JSON mengandung angka tidak valid.")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Kunci JSON berulang.")
        result[key] = value
    return result


def parse_object(text):
    if not isinstance(text, str) or not text.strip() or "<think>" in text:
        raise ValueError("Model belum mengembalikan JSON yang bisa digunakan.")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.I)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    if stripped.startswith("["):
        raise ValueError("Keluaran harus satu objek, bukan daftar struk.")
    try:
        start = text.index("{")
        obj, _ = json.JSONDecoder(parse_constant=_invalid, object_pairs_hook=_unique).raw_decode(text[start:])
        if not isinstance(obj, dict) or not obj or obj.get("error"):
            raise ValueError()
        return obj
    except (ValueError, RecursionError):
        raise ValueError("Keluaran model tidak valid. Coba kirim foto lebih jelas atau tulis pengeluarannya.") from None


def image_bytes(source, *, footer=False):
    from PIL import Image, ImageOps
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Foto melebihi 20 MB.")
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Perkecil foto sampai di bawah 25 megapiksel.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        if footer:
            image = image.crop((0, image.height * 45 // 100, image.width, image.height))
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=85)
        return output.getvalue()


def scalar(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, list):
        values = [scalar(x) for x in value]
        values = [x for x in values if x not in (None, "")]
        # Different monetary values must never be silently collapsed.
        if len({str(v) for v in values}) > 1:
            return None
        return values[0] if values else None
    return value if isinstance(value, (str, int, float)) else None


def amount(value, *, signed=False):
    value = scalar(value)
    if value is None:
        raise ValueError("Nominal tidak terbaca.")
    raw = str(value).strip()
    raw = re.sub(r"^(?:rp\.?|idr)\s*", "", raw, flags=re.I).strip()
    negative = raw.startswith("-")
    if negative:
        if not signed:
            raise ValueError("Nominal tidak boleh negatif.")
        raw = raw[1:].strip()
    if isinstance(value, (int, float)):
        canonical = raw
    elif re.fullmatch(r"\d+", raw):
        canonical = raw
    elif re.fullmatch(r"\d+[.,]\d{1,2}", raw):
        canonical = raw.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", raw):
        canonical = raw.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", raw):
        canonical = raw.replace(".", "").replace(",", ".")
    else:
        raise ValueError("Format nominal ambigu atau tidak valid.")
    canonical = ("-" if negative else "") + canonical
    money_minor(canonical, signed=signed)
    return canonical


def optional_amount(value, label, warnings, *, signed=False):
    if value in (None, ""):
        return None
    try:
        return amount(value, signed=signed)
    except ValueError:
        warnings.append(f"{label} belum pasti; tidak digunakan untuk perhitungan.")
        return None


def user_amount(text):
    """Parse a single, explicitly supplied rupiah amount without a model."""
    if not re.fullmatch(USER_MONEY, text, re.I):
        raise ValueError("Ketik satu nominal rupiah, misalnya Rp90.544 atau 500 ribu.")
    number = re.sub(r"^(?:rp\.?|idr)\s*", "", text.casefold())
    match = re.fullmatch(r"([\d.,]+)\s*(ribu|rb|k|juta|jt|rupiah)?", number)
    digits, suffix = match.groups()
    if suffix in _MONEY_MULTIPLIERS:
        if not re.fullmatch(r"\d+(?:[.,]\d{1,2})?", digits):
            raise ValueError("Gunakan satu format nominal, misalnya 1,5 juta atau Rp1.500.000.")
        digits = str(Decimal(digits.replace(",", ".")) * _MONEY_MULTIPLIERS[suffix])
    value = money_minor(amount(digits))
    if not value:
        raise ValueError("Nominal harus lebih besar dari nol.")
    return value


def _first(obj, keys):
    for key in keys:
        if key in obj and obj[key] not in (None, ""):
            return obj[key]
    return None


def _node(raw):
    for key in ("gt_parse", "receipt", "data"):
        if isinstance(raw.get(key), dict):
            return _node(raw[key])
    return raw


def _currency_conflict(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("currency", "mata_uang") and child not in (None, ""):
                if not isinstance(child, str) or child.strip().casefold().rstrip(".") not in ("idr", "rp", "rupiah"):
                    return True
            if _currency_conflict(child):
                return True
    elif isinstance(value, list):
        return any(_currency_conflict(child) for child in value)
    return False


def _printed_total(node):
    keys = ("total_price", "grand_total", "total_amount")
    candidates = [node.get(key) for key in (*keys, "total_sales")]
    total = node.get("total")
    if isinstance(total, dict):
        candidates.extend(total.get(key) for key in keys)
    else:
        candidates.append(total)
    readable = []
    for value in candidates:
        if value in (None, []) or (isinstance(value, str) and value.strip().casefold() in
                                   {"", "-", "?", "n/a", "null", "tidak terbaca", "unknown", "unreadable"}):
            continue
        try:
            normalized = amount(value)
            minor = money_minor(normalized)
            if minor <= 0:
                raise ValueError()
        except ValueError:
            raise ValueError("Nominal total di struk belum jelas. Coba foto ulang bagian bawah struknya.") from None
        readable.append((minor, normalized, value))
    if len({minor for minor, _, _ in readable}) > 1:
        raise ValueError("Ada dua angka total yang berbeda. Coba foto ulang bagian bawah struknya.")
    return (readable[0][1], readable[0][2]) if readable else (None, None)


def map_receipt(raw, *, allow_partial=False):
    """Explicit CORD/canonical mappings, no regex stripping arbitrary amounts."""
    if not isinstance(raw, dict) or raw.get("error") or _currency_conflict(raw):
        raise ValueError("Struk tidak valid atau mata uangnya bukan rupiah.")
    node = _node(raw)
    warnings = []
    blocked_estimate = False
    try:
        total, grand = _printed_total(node)
    except ValueError as exc:
        if not allow_partial:
            raise
        total = grand = None
        blocked_estimate = True
        warnings.append(str(exc))
    sub = node.get("sub_total", {})
    sub = sub if isinstance(sub, dict) else {}
    subtotal_value = _first(node, ("subtotal", "subtotal_price"))
    if subtotal_value is None:
        subtotal_value = sub.get("subtotal_price")
    subtotal = optional_amount(subtotal_value, "Subtotal struk", warnings)
    currency_amount = grand if total is not None else subtotal_value
    explicit_currency = scalar(_first(node, ("mata_uang", "currency")))
    if (isinstance(explicit_currency, str) and explicit_currency.strip().casefold().rstrip(".") in ("idr", "rp", "rupiah")) or (
            isinstance(currency_amount, str) and re.match(r"^(rp\.?|idr)\s*\d", currency_amount.strip(), re.I)):
        currency_source = "pembacaan_model"
    elif os.getenv("FINBOT_DEFAULT_CURRENCY", "") == "IDR":
        currency_source = "pengaturan_IDR"
        warnings.append("IDR memakai pengaturan aplikasi, bukan deteksi mata uang. Pastikan struk rupiah.")
    else:
        raise ValueError("Mata uang belum jelas. Konfigurasikan IDR hanya untuk struk rupiah yang kamu kenal.")
    cord = "menu" in node
    rows = _first(node, ("menu", "items", "item", "item_names"))
    if rows is None and total is None and subtotal is not None:
        rows = []
    rows = [rows] if isinstance(rows, (str, dict)) else rows
    if not isinstance(rows, list) or len(rows) > 200:
        raise ValueError("Daftar item struk tidak valid atau terlalu panjang.")
    items = []
    for i, row in enumerate(rows):
        row = {"nm": row} if isinstance(row, str) else row
        if not isinstance(row, dict):
            raise ValueError("Baris item tidak valid.")
        name = _first(row, ("nm", "nama_asli_struk", "name", "nama", "item_name", "description"))
        if isinstance(name, list) and all(isinstance(x, str) for x in name):
            name = " ".join(name)
        if not isinstance(name, str) or not name.strip() or len(name) > 500:
            raise ValueError("Nama salah satu item belum jelas; coba foto lebih dekat.")
        qty = scalar(_first(row, ("cnt", "qty", "quantity")))
        if qty is not None:
            match = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(?:pcs|pc|buah|porsi|x)?", str(qty).strip(), re.I)
            qty = match.group(1).replace(",", ".") if match else None
            if qty is None or Decimal(qty) <= 0:
                qty = None
                warnings.append(f"Kuantitas baris {i + 1} belum jelas; tidak diasumsikan satu.")
        unit = optional_amount(_first(row, ("unitprice", "unit_price", "harga_satuan")),
                               f"Harga satuan baris {i + 1}", warnings)
        line = _first(row, ("subtotal", "line_total", "total_price"))
        if line is None and cord:
            line = row.get("price")  # CORD price is a menu-line amount, not unit price.
        elif line is None and row.get("price") is not None:
            warnings.append(f"Kolom price baris {i + 1} ambigu; bukan otomatis harga satuan/subtotal.")
        line = optional_amount(line, f"Subtotal baris {i + 1}", warnings)
        items.append({"nama_asli_struk": name.strip(), "qty": qty,
                      "harga_satuan": unit, "subtotal": line})
    cord_fees = {
        "tax_price": ("pajak", "Pajak", "tambah"),
        "service_price": ("layanan", "Layanan", "tambah"),
        "discount_price": ("diskon", "Diskon", "kurang"),
        "othersvc_price": ("lainnya", "Biaya lain", "tidak_diketahui"),
    }
    separate_cord_costs = cord and any(sub.get(key) not in (None, "") for key in cord_fees)
    components = []
    native_components = node.get("komponen", [])
    if not isinstance(native_components, list) or len(native_components) > 50:
        raise ValueError("Komponen biaya struk tidak valid.")
    if total is None and sub:
        extra_fields = set(sub) - {"subtotal_price", *cord_fees}
        if (any(sub[key] not in (None, "") for key in extra_fields)
                or (native_components and any(key in sub for key in cord_fees))):
            if not allow_partial:
                raise ValueError("Ada rincian tambahan yang belum jelas. Bisa foto ulang bagian subtotal sampai total?")
            warnings.append("Ada biaya atau potongan yang belum jelas.")
            blocked_estimate = True
    if total is None:
        subtotal_fields = (node.get("subtotal"), node.get("subtotal_price"), sub.get("subtotal_price"))
        try:
            subtotals = {money_minor(amount(value)) for value in subtotal_fields if value not in (None, "")}
        except ValueError:
            if not allow_partial:
                raise ValueError("Subtotal belum bisa dibaca dengan pasti. Bisa foto ulang bagian bawah struk?") from None
            warnings.append("Subtotal belum bisa dibaca dengan pasti.")
            blocked_estimate = True
            subtotal, subtotals = None, set()
        if len(subtotals) > 1:
            if not allow_partial:
                raise ValueError("Ada dua angka subtotal yang berbeda. Bisa foto ulang bagian bawah struk?")
            warnings.append("Ada angka subtotal yang berbeda; tidak ada yang dipilih.")
            blocked_estimate = True
            subtotal = None
    for comp in native_components:
        if not isinstance(comp, dict):
            raise ValueError("Komponen biaya struk tidak valid.")
        kind = comp.get("jenis", "lainnya")
        components.append({
            "label_asli": str(comp.get("label_asli") or "Biaya belum jelas")[:500],
            "jenis": kind, "nominal": optional_amount(comp.get("nominal"), "Komponen", warnings,
                                                     signed=kind in ("diskon", "pembulatan")),
            "perlakuan": comp.get("perlakuan", "tidak_diketahui"),
            "persen": comp.get("persen"), "dasar": optional_amount(comp.get("dasar"), "Dasar", warnings),
        })
    if not native_components:
        # In CORD, amounts listed next to the printed subtotal can be used as
        # separate adjustments for an estimate, never as proof of the final total.
        use_cord_adjustments = total is None and (subtotal is not None or separate_cord_costs)
        for key, (kind, label, treatment) in cord_fees.items():
            if key in sub:
                components.append({"label_asli": label, "jenis": kind,
                                   "nominal": optional_amount(sub[key], label, warnings, signed=kind == "diskon"),
                                   "perlakuan": treatment if use_cord_adjustments else "tidak_diketahui"})
    merchant = _first(node, ("merchant", "merchant_name", "store_name"))
    merchant = merchant if isinstance(merchant, str) else None
    receipt_date = scalar(_first(node, ("tanggal", "date", "receipt_date")))
    count = scalar(node.get("menu_items_count"))
    explicit_count = count is not None and re.fullmatch(r"\d+(?:\.0+)?", str(count)) is not None
    if count is None:
        count = len(rows)
    if isinstance(count, bool) or not re.fullmatch(r"\d+(?:\.0+)?", str(count)):
        warnings.append("Jumlah baris eksplisit tidak valid; jumlah baris daftar digunakan.")
        count = len(rows)
    count = int(Decimal(str(count)))
    if count != len(items):
        warnings.append("Jumlah baris prediksi berbeda dari daftar nama; tidak dikoreksi atau diekspansi.")
    if any(item["qty"] is None or item["subtotal"] is None for item in items):
        warnings.append("Sebagian kuantitas/harga belum terbaca. Kolom kosong tidak berarti nol atau satu.")
    if not items:
        warnings.append("Nama item belum terbaca; periksa sebelum menyimpan total saja.")
    mapped = {"mata_uang": "IDR", "merchant": merchant, "tanggal": receipt_date,
              "items": items, "subtotal": subtotal, "komponen": components, "total": total,
              "rincian_lengkap": (node.get("rincian_lengkap") is True and ("komponen" in node or bool(sub))
                                  and count == len(items)),
              "ringkasan_biaya_terpisah": (separate_cord_costs and count == len(items)
                                          and (explicit_count or node.get("menu_items_count") in (None, ""))),
              "jumlah_baris_cocok": explicit_count and count == len(items), "blokir_estimasi": blocked_estimate}
    return mapped, {"menu_items_count": count, "currency_source": currency_source, "warnings": warnings}


def _request(role, prompt, content, *, image=None, chat=None, json_format=True):
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
    if image is not None:
        messages = [{"role": "user", "content": prompt, "images": [image]}]
    kwargs = {"model": models.model_name(role), "messages": messages, "options": dict(OPTIONS)}
    if json_format:
        kwargs["format"] = "json"
    start = perf_counter()
    result = chat(role=role, **kwargs) if chat else models.chat(role=role, **kwargs)
    if not isinstance(result, dict) or result.get("done_reason") != "stop":
        raise ValueError("Keluaran model belum selesai; draf tidak dibuat.")
    text = result.get("message", {}).get("content")
    obj = parse_object(text)
    return obj, {"model": kwargs["model"], "raw_response": text,
                 "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                 "wall_seconds": round(perf_counter()-start, 6), "options": dict(OPTIONS)}


def _check_labels(obj, names):
    count = len(names)
    if set(obj) != {"items"} or not isinstance(obj["items"], list) or len(obj["items"]) != count:
        raise ValueError("Saran Qwen mengubah struktur baris; tidak digunakan.")
    indexes = set()
    for row in obj["items"]:
        if not isinstance(row, dict) or set(row) - {"index", "nama", "kategori"}:
            raise ValueError("Qwen hanya boleh menyarankan label/kategori, bukan nominal.")
        index = row.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < count or index in indexes:
            raise ValueError("Indeks baris saran Qwen tidak valid.")
        indexes.add(index)
        if not isinstance(row.get("nama"), str) or not 0 < len(row["nama"].strip()) <= 500:
            raise ValueError("Label saran Qwen tidak valid.")
        if (re.findall(r"\d+", row["nama"]) != re.findall(r"\d+", names[index]["nama_asli"])
                or re.search(r"\b(?:Rp|IDR)\s*\d", row["nama"], re.I)):
            raise ValueError("Saran label tidak boleh menambah atau mengubah angka.")
        if row.get("kategori") not in CATEGORIES:
            raise ValueError("Kategori saran Qwen tidak valid.")
    return obj


def process_receipt(source, *, mode="single", chat=None, allow_partial=False):
    if mode not in ("single", "two_stage"):
        raise ValueError("Mode foto tidak valid.")
    image = image_bytes(source)
    raw, stage1 = _request("vision", RECEIPT_PROMPT, "", image=image, chat=chat, json_format=False)
    mapped, details = map_receipt(raw, allow_partial=allow_partial)
    # Fail before requesting enrichment if the evidence cannot form a receipt.
    expense = build_receipt_expense(mapped, allow_partial=allow_partial)
    labels = None
    stage2 = None
    if mode == "two_stage":
        try:
            names = [{"index": i, "nama_asli": row["nama_asli_struk"]} for i, row in enumerate(mapped["items"])]
            labels, stage2 = _request("text", LABEL_PROMPT, json.dumps(names, ensure_ascii=False), chat=chat)
            labels = _check_labels(labels, names)
        except (ValueError, OSError):
            raise ValueError("Tahap saran Qwen gagal. Belum ada draf baru. Coba lagi atau pilih satu tahap di /pengaturan.") from None
    if labels is not None:
        expense = build_receipt_expense(mapped, labels, allow_partial=allow_partial)
    expense["asli"] = copy.deepcopy(raw)
    expense["pemetaan"] = copy.deepcopy(mapped)
    expense["mata_uang_sumber"] = details["currency_source"]
    expense["ekstraksi"] = {"menu_items_count": details["menu_items_count"]}
    expense["validasi"]["peringatan"].extend(details["warnings"])
    if labels:
        expense["validasi"]["peringatan"].append("Label/kategori adalah saran Qwen; nama dan nominal asli tetap dipertahankan.")
    stage1["image_sha256"] = hashlib.sha256(image).hexdigest()
    expense["pipeline"] = {"version": VERSION, "mode": mode, "stage1": stage1, "stage2": stage2}
    return expense


def read_receipt_total(source, *, crop=False, chat=None):
    """Read a clearer footer on demand, using the same vision model and prompt."""
    image = image_bytes(source, footer=crop)
    raw, metadata = _request("vision", RECEIPT_PROMPT, "", image=image, chat=chat, json_format=False)
    if _currency_conflict(raw):
        raise ValueError("Bagian bawah struk perlu menunjukkan pembayaran dalam rupiah.")
    node = _node(raw)
    total, _ = _printed_total(node)
    if total is None:
        raise ValueError("Total masih belum terbaca. Coba foto lebih dekat bagian subtotal sampai total.")
    metadata["image_sha256"] = hashlib.sha256(image).hexdigest()
    return money_minor(total), raw, metadata


def parse_expense_text(text, *, chat=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 6000:
        raise ValueError("Kirim teks pengeluaran yang lebih singkat dan jelas.")
    today = date.today()
    obj = _itemized_meal(text)
    metadata = {"source": "explicit_meal_list"}
    if obj is None:
        obj, metadata = _request("text", TEXT_PROMPT,
                                 f"Tanggal hari ini: {today.isoformat()}\nDATA:\n{text}", chat=chat)
    expenses = build_text_expenses(obj, today=today, require_items=True)
    for expense in expenses:
        expense["pipeline"] = {"version": VERSION, "text": metadata}
    return expenses


def _itemized_meal(text):
    """Read simple lists under one meal heading without letting Qwen split them."""
    match = MEAL_LIST.fullmatch(text.strip().rstrip(".!"))
    if not match:
        return None
    when, meal, body = match.groups()
    parts = re.split(r"\s+(?:dan|sama|plus)\s+|\s*,\s*(?=[^\W\d_])", body, flags=re.I)
    if not 2 <= len(parts) <= 50:
        return None
    items = []
    for part in parts:
        row = PRICED_ITEM.fullmatch(part.strip())
        if not row or not MEAL_ITEM.match(row[1]) or PURCHASE_MARKERS.search(row[1]):
            return None
        name, raw_price, unit = row.groups()
        unit = (unit or "").casefold()
        multiplier = {"rb": 1000, "ribu": 1000, "k": 1000, "jt": 1000000, "juta": 1000000}.get(unit)
        if multiplier and not re.fullmatch(r"\d+(?:[,.]\d{1,2})?", raw_price):
            return None  # A thousands separator with a multiplier is ambiguous.
        try:
            price = str(Decimal(raw_price.replace(",", ".")) * multiplier) if multiplier else amount(raw_price)
            money_minor(price)
        except ValueError:
            return None
        items.append({"nama": name.capitalize(), "qty": 1, "harga": price})
    return {"transaksi": [{"nama": meal.capitalize(), "kategori_saran": "Makanan & Minuman",
                           "tanggal": "hari ini" if when is None or when.casefold() == "tadi" else when,
                           "items": items}]}
