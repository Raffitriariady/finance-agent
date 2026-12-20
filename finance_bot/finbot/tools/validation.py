"""Validate and normalize monetary evidence from texts and receipts."""

import copy
import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


CATEGORIES = (
    "Makanan & Minuman", "Transportasi", "Belanja & Kebutuhan Rumah",
    "Kesehatan", "Pendidikan", "Hiburan & Rekreasi", "Pakaian & Fashion",
    "Tagihan & Utilitas", "Pulsa & Internet", "Tempat Tinggal", "Lain-lain",
)
COMPONENT_KINDS = ("diskon", "pajak", "layanan", "pembulatan", "lainnya")
MAX_AMOUNT = Decimal("1000000000000")


def decimal_value(value, label="angka", *, signed=False):
    """Accept canonical JSON numbers, not locale-dependent thousands separators."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} tidak tersedia atau bukan angka.")
    text = str(value).strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        raise ValueError(f"Format {label} tidak valid; gunakan angka tanpa pemisah ribuan.")
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{label} tidak valid.") from exc
    if not number.is_finite() or abs(number) > MAX_AMOUNT or (not signed and number < 0):
        raise ValueError(f"{label} di luar batas yang diizinkan.")
    return number


def money_minor(value, label="nominal", *, signed=False):
    number = decimal_value(value, label, signed=signed)
    rounded = number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if number != rounded:
        raise ValueError(f"{label} memiliki lebih dari dua angka desimal.")
    return int(rounded * 100)


def rupiah(minor):
    if minor is None:
        return "tidak terbaca"
    amount = Decimal(minor) / 100
    rendered = f"{amount:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return "Rp " + (rendered[:-3] if rendered.endswith(",00") else rendered)


def transaction_date(raw, *, today=None):
    """Return date and provenance; never disguise a fallback as a receipt date."""
    today = today or date.today()
    if isinstance(raw, str):
        text = raw.strip().lower()
        relative = {"hari ini": 0, "today": 0, "kemarin": -1, "yesterday": -1,
                    "kemarin lusa": -2}
        if text in relative:
            return (today + timedelta(days=relative[text])).isoformat(), False
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d/%m/%y"):
            try:
                return datetime.strptime(text, fmt).date().isoformat(), False
            except ValueError:
                continue
    return today.isoformat(), True


def _optional_money(value, label, warnings, *, signed=False):
    if value is None:
        return None
    try:
        return money_minor(value, label, signed=signed)
    except ValueError:
        warnings.append(f"{label} tidak valid; tidak digunakan untuk verifikasi.")
        return None


def build_receipt_expense(original, interpreted=None, *, today=None, allow_partial=False):
    """Build one expense. Stage 2 may label/normalize but cannot rewrite evidence.

    Interpretation references original line/component indexes. A missing final
    total may be estimated from Stage 1 amounts; printed totals are never changed.
    The raw model objects are retained separately and are NOT ground truth.
    """
    if not isinstance(original, dict):
        raise ValueError("Keluaran VLM harus berupa objek JSON.")
    interpreted = {} if interpreted is None else interpreted
    if not isinstance(interpreted, dict):
        raise ValueError("Interpretasi LLM harus berupa objek JSON.")
    warnings = []
    if original.get("mata_uang") != "IDR":
        raise ValueError("Mata uang struk harus teridentifikasi sebagai IDR/rupiah.")
    printed = original.get("total")
    printed_total = money_minor(printed, "Total tercetak") if printed is not None else None
    if printed_total is not None and printed_total <= 0:
        raise ValueError("Total akhir harus terbaca jelas dan lebih besar dari nol.")
    raw_items = original.get("items")
    raw_components = original.get("komponen")
    if not isinstance(raw_items, list) or not isinstance(raw_components, list):
        raise ValueError("Items dan komponen harus berupa daftar.")
    if len(raw_items) > 200 or len(raw_components) > 50:
        raise ValueError("Struk melebihi batas jumlah baris yang didukung.")

    item_interpretations = _indexed(interpreted.get("items", []), len(raw_items))
    items = []
    inconsistent_items = False
    for index, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise ValueError("Setiap item harus berupa objek.")
        source_name = raw.get("nama_asli_struk")
        if not isinstance(source_name, str) or not source_name.strip():
            source_name = None
            warnings.append(f"Nama asli item {index + 1} tidak terbaca.")
        enriched = item_interpretations.get(index, {})
        name = enriched.get("nama")
        if not isinstance(name, str) or not name.strip() or source_name is None:
            name = source_name or "Item tidak terbaca"
        qty = None
        if raw.get("qty") is not None:
            try:
                quantity = decimal_value(raw["qty"], "Jumlah item")
                if quantity <= 0:
                    raise ValueError("Jumlah tidak positif.")
                qty = str(quantity)
            except ValueError:
                warnings.append(f"Jumlah item {index + 1} tidak valid.")
        price = _optional_money(raw.get("harga_satuan"), "Harga satuan", warnings)
        subtotal = _optional_money(raw.get("subtotal"), "Subtotal item", warnings)
        line_calculated = None
        if qty is not None and price is not None:
            line_calculated = int((Decimal(price) * Decimal(qty)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            if subtotal is not None and line_calculated != subtotal:
                inconsistent_items = True
                warnings.append(f"Harga × jumlah item {index + 1} berbeda dari subtotal tercetak.")
        category = enriched.get("kategori")
        items.append({
            "nama_asli": source_name, "nama": name.strip()[:500], "qty": qty,
            "harga_minor": price, "subtotal_minor": subtotal,
            "subtotal_dihitung_minor": line_calculated if subtotal is None else None,
            "kategori": category if category in CATEGORIES else "Lain-lain",
        })

    # Missing detail and unknown fee semantics are never silently assumed zero.
    incomplete = not items or any(item["subtotal_minor"] is None for item in items)
    subtotals = [item["subtotal_minor"] if item["subtotal_minor"] is not None
                 else item["subtotal_dihitung_minor"] for item in items]
    known_sum = sum(value for value in subtotals if value is not None)
    item_sum = None if incomplete else known_sum
    priced_sum = known_sum if subtotals and None not in subtotals else None
    printed_subtotal = _optional_money(original.get("subtotal"), "Subtotal struk", warnings)
    subtotal_mismatch = printed_subtotal is not None and item_sum is not None and printed_subtotal != item_sum
    if subtotal_mismatch:
        warnings.append("Jumlah subtotal item berbeda dari subtotal struk.")
    base = printed_subtotal if printed_subtotal is not None else item_sum
    component_interpretations = _indexed(interpreted.get("komponen", []), len(raw_components))
    if printed_total is None and component_interpretations:
        raise ValueError("Perkiraan total tidak boleh memakai saran model untuk biaya atau pajak.")
    components = []
    adjustments = 0
    unresolved_fees = False
    derived_fee = False
    for index, raw in enumerate(raw_components):
        if not isinstance(raw, dict):
            raise ValueError("Setiap komponen biaya harus berupa objek.")
        interpretation = component_interpretations.get(index, {})
        kind = interpretation.get("jenis", raw.get("jenis"))
        if kind not in COMPONENT_KINDS:
            kind = "lainnya"
        # A model may not invent an amount or rate, nor change the printed total.
        amount = _optional_money(raw.get("nominal"), "Nominal komponen", warnings,
                                 signed=kind in ("diskon", "pembulatan"))
        treatment = interpretation.get("perlakuan", raw.get("perlakuan"))
        if treatment not in ("tambah", "kurang", "termasuk", "tidak_diketahui"):
            treatment = "tidak_diketahui"
        if kind == "diskon" and treatment == "tambah":
            treatment = "tidak_diketahui"
        rate = raw.get("persen")
        derived_amount = None
        if rate is not None:
            rate_base = _optional_money(raw.get("dasar"), "Dasar persentase", warnings)
            if rate_base is None and interpretation.get("dasar_ref") == "subtotal_struk":
                rate_base = printed_subtotal
            try:
                percent = decimal_value(rate, "Persentase")
                if percent > 100:
                    raise ValueError("Persentase di luar batas.")
                if rate_base is not None:
                    derived_amount = int((Decimal(rate_base) * percent / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            except ValueError:
                warnings.append("Persentase tidak valid.")
        if amount is None and derived_amount is not None:
            amount = derived_amount
            derived_fee = True
        elif amount is not None and derived_amount is not None:
            magnitude = abs(amount) if kind == "diskon" else amount
            rounded_rupiah = int((Decimal(derived_amount) / 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP)) * 100
            if magnitude not in (derived_amount, rounded_rupiah):
                inconsistent_items = True
                warnings.append("Nominal komponen berbeda dari hasil persentase × dasar tercetak.")
        if amount is None or treatment == "tidak_diketahui" or kind == "lainnya":
            unresolved_fees = True
            warnings.append(f"Komponen biaya {index + 1} belum dapat diverifikasi.")
        elif treatment == "tambah":
            adjustments += amount
        elif treatment == "kurang":
            # A printed "diskon -10000" must reduce the total once, not turn
            # into an addition by subtracting an already negative amount.
            adjustments -= abs(amount)
        components.append({
            "label_asli": str(raw.get("label_asli") or "Komponen tidak terbaca")[:500],
            "jenis": kind, "nominal_minor": amount, "perlakuan": treatment,
            "dihitung_dari_persen": raw.get("nominal") is None and derived_amount is not None,
        })

    complete = original.get("rincian_lengkap") is True
    if not complete:
        incomplete = True
        warnings.append("Kelengkapan rincian belum dapat dipastikan dari pembacaan VLM.")
    incomplete = incomplete or unresolved_fees
    calculated = None if base is None or incomplete else base + adjustments
    total = printed_total
    if printed_total is None:
        # Without a final total, require a visible subtotal and identified costs,
        # or a complete breakdown. Do not substitute cash tendered or change.
        complete_rows = (complete or original.get("ringkasan_biaya_terpisah") is True
                         or (original.get("jumlah_baris_cocok") is True and bool(components)))
        usable_basis = (printed_subtotal is not None and bool(components)) or (complete_rows and priced_sum is not None)
        base = printed_subtotal if printed_subtotal is not None else priced_sum
        if (not usable_basis or base is None or unresolved_fees or derived_fee or inconsistent_items
                or original.get("blokir_estimasi") or (priced_sum is not None and priced_sum != base)
                or known_sum > base or not 0 < base + adjustments <= MAX_AMOUNT * 100):
            reason = (
                "Total akhir belum terbaca dan rinciannya belum cukup untuk dihitung. "
                "Bisa foto ulang bagian bawah struk atau ketik nominal yang kamu bayar?"
            )
            if not allow_partial or not (items or printed_subtotal is not None or components):
                raise ValueError(reason)
            calculated = None
            status = "perlu_total"
            warnings.append(reason)
        else:
            total = calculated = base + adjustments
            status = "estimasi"
            warnings.append("Total akhir belum terbaca; nominal dihitung dari rincian yang terbaca.")
    elif inconsistent_items or subtotal_mismatch or (calculated is not None and calculated != printed_total):
        status = "tidak_konsisten"
    elif incomplete or base is None:
        status = "belum_terverifikasi"
    else:
        status = "konsisten"
    if printed_total is not None and status != "konsisten":
        warnings.append("Nominal tersimpan tetap total tercetak; bukan total koreksi otomatis.")
    txn_date, fallback = transaction_date(original.get("tanggal"), today=today)
    if fallback:
        warnings.append("Tanggal struk tidak tersedia/valid; tanggal hari ini digunakan sebagai pengganti.")
    merchant = original.get("merchant")
    merchant = merchant.strip()[:300] if isinstance(merchant, str) and merchant.strip() else None
    categories = {item["kategori"] for item in items}
    category = next(iter(categories)) if len(categories) == 1 else "Lain-lain"
    return {
        "sumber": "struk", "nama": f"Struk {merchant}" if merchant else "Belanja dari struk",
        "merchant": merchant, "tanggal": txn_date, "tanggal_pengganti": fallback,
        "kategori": category, "total_minor": total, "items": items, "komponen": components,
        "validasi": {"status": status, "total_tercetak_minor": printed_total,
                     "subtotal_dasar_minor": base, "jumlah_item_terbaca_minor": known_sum if subtotals else None,
                     "dasar_estimasi": "subtotal_struk" if printed_subtotal is not None else "jumlah_item",
                     "total_kalkulasi_minor": calculated, "peringatan": warnings},
        "asli": copy.deepcopy(original), "interpretasi": copy.deepcopy(interpreted),
    }


def revise_receipt_total(expense, amount, *, source):
    """Keep the original receipt and arithmetic separate from the chosen total."""
    if source not in ("pengguna", "baca_ulang") or expense.get("sumber") != "struk":
        raise ValueError("Sumber total struk tidak valid.")
    if isinstance(amount, bool) or not isinstance(amount, int) or not 0 < amount <= MAX_AMOUNT * 100:
        raise ValueError("Nominal pembayaran harus lebih besar dari nol.")
    result = copy.deepcopy(expense)
    validation = result["validasi"]
    result["total_minor"] = amount
    if source == "pengguna":
        validation.update(status="nominal_pengguna", total_input_minor=amount)
    elif validation["total_tercetak_minor"] is None:
        validation.update(status="belum_terverifikasi", total_tercetak_minor=amount, total_dari_baca_ulang=True)
    else:
        raise ValueError("Total tercetak yang sudah ada tidak dapat diganti oleh pembacaan ulang.")
    return result


def _indexed(entries, length):
    if not isinstance(entries, list):
        raise ValueError("Interpretasi item/komponen harus berupa daftar.")
    indexed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Interpretasi harus berupa objek.")
        index = entry.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < length or index in indexed:
            raise ValueError("LLM mengubah jumlah/identitas baris atau mengulang indeks.")
        indexed[index] = entry
    return indexed


def _text_name(row):
    if not isinstance(row, dict) or not isinstance(row.get("nama"), str) or not row["nama"].strip():
        raise ValueError("Aku belum dapat nama pengeluarannya. Bisa tulis barang atau keperluannya?")
    return row["nama"].strip()[:500]


def _text_line(row, *, legacy=False):
    name = _text_name(row)
    qty = None if not legacy and row.get("qty") is None else decimal_value(row.get("qty"), "Jumlah")
    price = None if not legacy and row.get("harga") is None else money_minor(row.get("harga"), "Harga")
    stated = row.get("total" if legacy else "subtotal")
    subtotal = money_minor(stated, "Subtotal") if stated is not None else None
    if (qty is not None and qty <= 0) or (price is not None and price <= 0):
        raise ValueError("Jumlah dan harga harus lebih besar dari nol.")
    if qty is not None and price is not None:
        calculated = int((Decimal(price) * qty).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        if subtotal is not None and subtotal != calculated:
            raise ValueError("Subtotal berbeda dari harga × jumlah. Berapa yang kamu bayar untuk item itu?")
        subtotal = calculated
    return {"nama_asli": name, "nama": name, "qty": str(qty) if qty is not None else None,
            "harga_minor": price, "subtotal_minor": subtotal}


def build_text_expenses(parsed, *, today=None, require_items=False):
    if not isinstance(parsed, dict) or not isinstance(parsed.get("transaksi"), list):
        raise ValueError("Keluaran parser teks harus berisi daftar transaksi.")
    if parsed.get("perlu_klarifikasi"):
        raise ValueError("Boleh tulis ulang dengan nominal per pembayaran? Kalau beberapa item dibayar bareng, sebutkan juga.")
    if not parsed["transaksi"] or len(parsed["transaksi"]) > 50:
        raise ValueError("Tidak ada pengeluaran yang jelas atau jumlahnya terlalu banyak.")
    expenses = []
    for purchase in parsed["transaksi"]:
        name = _text_name(purchase)
        # The structured service also accepts the original one-item-per-row input.
        if "items" not in purchase and not require_items:
            items = [_text_line(purchase, legacy=True)]
        else:
            rows = purchase.get("items")
            if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
                raise ValueError("Rincian pembelian belum jelas. Bisa tulis item dan nominalnya lagi?")
            items = [_text_line(row) for row in rows]
        subtotals = [row["subtotal_minor"] for row in items]
        complete = None not in subtotals
        known_sum = sum(value for value in subtotals if value is not None)
        stated = purchase.get("total")
        total = known_sum if complete else None
        if stated is not None:
            total = money_minor(stated, "Total pembayaran")
        if total is None or not 0 < total <= MAX_AMOUNT * 100:
            raise ValueError("Berapa total yang kamu bayar? Aku belum dapat nominal yang bisa dicatat.")
        if known_sum > total or (complete and known_sum != total):
            raise ValueError("Total yang disebut beda dari jumlah item. Berapa nominal yang harus kucatat?")
        txn_date, fallback = transaction_date(purchase.get("tanggal") or parsed.get("tanggal"), today=today)
        category = purchase.get("kategori_saran", purchase.get("kategori"))
        warnings = ["Tanggal hari ini digunakan sebagai pengganti."] if fallback else []
        if not complete:
            warnings.append("Sebagian subtotal item belum disebutkan; nominal mengikuti total pembayaran.")
        expenses.append({
            "sumber": "teks", "nama": name, "merchant": None, "tanggal": txn_date,
            "tanggal_pengganti": fallback, "total_minor": total,
            "kategori": category if category in CATEGORIES else "Lain-lain",
            "items": items, "komponen": [],
            "validasi": {"status": "konsisten" if complete else "belum_terverifikasi",
                         "total_tercetak_minor": total, "total_kalkulasi_minor": known_sum if complete else None,
                         "peringatan": warnings},
            "asli": copy.deepcopy(purchase), "interpretasi": {},
        })
    return expenses
