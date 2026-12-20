"""Plan typed actions and prepare authoritative facts for the reply writer."""

import json
import re
import logging
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .. import models
from .prompts import CAPABILITIES, INTRO, PLAN_PROMPT
from ..tools.receipts import USER_MONEY, parse_object, user_amount
from ..tools.service import current_context
from ..tools.store import period_dates
from ..tools.validation import CATEGORIES, rupiah
from ..tools.views import format_detail, format_history

SOCIAL_REPLIES = {
    "intro": INTRO,
    "capabilities": CAPABILITIES,
    "greeting": "Hai! 👋 Mau cek pengeluaran atau catat yang baru? Kamu bisa langsung cerita, kok.",
    "thanks": "Sama-sama! 😊 Kalau nanti mau cek atau catat pengeluaran lagi, tinggal bilang.",
    "help": "Kamu bisa langsung bilang mau ngapain, misalnya “cek pengeluaran bulan ini”. "
            "Untuk daftar perintah lengkap, ketik /help.",
    "receipt_help": "Bisa. Kirim satu struk rupiah sebagai foto. Aku tunjukkan hasil bacaan dalam draf supaya bisa kamu cek dulu.",
    "excel_help": "Bisa. Misalnya bilang “bikinin Excel pengeluaran bulan ini”, nanti aku kirim workbook dari catatanmu.",
}
ACTIONS = {"summary", "breakdown", "history", "compare", "detail", "export", "record",
           "delete", "settings", "clarify", "out_of_scope"} | SOCIAL_REPLIES.keys()
SOCIAL_PATTERNS = (
    ("intro", r"(?:siapa (?:sih )?(?:kamu|anda|bot ini)|(?:kamu|anda)(?: ini| tuh)? siapa(?: sih)?|"
              r"kamu(?: ini| itu)? bot apa|nama(?:mu| kamu) siapa|"
              r"(?:boleh )?(?:kenalan|perkenalkan diri)(?: dulu)?)"),
    ("capabilities", r"(?:(?:kamu )?bisa (?:bantu(?: aku)? apa(?: aja)?|apa(?: aja)?|ngapain(?: aja)?)|"
                     r"apa (?:aja )?yang bisa kamu (?:lakukan|bantu)|apa fungsi(?:mu| bot ini))"),
    ("thanks", r"(?:makasih|terima kasih|thanks|thank you)(?: banyak)?(?: ya)?"),
    ("greeting", r"(?:halo|hai|hi|hello|(?:selamat )?(?:pagi|siang|sore|malam))(?: (?:finbot|bot))?"),
    ("help", r"(?:help|bantuan|(?:lihat |tampilkan )?daftar (?:perintah|command)|cara pakai(?: bot ini)?)"),
)
CAPABILITY_QUESTIONS = (
    (r"(?:kamu bisa|apakah kamu bisa|bisakah kamu) (?:baca|membaca|bantu baca) (?:foto )?struk",
     "receipt_help"),
    (r"(?:kamu bisa|apakah kamu bisa|bisakah kamu) (?:kirim|buat|ekspor|export) (?:file )?excel",
     "excel_help"),
)
PERIODS = {"hari_ini", "kemarin", "minggu_ini", "minggu_lalu", "bulan_ini", "bulan_lalu", "semua"}
ALIASES = (
    (r"\b(makanan?|minuman?|makan|minum|food)\b", "Makanan & Minuman"),
    (r"\b(transportasi|ongkos|bensin|parkir|ojek)\b", "Transportasi"),
    (r"\b(kategori belanja|kebutuhan rumah|belanja rumah)\b", "Belanja & Kebutuhan Rumah"),
    (r"\bkesehatan\b", "Kesehatan"), (r"\bpendidikan\b", "Pendidikan"),
    (r"\bhiburan\b", "Hiburan & Rekreasi"), (r"\bpakaian\b", "Pakaian & Fashion"),
    (r"\btagihan\b", "Tagihan & Utilitas"), (r"\b(pulsa|internet)\b", "Pulsa & Internet"),
    (r"\btempat tinggal\b", "Tempat Tinggal"), (r"\blain[- ]lain\b", "Lain-lain"),
)
PERIOD_PHRASES = {
    "hari ini": "hari_ini", "kemarin": "kemarin", "minggu ini": "minggu_ini",
    "minggu lalu": "minggu_lalu", "bulan ini": "bulan_ini", "bulan lalu": "bulan_lalu",
    "minggu kemarin": "minggu_lalu", "pekan ini": "minggu_ini", "pekan lalu": "minggu_lalu",
    "pekan kemarin": "minggu_lalu", "bulan kemarin": "bulan_lalu",
}
PERIOD_PATTERN = re.compile(
    r"\b(?:" + "|".join(map(re.escape, sorted(PERIOD_PHRASES, key=len, reverse=True)))
    + r"|\d{4}-(?:0[1-9]|1[0-2]))\b"
)
ALL_PERIODS = re.compile(r"\b(?:seluruh periode|semua periode|sepanjang waktu|sejak awal)\b")
ALL_CATEGORIES = re.compile(r"\b(?:semua kategori|per kategori|tiap kategori|seluruh kategori|tanpa filter kategori)\b")
BREAKDOWN = re.compile(r"\b(?:per kategori|tiap kategori|pembagian kategori|rincian kategori)\b")
FOLLOWUP = re.compile(r"^(?:kalau|kalo|bagaimana dengan|yang tadi)\b")
DETAIL_FOLLOWUP = re.compile(r"(?:lihat |minta |boleh lihat )?(?:rincian(?:nya| yang tadi)|transaksinya)[?!. ]*")
HISTORY_REQUEST = re.compile(r"^(?:(?:tolong|mau|boleh|cek|lihat|tampilkan)\s+)*riwayat\b")
SEARCH_REQUEST = re.compile(r"^(?:tolong )?cari (?:transaksi|pengeluaran|catatan|riwayat)(?: (.+))?$", re.I)
DELETE_REQUEST = re.compile(r"^(?:tolong )?(?:hapus|delete)(?: (.*))?$")
DELETE_ALL = re.compile(
    r"(?:semua|seluruh) (?:riwayat|transaksi|pengeluaran|data|catatan|pencatatan)"
    r"|(?:riwayat|transaksi|pengeluaran|catatan) (?:semua|seluruh)(?: pencatatan| transaksi| pengeluaran| catatan)?"
)
DELETE_ID = re.compile(r"(?:(?:transaksi|pengeluaran|catatan|id) )?(?:nomor )?#?([0-9]{1,19})")
DELETE_PERIOD = re.compile(r"(?:(?:semua|seluruh) )?(?:riwayat|pengeluaran|transaksi|catatan) ("
                           + PERIOD_PATTERN.pattern + ")")
DETAIL_ID = re.compile(r"(?:tolong )?(?:lihat |cek |buka )?(?:detail|rincian) (?:transaksi )?#?([0-9]{1,19})")
POSITION = {"pertama": 1, "kedua": 2, "ketiga": 3, "keempat": 4, "kelima": 5,
            "keenam": 6, "ketujuh": 7, "kedelapan": 8, "kesembilan": 9, "kesepuluh": 10, "terbaru": 1}
REFERENT = r"yang (?:tadi|terakhir|" + "|".join(POSITION) + r"|ke[- ]?(?:10|[1-9]))"
DETAIL_REFERENCE = re.compile(r"(?:tolong )?(?:(?:lihat|cek|buka)(?: detail| rincian)? |(?:detail|rincian) )?(" + REFERENT + ")")
CATEGORY_CHANGE = re.compile(r"(?:tolong )?(?:ganti kategori|ubah kategori|masukkan|pindah(?:kan)?)"
                             r"(?: (?:transaksi |catatan )?(#?[0-9]{1,19}|" + REFERENT + r"))?"
                             r" (?:ke(?: kategori)?|jadi) (.+)")
BUDGET_SET = re.compile(r"(?:tolong )?(?:set|atur|tetapkan|ubah) (?:budget|anggaran) (.+?)\s+(" + USER_MONEY + ")")
BUDGET_READ = re.compile(r"(?:(?:cek|lihat|berapa) |berapa sisa |sisa )?(?:budget|anggaran)(?:nya)?(?: (.+))?")
QUICK_TOTAL = re.compile(r"^(?:berapa(?: nih)? (?:total )?(?:pengeluaran|uang keluar|aku habis|habis)"
                         r"|(?:cek |lihat )?total(?:nya)?(?: pengeluaran)?)\b")
QUICK_RECORD = re.compile(r"(?:(?:hari ini|tadi|kemarin)\s+)?(?:aku\s+)?"
                          r"(?:(?:catat|beli|bayar|parkir|makan|sarapan|ojek)\b)[^\d?!;\n]{0,80}\s"
                          + USER_MONEY, re.I)
DELETE_HELP = ("Yang mana yang mau dihapus? Coba “hapus transaksi #3”, “hapus transaksi terbaru”, "
               "atau “hapus riwayat minggu lalu”. Kalau mau bersihkan semuanya, bilang “hapus semua riwayat”.")
OTHER_TASK = re.compile(
    r"^(?:(?:bisa|boleh|tolong|kamu|bantu|aku)\s+)*(?:bikin|buat(?:kan)?|kerjakan|ngerjain|jawab)\s+"
    r"(?:tugas\b|kode\b|esai\b|skripsi\b|soal\b|puisi\b)", re.I
)
FINANCE_QUESTION = re.compile(
    r"\b(?:berapa|cek|lihat|tampilkan|bandingkan)\b[^.!?]{0,80}\b(?:pengeluaran|riwayat|transaksi)\b", re.I
)
OUT_OF_SCOPE = ("Aku fokus bantu mencatat dan mengecek pengeluaran lewat Telegram. "
                "Kalau mau cek catatanmu atau kirim struk, aku bisa bantu.")
logger = logging.getLogger(__name__)


@dataclass
class Reply:
    text: str = ""
    kind: str = "text"
    draft: dict | None = None
    period: str = "bulan_ini"
    category: str | None = None
    voice: str | None = None
    facts: dict[str, str] | None = None
    notice: str = ""


def period_mentions(text):
    low = text.casefold()
    matches = [(m.start(), PERIOD_PHRASES.get(m.group(), m.group())) for m in PERIOD_PATTERN.finditer(low)]
    matches.extend((m.start(), "semua") for m in ALL_PERIODS.finditer(low))
    if not matches and re.search(r"\b(?:semua transaksi|semua riwayat)\b", low):
        return ["semua"]
    return list(dict.fromkeys(key for _, key in sorted(matches)))


def _history(store, owner, period, category=None, *, term=None):
    rows = store.list_expenses(owner, period, category=category, limit=10, term=term)
    store.set_context(owner, {"period": period, "category": category, "action": "history",
                              "transaction_ids": [row["id"] for row in rows]})
    return Reply(format_history(store, owner, period, category, term=term, rows=rows))


def history_reply(period="bulan_ini", category=None):
    ctx = current_context()
    return _history(ctx.service.store, ctx.user_id, period, category)


def _detail(store, owner, expense_id):
    state = store.context(owner)
    if store.get_expense(owner, expense_id) is None:
        state.pop("selected_id", None)
        store.set_context(owner, state)
        return Reply("Transaksi tidak ditemukan pada akunmu.")
    store.set_context(owner, {**state, "selected_id": expense_id})
    return Reply(format_detail(store, owner, expense_id))


def _reference_id(reference, state):
    if reference and not reference.startswith("yang "):
        value = int(reference.lstrip("#"))
        return value if 0 < value <= 2**63 - 1 else None
    if reference is None or reference == "yang tadi":
        return state.get("selected_id")
    visible = state.get("transaction_ids", [])
    if reference == "yang terakhir":
        return visible[-1] if visible else None
    word = reference.removeprefix("yang ")
    position = POSITION.get(word) or int(word.removeprefix("ke").strip(" -"))
    return visible[position - 1] if position <= len(visible) else None


def _category_name(text):
    if text == "belanja":
        return "Belanja & Kebutuhan Rumah"
    for category in CATEGORIES:
        if text.casefold() == category.casefold():
            return category
    return next((category for pattern, category in ALIASES if re.fullmatch(pattern, text)), None)


def _budget_reply(low):
    setting = BUDGET_SET.fullmatch(low.rstrip("?"))
    reading = BUDGET_READ.fullmatch(low.rstrip("?"))
    if setting and low.endswith("?"):
        return Reply("Kalau mau mengatur budget, bilang “set budget makan Rp500 ribu”.")
    if setting is None and reading is None:
        if re.match(r"^(?:tolong )?(?:set|atur|tetapkan|ubah) (?:budget|anggaran)\b", low):
            return Reply("Sebutkan satu kategori dan nominal, misalnya “set budget makan Rp500 ribu”.")
        return None
    ctx = current_context()
    store, owner = ctx.service.store, ctx.user_id
    if setting:
        category = _category_name(setting[1])
        if category is None:
            return Reply("Kategori budgetnya apa? Misalnya makan atau transportasi.")
        value = user_amount(setting[2])
        store.set_budget(owner, category, value)
        store.set_context(owner, {"action": "budget", "period": "bulan_ini", "category": category})
        return Reply(f"Budget {category} sudah kuatur ke {rupiah(value)} per bulan.")
    words = reading[1] or ""
    if any(period != "bulan_ini" for period in period_mentions(words)):
        return Reply("Budget dihitung untuk bulan ini dari batas bulanan yang sedang aktif.")
    words = re.sub(r"\bbulan ini\b", "", words).strip()
    category = _category_name(words) if words and words not in ("semua", "semuanya") else None
    if words and words not in ("semua", "semuanya") and category is None:
        return Reply("Budget kategori apa yang mau dicek? Misalnya “sisa budget makan berapa?”.")
    if not words:
        state = store.context(owner)
        category = state.get("category") if state.get("action") == "budget" else None
    budget_rows = [row for row in store.budgets(owner) if category is None or row["kategori"] == category]
    if not budget_rows:
        target = f" untuk {category}" if category else ""
        return Reply(f"Belum ada budget{target}. Kamu bisa mulai dengan “set budget makan Rp500 ribu”.")
    spent = store.summary(owner)["per_kategori"]
    lines = ["Budget bulan ini:"]
    for row in budget_rows:
        name, limit = row["kategori"], row["nominal_minor"]
        used = spent.get(name, 0)
        remaining = limit - used
        status = f"sisa {rupiah(remaining)}" if remaining >= 0 else f"melewati budget {rupiah(-remaining)}"
        lines.append(f"• {name}: sudah dipakai {rupiah(used)} dari {rupiah(limit)} · {status}.")
    store.set_context(owner, {"action": "budget", "period": "bulan_ini", "category": category})
    return Reply("\n".join(lines))


def management_reply(text):
    """Read or stage an explicitly named target. Never ask the model what to delete."""
    if not isinstance(text, str) or not 1 <= len(text) <= 6000:
        return None
    words = " ".join(text.strip().split())
    search = SEARCH_REQUEST.fullmatch(words)
    if search:
        term = (search[1] or "").strip(" ?!\"“”")
        if not term:
            return Reply("Mau cari apa? Coba “cari transaksi kopi”.")
        ctx = current_context()
        return _history(ctx.service.store, ctx.user_id, "semua", term=term)

    low = re.sub(r" (?:ya|dong)$", "", words.casefold().rstrip(".!"))
    budget = _budget_reply(re.sub(r"\s+berapa(?=\??$)", "", low))
    if budget is not None:
        return budget
    detail = DETAIL_ID.fullmatch(low.rstrip("?"))
    if detail and 0 < int(detail[1]) <= 2**63 - 1:
        ctx = current_context()
        return _detail(ctx.service.store, ctx.user_id, int(detail[1]))

    reference = DETAIL_REFERENCE.fullmatch(low.rstrip("?"))
    change = CATEGORY_CHANGE.fullmatch(low) if not low.endswith("?") else None
    if reference or change:
        ctx = current_context()
        state = ctx.service.store.context(ctx.user_id)
        expense_id = _reference_id((reference or change)[1], state)
        if expense_id is None:
            return Reply("Transaksi yang mana? Coba cari dulu atau sebutkan ID, misalnya “detail transaksi #3”.")
        if reference:
            return _detail(ctx.service.store, ctx.user_id, expense_id)
        category = _category_name(change[2])
        if category is None:
            return Reply("Kategori tujuannya apa? Misalnya “ganti kategori ke Makanan & Minuman”.")
        draft = ctx.service.stage_category_change(ctx.user_id, ctx.request_key, expense_id, category)
        return Reply(kind="draft", draft=draft)

    delete = DELETE_REQUEST.fullmatch(low)
    if not delete and low != "kosongkan riwayat":
        return None
    target = (delete[1] or "") if delete else "semua riwayat"
    identifier = DELETE_ID.fullmatch(target)
    period = DELETE_PERIOD.fullmatch(target)
    if DELETE_ALL.fullmatch(target):
        selection = {}
    elif identifier and 0 < int(identifier[1]) <= 2**63 - 1:
        selection = {"expense_id": int(identifier[1])}
    elif re.fullmatch(REFERENT, target):
        ctx = current_context()
        expense_id = _reference_id(target, ctx.service.store.context(ctx.user_id))
        if expense_id is None:
            return Reply(DELETE_HELP)
        selection = {"expense_id": expense_id}
    elif re.fullmatch(r"(?:(?:transaksi|pengeluaran|catatan) )?(?:terbaru|terakhir)", target):
        selection = {"latest": True}
    elif period:
        selection = {"period": period_mentions(period[1])[0]}
    else:
        return Reply(DELETE_HELP)
    ctx = current_context()
    draft = ctx.service.stage_delete(ctx.user_id, ctx.request_key, **selection)
    return Reply(kind="draft", draft=draft)


def social_reply(text):
    """Recognize clear small talk without an extra planning inference."""
    if not isinstance(text, str) or len(text) > 6000:
        return None
    words = re.sub(r"[\W_]+", " ", text.casefold()).strip()
    words = re.sub(r"^(?:tes|test|halo|hai|eh|hei|sekali lagi) ", "", words)
    words = re.sub(r" (?:dong|nih|ya)$", "", words)
    for pattern, action in CAPABILITY_QUESTIONS:
        if re.fullmatch(pattern, words):
            return Reply(SOCIAL_REPLIES[action], voice=action)
    for action, pattern in SOCIAL_PATTERNS:
        if re.fullmatch(pattern, words):
            return Reply(SOCIAL_REPLIES[action], voice=action)
    return None


def explicit_category(text):
    for category in CATEGORIES:
        if category.casefold() in text.casefold():
            return category
    for pattern, category in ALIASES:
        if re.search(pattern, text.lower()):
            return category
    return None


def _valid_period(value):
    return isinstance(value, str) and (value in PERIODS or re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", value))


def validate_plan(obj):
    if not isinstance(obj, dict) or set(obj) - {"action", "period", "category", "compare_period", "expense_id", "tone"}:
        raise ValueError("Rencana tool tidak valid.")
    if not isinstance(obj.get("action"), str) or obj["action"] not in ACTIONS:
        raise ValueError("Tool tidak dikenal.")
    for key in ("period", "compare_period"):
        value = obj.get(key, "inherit" if key == "period" else "bulan_lalu")
        if value != "inherit" and not _valid_period(value):
            raise ValueError("Periode tool tidak valid.")
    if obj.get("category", "inherit") not in ("inherit", "all", *CATEGORIES):
        raise ValueError("Kategori tool tidak valid.")
    expense_id = obj.get("expense_id")
    if expense_id is not None and (isinstance(expense_id, bool) or not isinstance(expense_id, int) or expense_id <= 0):
        raise ValueError("ID transaksi tidak valid.")
    if obj.get("tone", "casual") not in ("casual", "neutral"):
        raise ValueError("Gaya respons tidak valid.")
    return obj


def _fallback(text, state):
    """Only safe read intents when Qwen is unavailable; never infer a write."""
    low = text.lower()
    if OTHER_TASK.match(text) and not FINANCE_QUESTION.search(text):
        return {"action": "out_of_scope"}
    if re.search(r"\b(hapus|delete|catat|simpan|beli|bayar)\b", low):
        return {"action": "clarify"}
    if re.search(r"\b(excel|ekspor|export)\b", low):
        action = "export"
    elif re.search(r"\b(bandingkan|dibanding|perbandingan)\b", low):
        action = "compare"
    elif BREAKDOWN.search(low):
        action = "breakdown"
    elif re.search(r"\b(?:detail|rincian) (?:transaksi )?#?\d+\b", low):
        action = "detail"
    elif re.search(r"\b(riwayat|rincian transaksi|daftar transaksi)\b", low):
        action = "history"
    elif (re.search(r"\b(pengeluaran|total|habis|kategori|uang keluar)\b", low)
          or (FOLLOWUP.match(low) and (period_mentions(low) or explicit_category(low)))):
        continue_history = (FOLLOWUP.match(low) and state.get("action") == "history"
                            and not re.search(r"\b(?:berapa|total(?:nya)?)\b", low))
        action = "history" if continue_history else "summary"
    else:
        return {"action": "clarify"}
    return {"action": action, "period": "inherit",
            "category": "inherit" if state else "all", "tone": "casual"}


def plan_message(text, state, *, chat=None):
    filters = {key: state[key] for key in ("period", "category", "action") if key in state}
    prompt = {"tanggal_hari_ini": date.today().isoformat(), "konteks_filter": filters, "pesan": text}
    request = {"role": "text", "model": "Q", "messages": [
        {"role": "system", "content": PLAN_PROMPT},
        {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}],
        "format": "json", "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 512}}
    result = chat(**request) if chat else models.chat(**request)
    if not isinstance(result, dict) or result.get("done_reason") != "stop":
        raise ValueError("Rencana model belum selesai.")
    return validate_plan(parse_object(result.get("message", {}).get("content")))


def _label(period):
    return {"hari_ini": "hari ini", "kemarin": "kemarin", "minggu_ini": "minggu ini",
            "minggu_lalu": "minggu lalu", "bulan_ini": "bulan ini", "bulan_lalu": "bulan lalu",
            "semua": "seluruh periode"}.get(period, period)


def _filters(text, plan, state):
    if any(not _valid_period(p) for p in re.findall(r"\b\d{4}-\d{2}\b", text)):
        raise ValueError("Bulan belum valid. Gunakan YYYY-MM, misalnya 2026-12.")
    low = text.casefold()
    mentions = period_mentions(low)
    named_category = explicit_category(text)
    followup = FOLLOWUP.match(low)
    category_reset = ALL_CATEGORIES.search(low)
    planned_period = plan.get("period", "inherit")
    if followup or (category_reset and planned_period == "semua"):
        planned_period = "inherit"
    period = mentions[0] if mentions else planned_period
    if period == "inherit":
        if not state and followup:
            raise ValueError("Untuk periode apa, nih? Misalnya “bulan ini” atau “bulan lalu”.")
        period = state.get("period", "bulan_ini")
    category_token = plan.get("category", "inherit")
    category = named_category
    if category is None:
        category = state.get("category") if category_token == "inherit" else (None if category_token == "all" else category_token)
        if state and followup:
            category = state.get("category")
    if category_reset or (plan["action"] == "breakdown" and not named_category):
        category = None
    period_dates(period)
    return period, category


def _summary_text(summary, period, category, *, breakdown=False, neutral=False):
    where = _label(period)
    scope = f" untuk {category}" if category else ""
    n = summary["jumlah_transaksi"]
    if n == 0:
        return f"Belum ada pengeluaran{scope} yang tercatat {where}."
    total = rupiah(summary["total_minor"])
    if neutral:
        text = f"Total pengeluaran{scope} {where}: {total} dari {n} transaksi."
    elif category:
        text = f"Untuk {category} {where}, total catatanmu {total} dari {n} transaksi."
    else:
        text = f"{where.capitalize()} kamu sudah mencatat {total} dari {n} transaksi."
    if breakdown and not category:
        categories = sorted(summary["per_kategori"].items(), key=lambda item: item[1], reverse=True)
        text += "\n\nPer kategori:\n" + "\n".join(f"• {name}: {rupiah(value)}" for name, value in categories)
    return text


def _summary_facts(summary, period, category, *, breakdown):
    facts = {"PERIODE": _label(period), "JUMLAH": str(summary["jumlah_transaksi"]),
             "TOTAL": rupiah(summary["total_minor"])}
    if category:
        facts["KATEGORI"] = category
    if breakdown and not category:
        categories = sorted(summary["per_kategori"].items(), key=lambda item: item[1], reverse=True)
        facts["RINCIAN"] = "\n".join(f"• {name}: {rupiah(value)}" for name, value in categories)
    return facts


def respond(text, *, planner=None, parser=None, direct_only=False):
    context = current_context()
    service, owner = context.service, context.user_id
    store = service.store
    if not isinstance(text, str) or not text.strip() or len(text) > 6000:
        return Reply("Kirim pesan yang lebih singkat, ya.")
    text = text.strip()
    shortcut = social_reply(text)
    if shortcut:
        return shortcut
    managed = management_reply(text)
    if managed is not None:
        return managed
    other_task = OTHER_TASK.match(text)
    finance_part = FINANCE_QUESTION.search(text) if other_task else None
    if other_task:
        if not finance_part:
            return Reply(OUT_OF_SCOPE)
        text = text[finance_part.start():]
    state = store.context(owner)
    if re.fullmatch(r"(kalau|kalo|terus)?\s*(semua|semuanya|keseluruhan|total semuanya)[?!. ]*", text, re.I):
        return Reply("Maksudnya semua kategori pada periode tadi, atau seluruh periode?")
    low = text.casefold()
    read_followup = FOLLOWUP.match(low) and (period_mentions(low) or explicit_category(low) or BREAKDOWN.search(low))
    if finance_part:
        plan = _fallback(text, state)
        if plan["action"] not in {"summary", "breakdown", "history", "compare", "detail"}:
            return Reply(OUT_OF_SCOPE)
    elif DETAIL_FOLLOWUP.fullmatch(low):
        if not state:
            return Reply("Mau lihat rincian periode kapan? Misalnya, “riwayat pengeluaran bulan ini”.")
        plan = {"action": "history", "period": "inherit", "category": "inherit"}
    elif read_followup or (HISTORY_REQUEST.match(low) and not re.search(r"\b(?:excel|export|ekspor)\b", low)):
        plan = _fallback(text, state)
    elif QUICK_TOTAL.match(low) and len(period_mentions(low)) <= 1 and not re.search(
            r"\b(?:bandingkan|dibanding|cara|dan|atau|excel|ekspor|export)\b", low):
        plan = _fallback(text, state)
    elif QUICK_RECORD.fullmatch(low.rstrip(".!")) and not re.search(
            r"\b(?:jangan|nggak|tidak|mungkin|belum|kalau|bisa|cara|berapa|atau)\b", low):
        plan = {"action": "record"}
    elif direct_only:
        return None
    else:
        try:
            plan = validate_plan((planner or plan_message)(text, state))
        except (ValueError, OSError, TypeError):
            plan = _fallback(text, state)
    action = plan["action"]
    if action == "out_of_scope":
        return Reply(OUT_OF_SCOPE)
    if action != "export" and BREAKDOWN.search(low) and not re.search(r"\b(?:cara|panduan|petunjuk)\b", low):
        plan = _fallback(text, state)
    elif action == "record" and re.match(
            r"^(?:berapa|apakah|apa|siapa|bisa(?:kah)?|gimana|bagaimana|lihat|tampilkan|kalau|kalo|rinci(?:kan)?)\b", low):
        # A clear question cannot silently become a recording, even with a bad router output.
        plan = _fallback(text, state)
    elif (action in ("help", "clarify") and not re.search(r"\b(?:cara|panduan|petunjuk)\b", low)
          and re.search(r"\b(?:berapa|total|riwayat|rincian|bandingkan)\b", low)):
        fallback = _fallback(text, state)
        if fallback["action"] != "clarify":
            plan = fallback
    action = plan["action"]
    logger.info("conversation_tool action=%s", action)
    if action in SOCIAL_REPLIES:
        return Reply(SOCIAL_REPLIES[action], voice=action)
    if action == "clarify":
        return Reply("Aku belum nangkap maksudnya. Kamu mau cek catatan pengeluaran, "
                     "mencatat sesuatu, atau tahu cara pakai FinBot?")
    if action == "settings":
        return Reply(kind="settings")
    if action == "record":
        if store.pending(owner):
            return Reply("Masih ada draf yang belum diputuskan. Kamu tetap boleh bertanya, "
                         "tapi pilih Simpan/Batal atau /batal sebelum mencatat yang baru.")
        if direct_only:
            return None
        draft = service.stage_text(owner, text, context.request_key, parser=parser)
        return Reply(kind="draft", draft=draft)
    if action == "delete":
        return Reply(DELETE_HELP)
    if action == "detail":
        explicit = re.search(r"(?:transaksi|id|detail|rincian)\s*#?\s*(\d+)\b", text, re.I)
        if not explicit:
            return Reply("Kirim /detail ID dari riwayatmu agar aku tidak salah memilih transaksi.")
        if len(explicit[1]) > 19 or not 0 < int(explicit[1]) <= 2**63 - 1:
            return Reply("ID transaksi belum valid. Coba ambil ID dari riwayatmu.")
        return _detail(store, owner, int(explicit[1]))
    try:
        period, category = _filters(text, plan, state)
    except ValueError as exc:
        return Reply(str(exc))
    if action == "export":
        result = Reply(f"Aku siapkan Excel catatan {_label(period)}"
                       + (f" untuk {category}." if category else "."), "export", period=period, category=category)
    elif action == "history":
        result = _history(store, owner, period, category)
    elif action in ("summary", "breakdown"):
        facts = store.summary(owner, period, category=category)
        breakdown = action == "breakdown"
        result = Reply(_summary_text(facts, period, category, breakdown=breakdown,
                                     neutral=plan.get("tone") == "neutral"))
        if facts["jumlah_transaksi"]:
            result.voice = action
            result.facts = _summary_facts(facts, period, category, breakdown=breakdown)
        else:
            result.voice = "summary_empty"
            result.facts = {"PERIODE": _label(period), "STATUS": "belum ada pengeluaran yang tercatat"}
            if category:
                result.facts["KATEGORI"] = category
    elif action == "compare":
        mentions = period_mentions(text)
        other = mentions[1] if len(mentions) > 1 else plan.get("compare_period", "bulan_lalu")
        if other == "inherit":
            other = "bulan_lalu"
        period_dates(other)
        if other == period:
            return Reply("Dua periodenya sama. Mau dibandingkan dengan bulan lalu atau periode lain?")
        a = store.summary(owner, period, category=category)
        b = store.summary(owner, other, category=category)
        delta = a["total_minor"] - b["total_minor"]
        scope = f" untuk {category}" if category else ""
        direction = "lebih tinggi" if delta > 0 else "lebih rendah" if delta < 0 else "sama"
        answer = (f"Ini perbandingan catatanmu{scope}:\n"
                  f"• {_label(period).capitalize()}: {rupiah(a['total_minor'])} ({a['jumlah_transaksi']} transaksi)\n"
                  f"• {_label(other).capitalize()}: {rupiah(b['total_minor'])} ({b['jumlah_transaksi']} transaksi)\n"
                  f"Selisih: {rupiah(abs(delta))} — {direction}.")
        if b["total_minor"]:
            pct = abs(Decimal(delta) * 100 / Decimal(b["total_minor"]))
            answer += f"\nPerubahan terhadap {_label(other)}: {pct:.2f}%."
        else:
            answer += "\nPersentase tidak dihitung karena nilai pembanding nol."
        answer += "\nIni perbandingan total periode, bukan perbandingan harian setara."
        result = Reply(answer, voice="compare", facts={"RINCIAN": answer})
    else:
        return Reply("Aku belum punya tool untuk permintaan itu. Coba /help, ya.")
    if action != "history":
        store.set_context(owner, {"period": period, "category": category, "action": action})
    if store.pending(owner):
        result.notice = "\n\nPengeluaran yang belum kamu simpan belum ikut dihitung."
    return result
