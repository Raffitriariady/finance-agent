# -*- coding: utf-8 -*-
"""Telegram application v2: private chats, scoped data, explicit confirmation.

Importing this entrypoint does not open a database or start polling. Only main()
initializes the NEW database. Paper runners and legacy finance.db are untouched.
"""

import asyncio
import logging
import os
import re
import tempfile
from weakref import WeakValueDictionary
from functools import wraps
from time import perf_counter

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from . import VERSION
from .config import load_environment, allowed_users
from .agent.conversation import FOLLOWUP, history_reply, management_reply, respond, social_reply
from .agent.prompts import HELP as HELP_MESSAGE, WELCOME as WELCOME_MESSAGE
from .agent.voice import SocialHistory, compose
from .tools.receipts import USER_MONEY, process_receipt, read_receipt_total, user_amount
from .tools.service import ExpenseService, tool_context
from .tools.store import ExpenseStore
from .tools.validation import CATEGORIES, money_minor, rupiah
from .tools.views import export_excel, format_draft, format_saved, make_report


logger = logging.getLogger(__name__)
YES = {"ya", "yes", "oke", "ok", "simpan", "save", "y"}
NO = {"tidak", "no", "batal", "cancel", "t", "n"}
RECEIPT_AMOUNT = re.compile(r"(?:(?:koreksi )?total(?:nya)?(?: (?:jadi|adalah))?|"
                            r"(?:(?:aku|saya) )?bayar(?:nya)?)\s*:?\s*(" + USER_MONEY + ")", re.I)


def _service(context):
    return context.bot_data["expense_service"]


def _request_key(update):
    return f"telegram:{update.update_id}"


def _receipt_entry(draft):
    entries = draft["payload"].get("expenses", []) if draft and draft["status"] == "pending" else []
    if len(entries) == 1 and entries[0].get("sumber") == "struk":
        return entries[0]
    return None


async def _reply(update, text, *, keyboard=None):
    """Use plain text and send all details; only the last page has action buttons."""
    text = text or "Tidak ada hasil."
    chunks = []
    while len(text) > 1800:
        split = text.rfind("\n", 0, 1800)
        if split < 1:
            split = 1800
        chunks.append(text[:split])
        text = text[split:].lstrip("\n")
    chunks.append(text)
    for index, chunk in enumerate(chunks):
        await update.effective_message.reply_text(chunk, reply_markup=keyboard if index == len(chunks) - 1 else None)


def private_handler(function):
    @wraps(function)
    async def wrapped(update, context):
        started = perf_counter()
        outcome = "success"
        if update.effective_chat is None or update.effective_chat.type != "private" or update.effective_user is None:
            if update.callback_query:
                await update.callback_query.answer("Gunakan chat pribadi dengan bot.")
            elif update.effective_message:
                await _reply(update, "Demi privasi, gunakan bot melalui chat pribadi.")
            return
        user_id = update.effective_user.id
        permitted = context.bot_data.get("allowed_users", set())
        if permitted and user_id not in permitted:
            if update.callback_query:
                await update.callback_query.answer("Bot demo ini hanya untuk akun yang diizinkan.")
            else:
                await _reply(update, "Bot demo ini hanya untuk akun yang diizinkan operator.")
            return
        locks = context.bot_data.setdefault("user_locks", WeakValueDictionary())
        lock = locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            try:
                await function(update, context)
            except ValueError as exc:
                outcome = "invalid"
                await _reply(update, str(exc))
            except Exception as exc:
                outcome = "failed"
                logger.warning("handler_failed handler=%s exception=%s", function.__name__, type(exc).__name__)
                await _reply(update, "Permintaan belum dapat diselesaikan. Periksa layanan/model dan coba lagi. "
                                     "Draf yang sudah dibuat dapat diperiksa melalui /start.")
        # Backend receive -> completion of Telegram API sends, NOT visual client
        # latency. No user identifiers, financial data, tokens, or prompts logged.
        logger.info("request_completed handler=%s outcome=%s backend_seconds=%.6f",
                    function.__name__, outcome, perf_counter() - started)
    return wrapped


async def _show_draft(update, draft, *, detailed=False):
    if draft["status"] == "confirmed":
        await _reply(update, "Permintaan ini sudah diproses; tidak ada perubahan baru.\n" + format_saved(draft["result"]))
        return
    if draft["status"] == "cancelled":
        await _reply(update, "Permintaan ini sebelumnya sudah dibatalkan.")
        return
    receipt = _receipt_entry(draft)
    status = receipt["validasi"]["status"] if receipt else None
    category_change = draft["payload"].get("category_change")
    label = "Hapus" if draft["kind"] == "delete" else "Ubah kategori" if category_change else "Simpan"
    buttons = [InlineKeyboardButton("Batal", callback_data=f"cancel:{draft['id']}")]
    if status != "perlu_total":
        if status == "estimasi":
            label = "Simpan perkiraan"
        buttons.insert(0, InlineKeyboardButton(label, callback_data=f"confirm:{draft['id']}"))
    if status in {"perlu_total", "estimasi"}:
        buttons.insert(-1, InlineKeyboardButton("Baca ulang", callback_data=f"reread:{draft['id']}"))
    rows = [buttons]
    if draft["kind"] == "expense" and not category_change:
        options = [InlineKeyboardButton("Ganti kategori", callback_data=f"cats:{draft['id']}")]
        if not detailed:
            options.append(InlineKeyboardButton("Lihat rincian", callback_data=f"preview:{draft['id']}"))
        rows.append(options)
    await _reply(update, format_draft(draft, detailed=detailed), keyboard=InlineKeyboardMarkup(rows))


async def _complete(update, context, draft_id, *, save):
    store = _service(context).store
    user_id = update.effective_user.id
    if save:
        draft = store.get_draft(user_id, draft_id)
        if draft and draft["status"] == "confirmed":
            await _reply(update, "Konfirmasi ini sudah diproses; tidak ada perubahan atau transaksi baru.")
            return
        result = await asyncio.to_thread(store.confirm, user_id, draft_id)
        await _reply(update, format_saved(result))
    else:
        cancelled = await asyncio.to_thread(store.cancel, user_id, draft_id)
        await _reply(update, "Draf dibatalkan; tidak ada transaksi baru disimpan." if cancelled
                     else "Draf tidak ditemukan atau sudah selesai; tidak ada perubahan baru.")


@private_handler
async def cmd_start(update, context):
    _service(context).store.clear_context(update.effective_user.id)
    _clear_social_history(context, update.effective_user.id)
    await _reply(update, WELCOME_MESSAGE)
    pending = _service(context).store.pending(update.effective_user.id)
    if pending:
        await _show_draft(update, pending)


@private_handler
async def cmd_help(update, context):
    await _reply(update, HELP_MESSAGE)


@private_handler
async def cmd_batal(update, context):
    pending = _service(context).store.pending(update.effective_user.id)
    if pending:
        await _complete(update, context, pending["id"], save=False)
    else:
        await _reply(update, "Tidak ada draf yang menunggu konfirmasi.")


@private_handler
async def cmd_riwayat(update, context):
    category = " ".join(context.args) or None
    owner = update.effective_user.id
    if category is not None and category not in CATEGORIES:
        await _reply(update, "Kategori tidak dikenali. Gunakan /kategori atau ketik “cek riwayat makan”.")
        return
    with tool_context(_service(context), owner, _request_key(update)):
        result = await asyncio.to_thread(history_reply, category=category)
    await _reply(update, result.text)


@private_handler
async def cmd_detail(update, context):
    expense_id = context.args[0] if len(context.args) == 1 else ""
    if not re.fullmatch(r"[0-9]{1,19}", expense_id) or not 0 < int(expense_id) <= 2**63 - 1:
        await _reply(update, "Gunakan /detail [id_transaksi].")
        return
    with tool_context(_service(context), update.effective_user.id, _request_key(update)):
        result = await asyncio.to_thread(management_reply, f"detail transaksi #{expense_id}")
    await _reply(update, result.text)


async def _report(update, context, period):
    await _reply(update, make_report(_service(context).store, update.effective_user.id, period))


@private_handler
async def cmd_laporan(update, context):
    await _report(update, context, "hari_ini")


@private_handler
async def cmd_laporan_minggu(update, context):
    await _report(update, context, "minggu_ini")


@private_handler
async def cmd_laporan_bulan(update, context):
    await _report(update, context, "bulan_ini")


async def _export(update, context, period, *, category=None):
    with tempfile.TemporaryDirectory(prefix="finbot-export-") as directory:
        path = await asyncio.to_thread(export_excel, _service(context).store, update.effective_user.id,
                                       period, directory, category=category)
        with path.open("rb") as document:
            await update.effective_message.reply_document(document=document, filename="pengeluaran.xlsx",
                                                          caption="Transaksi milikmu; rincian item pada sheet terpisah.")


@private_handler
async def cmd_export(update, context):
    await _export(update, context, "bulan_ini")


@private_handler
async def cmd_export_semua(update, context):
    await _export(update, context, "semua")


@private_handler
async def cmd_budget(update, context):
    if len(context.args) < 2:
        await _reply(update, "Gunakan /budget [nama kategori] [nominal tanpa pemisah ribuan].")
        return
    category = " ".join(context.args[:-1])
    if category not in CATEGORIES:
        raise ValueError("Kategori tidak dikenali. Gunakan /kategori.")
    amount = money_minor(context.args[-1], "Budget")
    _service(context).store.set_budget(update.effective_user.id, category, amount)
    await _reply(update, f"Budget {category}: {rupiah(amount)} per bulan. Ini acuan, bukan pembatas transaksi.")


@private_handler
async def cmd_kategori(update, context):
    budgets = {row["kategori"]: row["nominal_minor"] for row in _service(context).store.budgets(update.effective_user.id)}
    await _reply(update, "Kategori transaksi:\n" + "\n".join(
        category + (f" — budget {rupiah(budgets[category])}" if category in budgets else "") for category in CATEGORIES))


@private_handler
async def cmd_hapus(update, context):
    if len(context.args) != 1 or not context.args[0].isdigit():
        await _reply(update, "Gunakan /hapus [id_transaksi].")
        return
    draft = _service(context).stage_delete(update.effective_user.id, _request_key(update), expense_id=int(context.args[0]))
    await _show_draft(update, draft)


@private_handler
async def cmd_hapus_semua(update, context):
    draft = _service(context).stage_delete(update.effective_user.id, _request_key(update))
    await _show_draft(update, draft)


async def _settings(update, context):
    mode = _service(context).store.photo_mode(update.effective_user.id)
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("✓ Satu tahap" if mode == "single" else "Satu tahap", callback_data="mode:single"),
        InlineKeyboardButton("✓ Dua tahap" if mode == "two_stage" else "Dua tahap", callback_data="mode:two_stage"),
    ]])
    await _reply(update, "Mode foto akunmu: " + ("Satu tahap — SS-FT." if mode == "single"
                 else "Dua tahap — SS-FT + saran Qwen.") +
                 "\n\nSatu tahap membaca nama, kuantitas dan nominal yang tersedia."
                 "\nDua tahap menambahkan saran label/kategori; angka asli tidak ditulis ulang."
                 "\nBerlaku untuk foto berikutnya. Draf aktif tidak diubah."
                 "\nKeduanya tetap memakai Qwen untuk percakapan. Draf harus kamu periksa sebelum Simpan.",
                 keyboard=keyboard)


@private_handler
async def cmd_settings(update, context):
    await _settings(update, context)


@private_handler
async def cmd_draft(update, context):
    draft = _service(context).store.pending(update.effective_user.id)
    if draft:
        await _show_draft(update, draft, detailed=True)
    else:
        await _reply(update, "Tidak ada draf aktif. Mau mencatat pengeluaran atau cek laporan?")


@private_handler
async def cmd_reset_context(update, context):
    _service(context).store.clear_context(update.effective_user.id)
    _clear_social_history(context, update.effective_user.id)
    await _reply(update, "Filter percakapan sudah direset. Transaksi, draf, dan mode fotomu tetap ada.")


async def _inference(context, function, *args, **kwargs):
    # Keep the gate held until the real worker returns; do not cancel a live
    # inference thread with asyncio.wait_for and then release the GPU gate early.
    waiting = context.bot_data.get("waiting_inference", 0)
    if waiting >= context.bot_data.get("max_queue", 4):
        raise ValueError("Antrean model sedang penuh. Tunggu sebentar lalu coba lagi, ya.")
    context.bot_data["waiting_inference"] = waiting + 1
    gate = context.bot_data.setdefault("inference_gate", asyncio.Semaphore(1))
    try:
        async with gate:
            return await asyncio.to_thread(function, *args, **kwargs)
    finally:
        context.bot_data["waiting_inference"] -= 1


async def _typing(update, context):
    bot = getattr(context, "bot", None)
    if bot:
        try:
            await bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
        except Exception:
            logger.debug("typing_indicator_unavailable")


def _clear_social_history(context, owner):
    history = context.bot_data.get("social_history")
    if history is not None:
        history.clear(owner)


def _write_reply(text, reply, history):
    if reply.voice:
        low = text.casefold()
        style = {"lanjutan": bool(FOLLOWUP.match(low)), "panjang": (
            "jelaskan seperlunya" if re.search(r"\b(?:jelas(?:in|kan)|kenapa|gimana|bagaimana)\b", low) else "singkat")}
        reply.text = compose(text, reply.voice, reply.text, facts=reply.facts, history=history, style=style)
    return reply


def _answer(text, shortcut, history):
    reply = shortcut or respond(text)
    return _write_reply(text, reply, history)


async def _download_photo(photo):
    if photo.file_size and photo.file_size > 20 * 1024 * 1024:
        raise ValueError("Foto melebihi 20 MB.")
    file = await photo.get_file()
    return bytes(await file.download_as_bytearray())


async def _finish_reread(update, context, draft, content, *, crop):
    service = _service(context)
    user_id = update.effective_user.id
    await _typing(update, context)
    try:
        amount, raw, metadata = await _inference(context, read_receipt_total, content, crop=crop)
    except ValueError as exc:
        raise ValueError(f"{exc}\nKirim foto lanjutan dengan caption “bagian bawah struk”. Draf sebelumnya masih ada.") from None
    revised = service.complete_receipt_total(user_id, draft, _request_key(update), amount,
                                             footer={"asli": raw, "model": metadata})
    await _show_draft(update, revised)


@private_handler
async def handle_photo(update, context):
    service = _service(context)
    user_id = update.effective_user.id
    existing = service.store.by_request(user_id, _request_key(update))
    if existing:
        await _show_draft(update, existing)
        return
    pending = service.store.pending(user_id)
    if pending:
        caption = (getattr(update.effective_message, "caption", None) or "").strip().casefold()
        receipt = _receipt_entry(pending)
        if receipt and receipt["validasi"]["status"] in {"estimasi", "perlu_total"} and caption == "bagian bawah struk":
            content = await _download_photo(update.effective_message.photo[-1])
            await _finish_reread(update, context, pending, content, crop=False)
            return
        await _reply(update, "Selesaikan draf sebelumnya atau gunakan /batal sebelum mengirim foto baru.")
        return
    mode = service.store.photo_mode(user_id)  # Snapshot: later settings affect only future requests.
    await _reply(update, "Aku cek struknya sebentar, ya 📸")
    photo = update.effective_message.photo[-1]
    content = await _download_photo(photo)
    expense = await _inference(context, process_receipt, content, mode=mode, allow_partial=True)
    draft = service.stage_receipt(user_id, expense, _request_key(update), photo_file_id=getattr(photo, "file_id", None))
    await _show_draft(update, draft)


@private_handler
async def handle_text(update, context):
    service = _service(context)
    user_id = update.effective_user.id
    text = update.effective_message.text.strip()
    existing = service.store.by_request(user_id, _request_key(update))
    if existing:
        await _show_draft(update, existing)
        return
    pending = service.store.pending(user_id)
    answer = text.lower()
    receipt = _receipt_entry(pending)
    typed = RECEIPT_AMOUNT.fullmatch(text.rstrip("!")) if receipt else None
    if receipt and (typed or (receipt["validasi"]["status"] == "perlu_total" and re.fullmatch(USER_MONEY, text, re.I))):
        revised = service.complete_receipt_total(user_id, pending, _request_key(update), user_amount(typed[1] if typed else text))
        await _show_draft(update, revised)
        return
    if answer == "ya hapus":
        if pending and pending["kind"] == "delete":
            await _complete(update, context, pending["id"], save=True)
        else:
            await _reply(update, "Belum ada penghapusan yang menunggu konfirmasi.")
        return
    if pending and answer in YES | NO:
        if answer in YES and pending["kind"] == "delete":
            await _reply(update, "Kalau sudah yakin, tekan Hapus atau balas “ya hapus”.")
            return
        await _complete(update, context, pending["id"], save=answer in YES)
        return
    if answer in YES | NO:
        await _reply(update, "Tidak ada draf yang menunggu konfirmasi; tidak ada transaksi baru disimpan.")
        return
    history = context.bot_data.setdefault("social_history", SocialHistory())
    with tool_context(service, user_id, _request_key(update)):
        shortcut = social_reply(text)
        response = None if shortcut else await asyncio.to_thread(respond, text, direct_only=True)
        if response is not None and response.voice and not context.bot_data.get("waiting_inference"):
            response = await _inference(context, _write_reply, text, response, history.recent(user_id))
        if response is None:
            if shortcut and context.bot_data.get("waiting_inference", 0) >= context.bot_data.get("max_queue", 4):
                await _reply(update, shortcut.text)
                return
            # A question stays a question even when a draft exists.
            await _typing(update, context)
            response = await _inference(context, _answer, text, shortcut, history.recent(user_id))
    if response.kind == "draft":
        await _show_draft(update, response.draft)
    elif response.kind == "settings":
        await _settings(update, context)
    elif response.kind == "export":
        await _reply(update, response.text + response.notice)
        await _export(update, context, response.period, category=response.category)
    else:
        await _reply(update, response.text + response.notice)
        if response.voice and not response.facts and not re.search(r"\d", text):
            history.remember(user_id, text, response.text)


@private_handler
async def handle_callback(update, context):
    query = update.callback_query
    await query.answer()
    data = query.data
    user_id = update.effective_user.id
    store = _service(context).store
    if data in ("mode:single", "mode:two_stage"):
        store.set_photo_mode(user_id, data.split(":")[1])
        await _settings(update, context)
        return
    if isinstance(data, str) and re.fullmatch(r"reread:[0-9a-f]{32}", data):
        existing = store.by_request(user_id, _request_key(update))
        if existing:
            await _show_draft(update, existing)
            return
        draft = store.get_draft(user_id, data.split(":")[1])
        receipt = _receipt_entry(draft)
        if not receipt or receipt["validasi"]["status"] not in {"estimasi", "perlu_total"}:
            raise ValueError("Struk menunggu total tidak ditemukan. Coba buka /draf.")
        file_id = draft["payload"].get("photo_file_id")
        if not file_id:
            await _reply(update, "Kirim foto bagian bawah struk dengan caption “bagian bawah struk”. Rincian sebelumnya tetap ada.")
            return
        file = await context.bot.get_file(file_id)
        content = bytes(await file.download_as_bytearray())
        await _finish_reread(update, context, draft, content, crop=True)
        return
    if isinstance(data, str) and re.fullmatch(r"preview:[0-9a-f]{32}", data):
        draft = store.get_draft(user_id, data.split(":")[1])
        if not draft or draft["status"] != "pending" or "expenses" not in draft["payload"]:
            raise ValueError("Catatan yang menunggu konfirmasi tidak ditemukan.")
        await _show_draft(update, draft, detailed=True)
        return
    if isinstance(data, str) and re.fullmatch(r"cats:[0-9a-f]{32}", data):
        draft_id = data.split(":")[1]
        draft = store.get_draft(user_id, draft_id)
        if not draft or draft["status"] != "pending" or "expenses" not in draft["payload"]:
            raise ValueError("Draf tidak ditemukan atau sudah selesai.")
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton(category, callback_data=f"cat:{draft_id}:{i}")]
            for i, category in enumerate(CATEGORIES)])
        await _reply(update, "Pilih kategori untuk seluruh transaksi pada draf ini. Nominal tidak diubah.", keyboard=keyboard)
        return
    if isinstance(data, str) and re.fullmatch(r"cat:[0-9a-f]{32}:\d{1,2}", data):
        _, draft_id, index = data.split(":")
        if int(index) >= len(CATEGORIES):
            raise ValueError("Kategori tidak dikenali.")
        draft = store.set_draft_category(user_id, draft_id, CATEGORIES[int(index)])
        await _show_draft(update, draft)
        return
    if not isinstance(query.data, str) or not re.fullmatch(r"(?:confirm|cancel):[0-9a-f]{32}", query.data):
        raise ValueError("Tombol tidak dikenali.")
    action, draft_id = query.data.split(":", 1)
    await _complete(update, context, draft_id, save=action == "confirm")
    try:
        await query.edit_message_reply_markup(reply_markup=None)
    except Exception:
        # Delivery/edit failures cannot undo a committed, idempotent action.
        logger.info("confirmation_keyboard_not_edited")


@private_handler
async def handle_document(update, context):
    await _reply(update, "Kirim gambar sebagai foto Telegram, satu foto berisi satu struk. Dokumen/PDF belum didukung.")


async def handle_error(update, context):
    # PTB's default traceback logging may contain HTTP URLs or private updates.
    logger.warning("telegram_error exception=%s", type(context.error).__name__)


def main():
    load_environment()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or token == "your_telegram_bot_token_here":
        raise SystemExit("Konfigurasikan TELEGRAM_BOT_TOKEN secara lokal sebelum menjalankan bot.")
    permitted = allowed_users()
    max_queue = int(os.getenv("FINBOT_MAX_QUEUE", "4"))
    context_ttl = int(os.getenv("FINBOT_CONTEXT_TTL_SECONDS", "1800"))
    if not 1 <= max_queue <= 16 or not 60 <= context_ttl <= 86400:
        raise SystemExit("FINBOT_MAX_QUEUE harus 1–16 dan FINBOT_CONTEXT_TTL_SECONDS harus 60–86400.")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s", level=logging.INFO)
    # HTTP request URLs can contain the bot token. Do not log them.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    store = ExpenseStore()
    store.initialize()
    try:
        application = Application.builder().token(token).concurrent_updates(8).build()
    except Exception:
        raise SystemExit("Bot belum dapat disiapkan. Periksa format token dan dependensi lokal; token tidak ditampilkan.") from None
    application.bot_data["expense_service"] = ExpenseService(store)
    application.bot_data["allowed_users"] = permitted
    application.bot_data["max_queue"] = max_queue
    application.bot_data["social_history"] = SocialHistory(ttl=context_ttl)
    commands = {
        "start": cmd_start, "help": cmd_help, "batal": cmd_batal,
        "riwayat": cmd_riwayat, "detail": cmd_detail,
        "laporan": cmd_laporan, "laporan_minggu": cmd_laporan_minggu, "laporan_bulan": cmd_laporan_bulan,
        "export": cmd_export, "export_semua": cmd_export_semua,
        "budget": cmd_budget, "kategori": cmd_kategori,
        "hapus": cmd_hapus, "hapus_semua": cmd_hapus_semua,
        "pengaturan": cmd_settings, "settings": cmd_settings, "draf": cmd_draft,
        "reset_konteks": cmd_reset_context,
    }
    for command, handler in commands.items():
        application.add_handler(CommandHandler(command, handler))
    application.add_handler(CallbackQueryHandler(handle_callback))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_error_handler(handle_error)
    logger.info("Finance-Bot %s siap; inferensi lokal; database demo terpisah.", VERSION)
    try:
        application.run_polling()
    except Exception as exc:
        logger.error("polling_stopped exception=%s", type(exc).__name__)
        raise SystemExit("Bot berhenti. Periksa konfigurasi, koneksi Telegram, dan layanan lokal.") from None


if __name__ == "__main__":
    main()
