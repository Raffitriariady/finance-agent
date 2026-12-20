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
from functools import wraps
from time import perf_counter

from dotenv import load_dotenv

load_dotenv(override=True)

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters

from agent import agent
from agent.bot_prompts import HELP_MESSAGE, WELCOME_MESSAGE
from tools.expense_service import ExpenseService, tool_context
from tools.expense_store import ExpenseStore
from tools.expense_validation import CATEGORIES, money_minor, rupiah
from tools.expense_views import export_excel, format_detail, format_draft, format_history, format_saved, make_report
from tools.receipt_pipeline import process_receipt


logger = logging.getLogger(__name__)
YES = {"ya", "yes", "oke", "ok", "simpan", "save", "y"}
NO = {"tidak", "no", "batal", "cancel", "t", "n"}


def _service(context):
    return context.bot_data["expense_service"]


def _request_key(update):
    return f"telegram:{update.update_id}"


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
        locks = context.bot_data.setdefault("user_locks", {})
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


async def _show_draft(update, draft):
    if draft["status"] == "confirmed":
        await _reply(update, "Permintaan ini sudah diproses; tidak ada perubahan baru.\n" + format_saved(draft["result"]))
        return
    if draft["status"] == "cancelled":
        await _reply(update, "Permintaan ini sebelumnya sudah dibatalkan.")
        return
    label = "Hapus" if draft["kind"] == "delete" else "Simpan"
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton(label, callback_data=f"confirm:{draft['id']}"),
        InlineKeyboardButton("Batal", callback_data=f"cancel:{draft['id']}"),
    ]])
    await _reply(update, format_draft(draft), keyboard=keyboard)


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
    context.bot_data.setdefault("histories", {})[update.effective_user.id] = []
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
    await _reply(update, format_history(_service(context).store, update.effective_user.id, category=category))


@private_handler
async def cmd_detail(update, context):
    if len(context.args) != 1 or not context.args[0].isdigit():
        await _reply(update, "Gunakan /detail [id_transaksi].")
        return
    await _reply(update, format_detail(_service(context).store, update.effective_user.id, int(context.args[0])))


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


async def _export(update, context, period):
    with tempfile.TemporaryDirectory(prefix="finbot-export-") as directory:
        path = await asyncio.to_thread(export_excel, _service(context).store, update.effective_user.id, period, directory)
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
        await _reply(update, "Selesaikan draf sebelumnya atau gunakan /batal sebelum mengirim foto baru.")
        return
    mode = os.getenv("FINANCE_RECEIPT_MODE", "ssft")
    await _reply(update, "Membaca struk dengan SS-FT dan menyiapkan draf. Mohon tunggu."
                 if mode == "ssft" else "Membaca struk dengan VLM dan LLM. Mohon tunggu.")
    photo = update.effective_message.photo[-1]
    if photo.file_size and photo.file_size > 20 * 1024 * 1024:
        raise ValueError("Foto melebihi 20 MB.")
    file = await photo.get_file()
    content = bytes(await file.download_as_bytearray())
    gate = context.bot_data.setdefault("inference_gate", asyncio.Semaphore(1))
    async with gate:
        expense = await asyncio.to_thread(process_receipt, content)
    draft = service.stage(user_id, [expense], _request_key(update))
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
    if pending:
        if answer in YES | NO:
            await _complete(update, context, pending["id"], save=answer in YES)
        else:
            await _reply(update, "Masih ada draf aktif. Balas ya/tidak, gunakan tombol pada draf, atau /batal.")
        return
    if answer in YES | NO:
        await _reply(update, "Tidak ada draf yang menunggu konfirmasi; tidak ada transaksi baru disimpan.")
        return
    if answer in {"hapus semua riwayat", "hapus semua transaksi", "hapus semua data", "kosongkan riwayat"}:
        await _show_draft(update, service.stage_delete(user_id, _request_key(update)))
        return
    await _reply(update, "Memproses pesan. Pengeluaran baru akan ditampilkan untuk konfirmasi.")
    histories = context.bot_data.setdefault("histories", {})
    history = histories.setdefault(user_id, [])
    gate = context.bot_data.setdefault("inference_gate", asyncio.Semaphore(1))
    with tool_context(service, user_id, _request_key(update)):
        async with gate:
            response = await asyncio.to_thread(agent.jalankan_agent, text, history)
    history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": response}])
    histories[user_id] = history[-10:]
    draft = service.store.by_request(user_id, _request_key(update))
    if draft:
        await _show_draft(update, draft)
    else:
        await _reply(update, response)


@private_handler
async def handle_callback(update, context):
    query = update.callback_query
    await query.answer()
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
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token or token == "your_telegram_bot_token_here":
        raise SystemExit("Konfigurasikan TELEGRAM_BOT_TOKEN secara lokal sebelum menjalankan bot.")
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
    application = Application.builder().token(token).concurrent_updates(8).build()
    application.bot_data["expense_service"] = ExpenseService(store)
    commands = {
        "start": cmd_start, "help": cmd_help, "batal": cmd_batal,
        "riwayat": cmd_riwayat, "detail": cmd_detail,
        "laporan": cmd_laporan, "laporan_minggu": cmd_laporan_minggu, "laporan_bulan": cmd_laporan_bulan,
        "export": cmd_export, "export_semua": cmd_export_semua,
        "budget": cmd_budget, "kategori": cmd_kategori,
        "hapus": cmd_hapus, "hapus_semua": cmd_hapus_semua,
    }
    for command, handler in commands.items():
        application.add_handler(CommandHandler(command, handler))
    application.add_handler(CallbackQueryHandler(handle_callback))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_error_handler(handle_error)
    logger.info("Bot v2 siap; database legacy tidak dimigrasikan; Google Sheets tidak dipanggil.")
    try:
        application.run_polling()
    except Exception as exc:
        logger.error("polling_stopped exception=%s", type(exc).__name__)
        raise SystemExit("Bot berhenti. Periksa konfigurasi, koneksi Telegram, dan layanan lokal.") from None


if __name__ == "__main__":
    main()
