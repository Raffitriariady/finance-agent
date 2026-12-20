import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image
from finbot import telegram_app as app
from finbot.agent.conversation import Reply
from finbot.tools.service import ExpenseService
from finbot.tools.store import ExpenseStore
from tests.helpers import receipt_without_final_total, text_expense


def update(text="berapa pengeluaran bulan ini", *, user=11, request=1, chat_type="private", callback=None):
    msg = SimpleNamespace(text=text, photo=[], reply_text=AsyncMock(), reply_document=AsyncMock())
    return SimpleNamespace(effective_user=SimpleNamespace(id=user),
                           effective_chat=SimpleNamespace(type=chat_type, id=user),
                           effective_message=msg, update_id=request, callback_query=callback)


def query(data):
    return SimpleNamespace(data=data, answer=AsyncMock(), edit_message_reply_markup=AsyncMock())


def messages(request):
    return "\n".join(c.args[0] for c in request.effective_message.reply_text.call_args_list)


def model_response(obj):
    return {"message": {"content": json.dumps(obj)}, "done_reason": "stop"}


class TelegramTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "mock-telegram.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)
        self.context = SimpleNamespace(bot_data={"expense_service": self.service}, args=[])

    async def test_question_works_while_pending_without_confirm_or_replacing(self):
        draft = self.service.stage(11, [text_expense("Pending", 10000)], "pending")
        request = update()
        with patch("finbot.agent.conversation.plan_message", return_value={"action": "summary", "period": "bulan_ini", "category": "all"}), \
                patch("finbot.models.chat", side_effect=ValueError("synthetic voice failure")):
            await app.handle_text(request, self.context)
        self.assertIn("Belum ada pengeluaran", messages(request))
        self.assertNotIn("Selesaikan draf", messages(request))
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    async def test_identity_is_available_even_when_model_queue_is_full(self):
        self.context.bot_data["waiting_inference"] = 4
        draft = self.service.stage(11, [text_expense()], "pending")
        with patch("finbot.telegram_app.respond") as agent:
            for i, text in enumerate(("siapa kamu", "tes siapa kamu"), 1):
                request = update(text, request=i)
                await app.handle_text(request, self.context)
                self.assertIn("Aku FinBot", messages(request))
                self.assertNotIn("/riwayat", messages(request))
        agent.assert_not_called()
        self.assertEqual(self.store.pending(11)["id"], draft["id"])

    async def test_help_command_still_displays_full_menu(self):
        request = update("/help")
        await app.cmd_help(request, self.context)
        self.assertIn("/export_semua", messages(request))
        self.assertIn("/pengaturan", messages(request))

    async def test_chat_followup_reads_only_confirmed_transactions(self):
        expenses = [text_expense("Makan", 25000), text_expense("Parkir", 9000)]
        expenses[0]["kategori"], expenses[1]["kategori"] = "Makanan & Minuman", "Transportasi"
        draft = self.service.stage(11, expenses, "initial")
        self.store.confirm(11, draft["id"])
        pending = self.service.stage(11, [text_expense("Pending", 1000000)], "pending")
        with patch("finbot.models.chat", side_effect=[
            model_response({"text": "Dari catatanmu [[PERIODE]], ada [[JUMLAH]] transaksi dengan total [[TOTAL]]."}),
            model_response({"text": "Khusus [[KATEGORI]] [[PERIODE]], kamu mencatat [[TOTAL]] dari [[JUMLAH]] transaksi."}),
        ]) as model:
            total = update("berapa nih pengeluaran aku bulan ini?", request=1)
            followup = update("kalau makan aja?", request=2)
            await app.handle_text(total, self.context)
            await app.handle_text(followup, self.context)
        self.assertIn("Rp 34.000", messages(total))
        self.assertIn("Dari catatanmu", messages(total))
        self.assertIn("Rp 25.000", messages(followup))
        self.assertIn("Khusus Makanan & Minuman", messages(followup))
        self.assertIn("belum ikut dihitung", messages(followup))
        self.assertNotIn("Rp 1.000.000", messages(total) + messages(followup))
        self.assertEqual(self.store.pending(11)["id"], pending["id"])
        payload = json.loads(model.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(payload["cara_menjawab"], {"lanjutan": True, "panjang": "singkat"})
        self.assertNotIn("25.000", str(payload))

    async def test_clear_history_and_total_do_not_wait_for_a_full_model_queue(self):
        draft = self.service.stage(11, [text_expense("Kopi", 19000)], "previous")
        self.store.confirm(11, draft["id"])
        self.context.bot_data["waiting_inference"] = 4
        with patch("finbot.models.chat") as model:
            history = update("cek riwayat minggu ini", request=1)
            total = update("berapa pengeluaran aku bulan ini?", request=2)
            await app.handle_text(history, self.context)
            await app.handle_text(total, self.context)
        model.assert_not_called()
        self.assertIn("Kopi", messages(history))
        self.assertIn("Rp 19.000", messages(total))
        self.assertNotIn("Antrean", messages(history) + messages(total))

    async def test_search_detail_and_category_change_use_shown_transaction_only(self):
        for owner, name in ((11, "Kopi pagi"), (11, "Kopi malam"), (22, "Kopi privat")):
            draft = self.service.stage(owner, [text_expense(name, 18000)], name)
            self.store.confirm(owner, draft["id"])
        with patch("finbot.models.chat") as model:
            search = update("cari transaksi kopi", request=1)
            await app.handle_text(search, self.context)
            self.assertNotIn("privat", messages(search))
            detail = update("lihat yang kedua", request=2)
            await app.handle_text(detail, self.context)
            self.assertIn("Kopi pagi", messages(detail))
            preview = update("ganti kategori ke makanan", request=3)
            await app.handle_text(preview, self.context)
            draft = self.store.pending(11)
            self.assertIn("Makanan & Minuman", messages(preview))
            self.assertEqual(self.store.summary(11, category="Makanan & Minuman")["total_minor"], 0)
            await app.handle_callback(update(callback=query(f"confirm:{draft['id']}"), request=4), self.context)
        model.assert_not_called()
        self.assertEqual(self.store.summary(11, category="Makanan & Minuman")["total_minor"], 1800000)
        self.assertEqual(self.store.summary(22, category="Makanan & Minuman")["total_minor"], 0)
        self.assertEqual(self.store.summary(11)["total_minor"], 3600000)

    async def test_budget_chat_counts_only_own_confirmed_monthly_spending(self):
        for owner, amount in ((11, 530000), (22, 100000)):
            expense = text_expense("Makan", amount)
            expense["kategori"] = "Makanan & Minuman"
            draft = self.service.stage(owner, [expense], f"save-{owner}")
            self.store.confirm(owner, draft["id"])
        pending_expense = text_expense("Pending", 900000)
        pending_expense["kategori"] = "Makanan & Minuman"
        pending = self.service.stage(11, [pending_expense], "pending")
        with patch("finbot.models.chat") as model:
            await app.handle_text(update("set budget makan Rp500 ribu", request=1), self.context)
            result = update("sisa budget makan bulan ini berapa?", request=2)
            await app.handle_text(result, self.context)
        model.assert_not_called()
        self.assertIn("Rp 530.000 dari Rp 500.000", messages(result))
        self.assertIn("melewati budget Rp 30.000", messages(result))
        self.assertEqual(self.store.budgets(22), [])
        self.assertEqual(self.store.pending(11)["id"], pending["id"])

    async def test_natural_delete_all_requires_explicit_confirmation_and_keeps_other_accounts(self):
        for owner in (11, 22):
            draft = self.service.stage(owner, [text_expense("Makan", 16000)], f"save-{owner}")
            self.store.confirm(owner, draft["id"])
        self.context.bot_data["waiting_inference"] = 4
        with patch("finbot.models.chat") as model:
            unclear = update("hapus pengeluaran", request=1)
            await app.handle_text(unclear, self.context)
            self.assertIn("Yang mana", messages(unclear))
            self.assertIsNone(self.store.pending(11))
            delete = update("hapus riwayat semua pencatatan", request=2)
            await app.handle_text(delete, self.context)
            self.assertIn("seluruh riwayat", messages(delete))
            self.assertIn("Rp 16.000", messages(delete))
            staged = self.store.pending(11)
            await app.handle_text(update("ya", request=3), self.context)
            self.assertEqual(self.store.pending(11)["id"], staged["id"])
            self.assertEqual(self.store.summary(11)["total_minor"], 1600000)
            await app.handle_text(update("ya hapus", request=4), self.context)
            await app.handle_callback(update(callback=query(f"confirm:{staged['id']}"), request=5), self.context)
        model.assert_not_called()
        self.assertEqual(self.store.summary(11)["total_minor"], 0)
        self.assertEqual(self.store.summary(22)["total_minor"], 1600000)

    async def test_qwen_writes_intro_and_followup_with_owner_only_history(self):
        answers = [
            model_response({"text": "Aku FinBot! Kirim foto struk kalau mau mulai mencatat."}),
            model_response({"text": "Singkatnya, aku temanmu buat cek catatan belanja lewat Telegram."}),
            model_response({"text": "Aku FinBot, bot pencatat pengeluaranmu."}),
        ]
        with patch("finbot.models.chat", side_effect=answers) as model:
            first = update("siapa kamu", request=1)
            again = update("sekali lagi kamu itu bot apa", request=2)
            other = update("siapa kamu", user=22, request=3)
            for request in (first, again, other):
                await app.handle_text(request, self.context)
        self.assertIn("Kirim foto struk", messages(first))
        self.assertIn("Singkatnya", messages(again))
        self.assertNotEqual(messages(first), messages(again))
        self.assertEqual(model.call_count, 3)
        packet = json.loads(model.call_args_list[1].kwargs["messages"][1]["content"])
        self.assertEqual(packet["obrolan_terakhir"][0]["pengguna"], "siapa kamu")
        self.assertIn("Kirim foto struk", packet["obrolan_terakhir"][0]["finbot"])
        self.assertNotIn("obrolan_terakhir", json.loads(model.call_args_list[2].kwargs["messages"][1]["content"]))
        self.assertIsNone(self.store.pending(11))

    async def test_unknown_topic_blocked_without_inference_for_explicit_example(self):
        request = update("bisa bantu bikin tugas kuliah?")
        with patch("finbot.models.chat") as model:
            await app.handle_text(request, self.context)
        model.assert_not_called()
        self.assertIn("fokus bantu", messages(request))
        self.assertIsNone(self.store.pending(11))

    async def test_identity_falls_back_when_qwen_is_unavailable(self):
        request = update("siapa kamu")
        with patch("finbot.models.chat", side_effect=ValueError("unavailable")) as model:
            await app.handle_text(request, self.context)
        model.assert_called_once()
        self.assertIn("Aku FinBot", messages(request))
        self.assertNotIn("/export_semua", messages(request))

    async def test_clear_recording_uses_only_the_parser_then_confirmation(self):
        request = update("hari ini makan siang 25000 rupiah")
        calls = [model_response({"transaksi": [{"nama": "Makan", "tanggal": "hari ini",
                                                 "items": [{"nama": "Makan", "harga": 25000, "qty": 1}],
                                                 "kategori_saran": "Makanan & Minuman"}]})]
        with patch("finbot.models.chat", side_effect=calls) as model:
            await app.handle_text(request, self.context)
        self.assertEqual(model.call_count, 1)
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertIn("Belum masuk catatanmu. Mau kusimpan?", messages(request))
        await app.handle_text(update("ya", request=2), self.context)
        await app.handle_text(update("ya", request=3), self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
        self.assertEqual(self.store.summary(11)["total_minor"], 2500000)

    async def test_single_lunch_persists_as_one_expense_with_two_distinct_items(self):
        request = update("tadi aku makan siang nasi goreng 12rb dan es teh 4rb")
        with patch("finbot.models.chat", return_value=model_response({"action": "record"})) as model:
            await app.handle_text(request, self.context)
        model.assert_called_once()
        preview = messages(request)
        self.assertIn("satu pengeluaran", preview)
        self.assertIn("• Nasi goreng — Rp 12.000\n• Es teh — Rp 4.000", preview)
        self.assertIn("Total: Rp 16.000", preview)
        self.assertEqual(self.store.summary(11)["jumlah_transaksi"], 0)
        saved = update("ya", request=2)
        await app.handle_text(saved, self.context)
        await app.handle_text(update("ya", request=3), self.context)
        self.assertIn("1 transaksi, total Rp 16.000", messages(saved))
        rows = self.store.list_expenses(11, "semua")
        self.assertEqual(len(rows), 1)
        self.assertEqual([item["nama"] for item in rows[0]["data"]["items"]], ["Nasi goreng", "Es teh"])
        self.assertEqual(self.store.summary(11)["total_minor"], 1600000)

    async def test_actual_photo_path_rich_items_and_one_parent(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(stream, "PNG")
        request = update(text=None)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(stream.getvalue())))
        request.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        raw = {"menu": [{"nm": "KOPI", "cnt": "2", "unitprice": "15000", "price": "30000"}],
               "total": {"total_price": "30000"}}
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), \
                patch("finbot.models.chat", return_value=model_response(raw)) as model:
            await app.handle_photo(request, self.context)
        model.assert_called_once()
        self.assertIn("× 2", messages(request))
        self.assertIn("Harga satuan: Rp 15.000", messages(request))
        self.assertIn("Rp 30.000", messages(request))
        self.assertNotIn("Mode foto:", messages(request))
        draft = self.store.pending(11)
        details = update(callback=query(f"preview:{draft['id']}"), request=2)
        await app.handle_callback(details, self.context)
        self.assertIn("Mode foto: Satu tahap — SS-FT", messages(details))
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        await app.handle_callback(update(callback=query(f"confirm:{draft['id']}"), request=3), self.context)
        row = self.store.list_expenses(11, "semua")
        self.assertEqual(len(row), 1)
        self.assertEqual(len(row[0]["data"]["items"]), 1)
        self.assertEqual(row[0]["data"]["items"][0]["qty"], "2")

    async def test_photo_mode_passed_to_pipeline_per_user(self):
        self.store.set_photo_mode(11, "two_stage")
        request = update(text=None)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"mock")))
        request.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        with patch("finbot.telegram_app.process_receipt", return_value=text_expense()) as pipeline:
            await app.handle_photo(request, self.context)
        self.assertEqual(pipeline.call_args.kwargs["mode"], "two_stage")
        self.assertEqual(self.store.photo_mode(22), "single")

    async def test_photo_estimate_is_disclosed_and_only_counted_after_confirmation(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(stream, "PNG")
        request = update(text=None)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(stream.getvalue())))
        request.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        raw = receipt_without_final_total()
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), \
                patch("finbot.models.chat", return_value=model_response(raw)):
            await app.handle_photo(request, self.context)
        self.assertIn("Subtotal: Rp 82.313", messages(request))
        self.assertIn("Pajak: Rp 8.231", messages(request))
        self.assertIn("Total perkiraan: Rp 90.544", messages(request))
        self.assertNotIn("Total di struk", messages(request))
        self.assertEqual(self.store.summary(11)["total_minor"], 0)
        draft = self.store.pending(11)
        callback = f"confirm:{draft['id']}"
        await app.handle_callback(update(callback=query(callback), request=2), self.context)
        await app.handle_callback(update(callback=query(callback), request=3), self.context)
        saved, = self.store.list_expenses(11)
        self.assertEqual(saved["validation_status"], "estimasi")
        self.assertEqual(saved["total_minor"], 9054400)
        self.assertEqual(len(saved["data"]["items"]), 9)
        self.assertEqual(self.store.summary(11)["total_minor"], 9054400)

    async def test_type_missing_total_keeps_items_and_rotates_old_confirmation(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(stream, "PNG")
        request = update(text=None, request=1)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(stream.getvalue())))
        request.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        raw = receipt_without_final_total()
        raw["sub_total"]["tax_price"] = "10%"
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), \
                patch("finbot.models.chat", return_value=model_response(raw)) as model:
            await app.handle_photo(request, self.context)
            draft = self.store.pending(11)
            self.assertIn("Subtotal item yang terbaca: Rp 82.313", messages(request))
            self.assertNotIn("Simpan", [button.text for row in
                             request.effective_message.reply_text.call_args.kwargs["reply_markup"].inline_keyboard for button in row])
            await app.handle_text(update("ya", request=2), self.context)
            typed = update("totalnya Rp90.544", request=3)
            await app.handle_text(typed, self.context)
            await app.handle_text(typed, self.context)
            revised = self.store.pending(11)
            self.assertNotEqual(draft["id"], revised["id"])
            self.assertIn("Total dari kamu: Rp 90.544", messages(typed))
            await app.handle_callback(update(callback=query(f"confirm:{draft['id']}"), request=4), self.context)
            self.assertEqual(self.store.summary(11)["total_minor"], 0)
            await app.handle_callback(update(callback=query(f"confirm:{revised['id']}"), request=5), self.context)
        model.assert_called_once()
        saved, = self.store.list_expenses(11)
        self.assertEqual(len(saved["data"]["items"]), 9)
        self.assertIsNone(saved["data"]["validasi"]["total_tercetak_minor"])
        self.assertEqual(saved["validation_status"], "nominal_pengguna")
        self.assertEqual(saved["total_minor"], 9054400)

    async def test_reread_uses_owned_photo_and_keeps_original_items(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(stream, "PNG")
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(stream.getvalue())))
        self.context.bot = SimpleNamespace(get_file=AsyncMock(return_value=file))
        request = update(text=None)
        request.effective_message.photo = [SimpleNamespace(file_size=100, file_id="test-file", get_file=AsyncMock(return_value=file))]
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), patch("finbot.models.chat", side_effect=[
            model_response(receipt_without_final_total()), model_response({"total": {"total_price": "90,550"}}),
        ]) as model:
            await app.handle_photo(request, self.context)
            draft = self.store.pending(11)
            callback = f"reread:{draft['id']}"
            await app.handle_callback(update(user=22, callback=query(callback), request=2), self.context)
            self.context.bot.get_file.assert_not_called()
            await app.handle_callback(update(callback=query(callback), request=3), self.context)
        self.context.bot.get_file.assert_awaited_once_with("test-file")
        self.assertEqual(model.call_count, 2)
        self.assertTrue(all(call.kwargs["role"] == "vision" for call in model.call_args_list))
        revised, = self.store.pending(11)["payload"]["expenses"]
        self.assertEqual(revised["total_minor"], 9055000)
        self.assertEqual(len(revised["items"]), 9)
        self.assertIsNone(revised["asli"]["total"]["total_price"])
        self.assertTrue(revised["validasi"]["total_dari_baca_ulang"])
        self.assertEqual(self.store.summary(11)["total_minor"], 0)

    async def test_footer_photo_with_caption_can_finish_the_same_receipt_after_restart(self):
        stream = io.BytesIO()
        Image.new("RGB", (400, 300), "white").save(stream, "PNG")
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(stream.getvalue())))
        original = update(text=None, request=1)
        original.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        raw = receipt_without_final_total()
        del raw["sub_total"]["tax_price"]
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), patch("finbot.models.chat", side_effect=[
            model_response(raw), model_response({"total": {"total_price": "90,544"}}),
        ]) as model:
            await app.handle_photo(original, self.context)
            reopened = ExpenseStore(self.store.path)
            self.context.bot_data = {"expense_service": ExpenseService(reopened)}
            footer = update(text=None, request=2)
            footer.effective_message.caption = "bagian bawah struk"
            footer.effective_message.photo = original.effective_message.photo
            await app.handle_photo(footer, self.context)
            await app.handle_text(update("simpan", request=3), self.context)
            await app.handle_photo(footer, self.context)
        self.assertEqual(model.call_count, 2)
        row, = reopened.list_expenses(11)
        self.assertEqual(row["total_minor"], 9054400)
        self.assertEqual(len(row["data"]["items"]), 9)

    async def test_correcting_a_printed_total_discloses_both_values_before_saving(self):
        from tests.helpers import receipt_expense
        original = self.service.stage(11, [receipt_expense()], "printed")
        request = update("koreksi total jadi Rp125.000")
        await app.handle_text(request, self.context)
        self.assertIn("Total dari kamu: Rp 125.000", messages(request))
        self.assertIn("Total di struk: Rp 123.200", messages(request))
        revised = self.store.pending(11)
        self.assertNotEqual(original["id"], revised["id"])
        await app.handle_callback(update(callback=query(f"confirm:{revised['id']}"), request=2), self.context)
        row, = self.store.list_expenses(11, "semua")
        self.assertEqual(row["total_minor"], 12500000)
        self.assertEqual(row["data"]["validasi"]["total_tercetak_minor"], 12320000)

    async def test_mode_callback_does_not_change_pending_draft(self):
        draft = self.service.stage(11, [text_expense()], "pending")
        await app.handle_callback(update(callback=query("mode:two_stage")), self.context)
        self.assertEqual(self.store.photo_mode(11), "two_stage")
        self.assertEqual(self.store.get_draft(11, draft["id"])["payload"], draft["payload"])

    async def test_group_and_allowlist_block_before_models(self):
        with patch("finbot.telegram_app.respond") as runner:
            await app.handle_text(update(chat_type="group"), self.context)
            self.context.bot_data["allowed_users"] = {22}
            await app.handle_text(update(), self.context)
        runner.assert_not_called()
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    async def test_foreign_callback_cannot_confirm_or_categorize(self):
        draft = self.service.stage(11, [text_expense()], "owner")
        for data in (f"confirm:{draft['id']}", f"cat:{draft['id']}:1", f"cats:{draft['id']}", f"preview:{draft['id']}"):
            request = update(user=22, callback=query(data))
            await app.handle_callback(request, self.context)
            self.assertNotIn("Mau kusimpan?", messages(request))
        self.assertEqual(self.store.get_draft(11, draft["id"])["payload"], draft["payload"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    async def test_category_callback_updates_only_own_draft(self):
        draft = self.service.stage(11, [text_expense()], "owner")
        await app.handle_callback(update(callback=query(f"cat:{draft['id']}:1")), self.context)
        revised = self.store.pending(11)
        self.assertEqual(revised["payload"]["expenses"][0]["kategori"], "Transportasi")
        self.assertEqual(revised["payload"]["expenses"][0]["total_minor"],
                         draft["payload"]["expenses"][0]["total_minor"])
        self.store.confirm(11, draft["id"])
        await app.handle_callback(update(callback=query(f"cat:{draft['id']}:2")), self.context)
        self.assertEqual(self.store.list_expenses(11, "semua")[0]["kategori"], "Transportasi")

    async def test_start_recovers_draft_and_reset_only_clears_filters(self):
        draft = self.service.stage(11, [text_expense()], "pending")
        self.store.set_photo_mode(11, "two_stage")
        self.store.set_context(11, {"period": "bulan_lalu", "category": None, "action": "summary"})
        request = update()
        await app.cmd_start(request, self.context)
        self.assertIn("Belum masuk catatanmu. Mau kusimpan?", messages(request))
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        self.assertEqual(self.store.context(11), {})
        self.assertEqual(self.store.photo_mode(11), "two_stage")

    async def test_replayed_update_does_not_call_model_again(self):
        draft = self.service.stage(11, [text_expense()], "telegram:1")
        with patch("finbot.telegram_app.respond") as runner:
            await app.handle_text(update(), self.context)
        runner.assert_not_called()
        self.assertEqual(self.store.pending(11)["id"], draft["id"])

    async def test_send_failure_after_commit_does_not_duplicate(self):
        draft = self.service.stage(11, [text_expense()], "pending")
        request = update(callback=query(f"confirm:{draft['id']}"))
        request.effective_message.reply_text.side_effect = [RuntimeError("synthetic send failure"), None]
        await app.handle_callback(request, self.context)
        await app.handle_callback(update(callback=query(f"confirm:{draft['id']}"), request=2), self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)

    async def test_model_failure_no_new_draft(self):
        request = update("tadi beli kopi 25000")
        with patch("finbot.telegram_app.respond", side_effect=ValueError("Model belum bisa digunakan.")):
            await app.handle_text(request, self.context)
        self.assertIsNone(self.store.pending(11))
        self.assertIn("Model belum", messages(request))

    async def test_queue_is_bounded_and_full_queue_does_not_run_work(self):
        self.context.bot_data["waiting_inference"] = 4
        runner = Mock()
        with self.assertRaisesRegex(ValueError, "Antrean"):
            await app._inference(self.context, runner)
        runner.assert_not_called()

    async def test_queue_counter_restored_after_failure(self):
        runner = Mock(side_effect=ValueError("synthetic"))
        with self.assertRaises(ValueError):
            await app._inference(self.context, runner)
        self.assertEqual(self.context.bot_data["waiting_inference"], 0)

    async def test_safe_plain_text_chunking(self):
        request = update()
        await app._reply(request, "[nama]*_test_\n" + "baris\n"*1000 + "akhir", keyboard="buttons")
        calls = request.effective_message.reply_text.call_args_list
        self.assertGreater(len(calls), 1)
        self.assertNotIn("parse_mode", calls[0].kwargs)
        self.assertEqual(calls[-1].kwargs["reply_markup"], "buttons")
        self.assertTrue(calls[-1].args[0].endswith("akhir"))

    async def test_error_log_does_not_contain_private_exception(self):
        with self.assertLogs("finbot.telegram_app", level="WARNING") as logs:
            await app.handle_error(None, SimpleNamespace(error=RuntimeError("synthetic-secret")))
        self.assertNotIn("synthetic-secret", "\n".join(logs.output))

    async def test_export_send_failure_keeps_confirmed_data(self):
        draft = self.service.stage(11, [text_expense()], "saved")
        self.store.confirm(11, draft["id"])
        request = update()
        request.effective_message.reply_document.side_effect = RuntimeError("synthetic network failure")
        await app.cmd_export_semua(request, self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
        self.assertIn("belum dapat diselesaikan", messages(request))

    async def test_typing_failure_does_not_prevent_query(self):
        request = update()
        self.context.bot = SimpleNamespace(send_chat_action=AsyncMock(side_effect=RuntimeError("network")))
        with patch("finbot.telegram_app.respond", return_value=Reply("Catatanmu tersedia.")):
            await app.handle_text(request, self.context)
        self.assertIn("Catatanmu tersedia", messages(request))

    async def test_registers_handlers_without_polling_network(self):
        with patch("finbot.telegram_app.load_environment"), \
                patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123456:synthetic-test-token",
                                        "FINBOT_ALLOWED_USERS": "", "FINBOT_MAX_QUEUE": "4"}), \
                patch("finbot.telegram_app.ExpenseStore", return_value=self.store), \
                patch("finbot.telegram_app.logging.basicConfig"), \
                patch("telegram.ext.Application.run_polling") as polling:
            app.main()
        polling.assert_called_once()


class IsolationTests(unittest.TestCase):
    def test_import_does_not_load_any_env_database_or_network(self):
        script = (
            "from unittest.mock import patch; import sys; "
            "patch('sqlite3.connect', side_effect=AssertionError('database import')).start(); "
            "patch('dotenv.load_dotenv', side_effect=AssertionError('dotenv import')).start(); "
            "patch('socket.create_connection', side_effect=AssertionError('network import')).start(); "
            "import main, run_models; from finbot.tools import receipts; from finbot.agent import conversation; "
            "assert 'tools.database' not in sys.modules; assert 'agent' not in sys.modules; print('safe')"
        )
        result = subprocess.run([sys.executable, "-B", "-c", script],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
