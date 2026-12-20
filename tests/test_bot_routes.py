import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import main
from agent import agent, tools as agent_tools
from tests.helpers import receipt_expense, text_expense
from tools.expense_service import ExpenseService, tool_context
from tools.expense_store import ExpenseStore


def update(text="makan 15rb", *, user=11, request=1, chat_type="private", callback=None):
    message = SimpleNamespace(text=text, photo=[], reply_text=AsyncMock(), reply_document=AsyncMock())
    return SimpleNamespace(effective_user=SimpleNamespace(id=user),
                           effective_chat=SimpleNamespace(type=chat_type),
                           effective_message=message, update_id=request, callback_query=callback)


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "test.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)

    def test_tool_requires_trusted_context(self):
        with self.assertRaises(ValueError):
            agent_tools.tool_lihat_transaksi()

    def test_owner_and_confirmation_cannot_be_forged_by_model(self):
        with tool_context(self.service, 11, "forged"):
            for params in ({"periode": "semua", "user_id": 22}, {"confirmed": True}):
                result = json.loads(agent_tools.jalankan_tool("lihat_transaksi", params))
                self.assertIn("error", result)
            self.assertIn("error", json.loads(agent_tools.jalankan_tool("confirm", {"user_id": 11})))
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    def test_direct_route_creates_pending_not_confirmed(self):
        with tool_context(self.service, 11, "direct"), patch(
            "tools.receipt_pipeline.parse_expense_text", return_value=[text_expense()]):
            response = agent.jalankan_agent("makan 15rb")
        self.assertIn("DRAF", response)
        self.assertIsNotNone(self.store.pending(11))
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    def test_react_recording_route_also_only_creates_pending(self):
        response = SimpleNamespace(message=SimpleNamespace(content=(
            'ACTION: catat_pengeluaran\nPARAMS: {"items":[{"nama":"Makan","harga":15000,"qty":1}],"tanggal":"hari ini"}'
        )))
        with tool_context(self.service, 11, "react"), patch("agent.agent._react_chat", return_value=response):
            result = agent.jalankan_agent("tolong catat makan 15rb?")
        self.assertIn("DRAF", result)
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    def test_direct_history_and_report_only_read_current_owner(self):
        for owner in (11, 22):
            draft = self.service.stage(owner, [text_expense(f"Pemilik {owner}", owner * 1000)], "save")
            self.store.confirm(owner, draft["id"])
        with tool_context(self.service, 11, "read"):
            history = agent.jalankan_agent("lihat semua riwayat")
            report = agent.jalankan_agent("laporan hari ini")
        self.assertIn("Pemilik 11", history)
        self.assertNotIn("Pemilik 22", history)
        self.assertIn("Rp 11.000", report)
        self.assertNotIn("Rp 22.000", report)

    def test_direct_routes_honor_last_period_not_silently_current_month(self):
        with tool_context(self.service, 11, "period"), patch(
                "agent.tools.tool_buat_laporan", return_value="report") as report:
            agent.jalankan_agent("laporan bulan lalu")
        report.assert_called_once_with(periode="bulan_lalu", format="singkat")
        for text, period in (("riwayat minggu lalu", "minggu_lalu"),
                             ("riwayat 2026-10", "2026-10"), ("semua riwayat", "semua")):
            with self.subTest(text=text), tool_context(self.service, 11, "period"), patch(
                    "agent.tools.tool_lihat_transaksi", return_value="[]") as history:
                agent.jalankan_agent(text)
            self.assertEqual(history.call_args.kwargs["periode"], period)

    def test_import_does_not_initialize_any_database(self):
        script = (
            "from unittest.mock import patch; import sys; "
            "guard=patch('sqlite3.connect',side_effect=AssertionError('unexpected database access')); "
            "guard.start(); import main; "
            "assert 'tools.database' not in sys.modules; "
            "assert 'tools.google_sheets' not in sys.modules; "
            "print('safe import')"
        )
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("safe import", result.stdout)


class TelegramRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "test.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)
        self.context = SimpleNamespace(bot_data={"expense_service": self.service}, args=[])

    async def test_text_confirm_repeat_and_cancel_flow(self):
        first = update()
        with patch("tools.receipt_pipeline.parse_expense_text", return_value=[text_expense()]):
            await main.handle_text(first, self.context)
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        messages = "\n".join(call.args[0] for call in first.effective_message.reply_text.call_args_list)
        self.assertIn("DRAF", messages)
        await main.handle_text(update("ya", request=2), self.context)
        await main.handle_text(update("ya", request=3), self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
        with patch("tools.receipt_pipeline.parse_expense_text", return_value=[text_expense()]):
            await main.handle_text(update(request=4), self.context)
        await main.handle_text(update("tidak", request=5), self.context)
        self.assertIsNone(self.store.pending(11))
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)

    async def test_photo_draft_confirmed_as_one_transaction(self):
        first = update(text=None)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"synthetic")))
        first.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        with patch("main.process_receipt", return_value=receipt_expense()) as parser:
            await main.handle_photo(first, self.context)
        self.assertEqual(parser.call_count, 1)
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        await main.handle_text(update("ya", request=2), self.context)
        rows = self.store.list_expenses(11, "semua")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["total_minor"], 12320000)

    async def test_group_request_never_calls_agent_or_reads_records(self):
        request = update(chat_type="group")
        with patch("main.agent.jalankan_agent") as runner:
            await main.handle_text(request, self.context)
        runner.assert_not_called()
        self.assertIn("chat pribadi", request.effective_message.reply_text.call_args.args[0])

    async def test_second_user_cannot_confirm_foreign_callback(self):
        draft = self.service.stage(11, [receipt_expense()], "owner-draft")
        query = SimpleNamespace(data=f"confirm:{draft['id']}", answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
        await main.handle_callback(update(user=22, callback=query), self.context)
        self.assertIsNotNone(self.store.pending(11))
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    async def test_repeated_callback_does_not_duplicate_expense(self):
        draft = self.service.stage(11, [receipt_expense()], "draft")
        query = SimpleNamespace(data=f"confirm:{draft['id']}", answer=AsyncMock(), edit_message_reply_markup=AsyncMock())
        await main.handle_callback(update(callback=query), self.context)
        await main.handle_callback(update(callback=query, request=2), self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)

    async def test_plain_text_response_does_not_interpret_markdown(self):
        request = update()
        await main._reply(request, "[nama]*_test_", keyboard=None)
        self.assertNotIn("parse_mode", request.effective_message.reply_text.call_args.kwargs)

    async def test_error_logging_does_not_include_private_exception_message(self):
        context = SimpleNamespace(error=RuntimeError("synthetic-secret-and-private-data"))
        with self.assertLogs("main", level="WARNING") as logs:
            await main.handle_error(None, context)
        self.assertNotIn("synthetic-secret-and-private-data", "\n".join(logs.output))
        self.assertIn("RuntimeError", "\n".join(logs.output))

    async def test_long_preview_sends_every_item_before_confirmation(self):
        request = update()
        await main._reply(request, "awal\n" + "baris\n" * 1000 + "akhir", keyboard="button")
        calls = request.effective_message.reply_text.call_args_list
        self.assertGreater(len(calls), 1)
        self.assertTrue(calls[-1].args[0].endswith("akhir"))
        self.assertEqual(calls[-1].kwargs["reply_markup"], "button")
        self.assertTrue(all(call.kwargs["reply_markup"] is None for call in calls[:-1]))

    async def test_application_registers_handlers_without_connecting(self):
        with patch("main.logging.basicConfig"), \
                patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "123456:synthetic-test-token"}), \
                patch("main.ExpenseStore", return_value=self.store), \
                patch("telegram.ext.Application.run_polling") as polling:
            main.main()
        polling.assert_called_once()


if __name__ == "__main__":
    unittest.main()
