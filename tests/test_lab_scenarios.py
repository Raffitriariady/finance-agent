"""Supplementary lab fault injection: temporary DB and mocked Telegram/models.

These are not live black-box results. Run alongside the real Telegram scenarios.
"""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import main
from tests.helpers import text_expense
from tests.test_bot_routes import update
from tools.expense_service import ExpenseService
from tools.expense_store import ExpenseStore


class LabFaultTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "fault.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)
        self.context = SimpleNamespace(bot_data={"expense_service": self.service}, args=[])

    async def test_U09_item_insert_failure_rolls_back_parent_and_can_retry(self):
        draft = self.service.stage(11, [text_expense()], "fault")
        # A deliberately failing child write after the parent INSERT. Never
        # modify the operator's actual database to simulate this scenario.
        with self.store.connection() as conn:
            conn.execute("CREATE TRIGGER simulated_disk_failure BEFORE INSERT ON expense_items "
                         "BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.confirm(11, draft["id"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM expense_items").fetchone()[0], 0)
            conn.execute("DROP TRIGGER simulated_disk_failure")
        self.store.confirm(11, draft["id"])
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)

    async def test_U12_photo_model_failure_does_not_create_draft_or_expense(self):
        request = update(text=None)
        file = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(b"synthetic")))
        request.effective_message.photo = [SimpleNamespace(file_size=100, get_file=AsyncMock(return_value=file))]
        with patch("main.process_receipt", side_effect=ValueError("Layanan model tidak tersedia.")):
            await main.handle_photo(request, self.context)
        self.assertIsNone(self.store.pending(11))
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertIn("tidak tersedia", request.effective_message.reply_text.call_args.args[0])

    async def test_U12_excel_send_failure_does_not_change_saved_data(self):
        draft = self.service.stage(11, [text_expense()], "saved")
        self.store.confirm(11, draft["id"])
        request = update()
        request.effective_message.reply_document.side_effect = RuntimeError("synthetic network failure")
        await main.cmd_export_semua(request, self.context)
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
        self.assertIn("belum dapat diselesaikan", request.effective_message.reply_text.call_args.args[0])
