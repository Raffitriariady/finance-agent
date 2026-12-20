import copy
from contextlib import closing
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from finbot.config import ROOT, database_path
from finbot.tools.service import ExpenseService
from finbot.tools.store import ExpenseStore
from tests.helpers import text_expense


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "isolated.db"
        self.store = ExpenseStore(self.path)
        self.store.initialize()
        self.service = ExpenseService(self.store)

    def test_default_single_mode_read_does_not_create_user(self):
        self.assertEqual(self.store.photo_mode(11), "single")
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM app_users").fetchone()[0], 0)

    def test_mode_per_user_persists_restart(self):
        self.store.set_photo_mode(11, "two_stage")
        self.store.set_photo_mode(22, "single")
        restarted = ExpenseStore(self.path)
        self.assertEqual(restarted.photo_mode(11), "two_stage")
        self.assertEqual(restarted.photo_mode(22), "single")
        with self.assertRaises(ValueError):
            restarted.set_photo_mode(11, "legacy")

    def test_mode_change_does_not_mutate_existing_draft(self):
        draft = self.service.stage(11, [text_expense()], "draft")
        self.store.set_photo_mode(11, "two_stage")
        self.assertEqual(self.store.get_draft(11, draft["id"])["payload"], draft["payload"])

    def test_context_owner_ttl_reset_and_no_raw_records(self):
        state = {"period": "bulan_ini", "category": None, "action": "summary"}
        self.store.set_context(11, state, now=100)
        self.assertEqual(self.store.context(11, now=120, ttl=60), state)
        self.assertEqual(self.store.context(22, now=120, ttl=60), {})
        self.assertEqual(self.store.context(11, now=161, ttl=60), {})
        with self.assertRaises(ValueError):
            self.store.set_context(11, dict(state, raw_response="private"))
        self.store.clear_context(22)
        self.assertEqual(self.store.context(11, now=120, ttl=60), state)
        self.store.clear_context(11)
        self.assertEqual(self.store.context(11, now=120, ttl=60), {})

    def test_category_only_pending_owner_changes_no_money(self):
        draft = self.service.stage(11, [text_expense()], "draft")
        before = copy.deepcopy(draft["payload"])
        with self.assertRaises(ValueError):
            self.store.set_draft_category(22, draft["id"], "Transportasi")
        revised = self.store.set_draft_category(11, draft["id"], "Transportasi")
        self.assertEqual(revised["payload"]["expenses"][0]["kategori"], "Transportasi")
        self.assertEqual(revised["payload"]["expenses"][0]["total_minor"], before["expenses"][0]["total_minor"])
        self.store.confirm(11, draft["id"])
        with self.assertRaises(ValueError):
            self.store.set_draft_category(11, draft["id"], "Kesehatan")

    def test_reusing_old_v2_database_is_refused_without_migration(self):
        path = Path(self.temp.name) / "old-v2.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE expenses(id INTEGER)")
            conn.execute("INSERT INTO expenses VALUES (99)")
        with self.assertRaises(ValueError):
            ExpenseStore(path).initialize()
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute("SELECT id FROM expenses").fetchall(), [(99,)])
            self.assertIsNone(conn.execute("SELECT name FROM sqlite_master WHERE name='finbot_meta'").fetchone())

    def test_relative_database_path_anchored_to_standalone_folder(self):
        with patch.dict(os.environ, {"FINBOT_DB_PATH": "data/demo.db"}):
            self.assertEqual(database_path(), (ROOT / "data/demo.db").resolve())
        with patch.dict(os.environ, {"FINBOT_DB_PATH": "data/finance_v2.db"}), self.assertRaises(ValueError):
            database_path()

    def test_owner_required_for_settings_and_context(self):
        for value in (None, True, 0, "11"):
            for method in (self.store.photo_mode, self.store.context, self.store.clear_context):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    method(value)

    def test_actual_child_write_failure_rolls_back_and_retry_once(self):
        draft = self.service.stage(11, [text_expense()], "fault")
        with self.store.connection() as conn:
            conn.execute("CREATE TRIGGER fail_item BEFORE INSERT ON expense_items "
                         "BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.confirm(11, draft["id"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM expense_items").fetchone()[0], 0)
            conn.execute("DROP TRIGGER fail_item")
        self.store.confirm(11, draft["id"])
        self.store.confirm(11, draft["id"])
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
