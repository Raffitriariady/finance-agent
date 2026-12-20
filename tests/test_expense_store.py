import copy
import sqlite3
import tempfile
import unittest
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.helpers import receipt_expense, text_expense
from tools.expense_service import ExpenseService
from tools.expense_store import ExpenseStore, PendingDraftError


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "test.db"
        self.store = ExpenseStore(self.path)
        self.store.initialize()
        self.service = ExpenseService(self.store)

    def save(self, user=11, key="one", expense=None):
        draft = self.service.stage(user, [expense or receipt_expense()], key)
        return self.store.confirm(user, draft["id"])

    def test_no_io_on_construction(self):
        path = Path(self.temp.name) / "not-created" / "empty.db"
        ExpenseStore(path)
        self.assertFalse(path.parent.exists())

    def test_legacy_database_refused_without_modification(self):
        path = Path(self.temp.name) / "legacy.db"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE transaksi(id INTEGER)")
            conn.execute("INSERT INTO transaksi VALUES (123)")
        with self.assertRaises(ValueError):
            ExpenseStore(path).initialize()
        with closing(sqlite3.connect(path)) as conn:
            self.assertEqual(conn.execute("SELECT id FROM transaksi").fetchall(), [(123,)])
            self.assertIsNone(conn.execute("SELECT name FROM sqlite_master WHERE name='app_users'").fetchone())

    def test_draft_is_not_a_transaction_until_confirmed(self):
        draft = self.service.stage(11, [receipt_expense()], "one")
        self.assertEqual(self.store.summary(11, "semua")["jumlah_transaksi"], 0)
        self.assertIsNotNone(self.store.pending(11))
        self.store.confirm(11, draft["id"])
        self.assertEqual(self.store.summary(11, "semua")["jumlah_transaksi"], 1)

    def test_one_receipt_one_parent_with_multiple_items(self):
        expense = receipt_expense()
        expense["items"].append(copy.deepcopy(expense["items"][0]))
        result = self.save(expense=expense)
        self.assertEqual(len(result["expense_ids"]), 1)
        row = self.store.get_expense(11, result["expense_ids"][0])
        self.assertEqual(row["total_minor"], 12320000)
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM expense_items").fetchone()[0], 2)

    def test_two_users_cannot_read_confirm_cancel_or_delete_each_other(self):
        draft = self.service.stage(11, [receipt_expense()], "one")
        self.assertIsNone(self.store.get_draft(22, draft["id"]))
        self.assertFalse(self.store.cancel(22, draft["id"]))
        with self.assertRaises(ValueError):
            self.store.confirm(22, draft["id"])
        result = self.store.confirm(11, draft["id"])
        self.assertEqual(self.store.list_expenses(22, "semua"), [])
        self.assertIsNone(self.store.get_expense(22, result["expense_ids"][0]))
        with self.assertRaises(ValueError):
            self.service.stage_delete(22, "delete", expense_id=result["expense_ids"][0])

    def test_missing_or_invalid_identity_fails_closed(self):
        for owner in (None, True, 0, -1, "11"):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                self.store.list_expenses(owner)

    def test_repeated_confirmation_and_request_are_idempotent(self):
        draft = self.service.stage(11, [receipt_expense()], "one")
        self.assertEqual(draft["id"], self.service.stage(11, [receipt_expense()], "one")["id"])
        first = self.store.confirm(11, draft["id"])
        self.assertEqual(first, self.store.confirm(11, draft["id"]))
        self.assertEqual(self.store.summary(11, "semua")["jumlah_transaksi"], 1)

    def test_concurrent_confirmation_creates_one_transaction(self):
        draft = self.service.stage(11, [receipt_expense()], "one")
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.store.confirm(11, draft["id"]), range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.store.summary(11, "semua")["jumlah_transaksi"], 1)

    def test_restart_retains_pending_confirmation(self):
        draft = self.service.stage(11, [receipt_expense()], "one")
        restarted = ExpenseStore(self.path)
        self.assertEqual(restarted.pending(11)["id"], draft["id"])
        restarted.confirm(11, draft["id"])
        self.assertEqual(self.store.summary(11, "semua")["jumlah_transaksi"], 1)

    def test_cancellation_and_stale_button_cannot_approve_new_draft(self):
        first = self.service.stage(11, [receipt_expense()], "one")
        self.assertTrue(self.store.cancel(11, first["id"]))
        self.assertEqual(self.store.get_draft(11, first["id"])["payload"], {})
        second = self.service.stage(11, [receipt_expense()], "two")
        with self.assertRaises(ValueError):
            self.store.confirm(11, first["id"])
        self.assertEqual(self.store.pending(11)["id"], second["id"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])

    def test_pending_draft_cannot_be_replaced_silently(self):
        self.service.stage(11, [receipt_expense()], "one")
        with self.assertRaises(PendingDraftError):
            self.service.stage(11, [receipt_expense()], "two")

    def test_failed_batch_rolls_back_every_transaction(self):
        good = receipt_expense()
        bad = copy.deepcopy(good)
        bad["nama"] = ""
        draft = self.store.create_draft(11, "bad-batch", {"expenses": [good, bad]})
        with self.assertRaises(ValueError):
            self.store.confirm(11, draft["id"])
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM expense_items").fetchone()[0], 0)

    def test_empty_storage_draft_cannot_confirm_as_zero_transactions(self):
        draft = self.store.create_draft(11, "empty", {"expenses": []})
        with self.assertRaises(ValueError):
            self.store.confirm(11, draft["id"])

    def test_delete_is_confirmed_scoped_and_removes_details(self):
        self.save(user=11)
        self.save(user=22)
        deletion = self.service.stage_delete(11, "delete")
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 1)
        result = self.store.confirm(11, deletion["id"])
        self.assertEqual(result["deleted_count"], 1)
        self.assertEqual(self.store.list_expenses(11, "semua"), [])
        self.assertEqual(len(self.store.list_expenses(22, "semua")), 1)
        with self.store.connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM expense_items").fetchone()[0], 1)
        self.assertEqual(self.store.get_draft(11, deletion["id"])["payload"], {})

    def test_budgets_are_user_scoped(self):
        self.store.set_budget(11, "Makanan & Minuman", 10000000)
        self.store.set_budget(22, "Makanan & Minuman", 20000000)
        self.assertEqual(self.store.budgets(11)[0]["nominal_minor"], 10000000)
        self.assertEqual(self.store.budgets(22)[0]["nominal_minor"], 20000000)

    def test_text_batch_stores_separate_expenses_atomically(self):
        draft = self.service.stage(11, [text_expense(), text_expense("Ojek", 8000)], "text")
        result = self.store.confirm(11, draft["id"])
        self.assertEqual(len(result["expense_ids"]), 2)
        self.assertEqual(self.store.summary(11)["total_minor"], 2300000)


if __name__ == "__main__":
    unittest.main()
