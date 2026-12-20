import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from tests.helpers import receipt_expense, text_expense
from finbot.tools.service import ExpenseService
from finbot.tools.store import ExpenseStore
from finbot.tools.views import export_excel, format_draft, format_detail, make_report


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "test.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)

    def save(self, user_id, expense, key="one"):
        draft = self.service.stage(user_id, [expense], key)
        return self.store.confirm(user_id, draft["id"])["expense_ids"][0]

    def test_preview_contains_all_items_and_exact_total(self):
        expense = receipt_expense(total=125000)
        draft = self.service.stage(11, [expense], "preview")
        preview = format_draft(draft)
        self.assertIn("Rp 125.000", preview)
        self.assertIn("Rp 123.200", preview)
        self.assertIn("berbeda dari total di struk", preview)
        self.assertIn("Mie Goreng", preview)
        self.assertNotIn("Validasi:", preview)
        self.assertIn("Mau kusimpan?", preview)
        details = format_draft(draft, detailed=True)
        self.assertIn("tidak_konsisten", details)
        self.assertIn("MIE GRNG", details)

    def test_report_and_workbook_use_parent_total_not_sum_of_items(self):
        expense_id = self.save(11, receipt_expense())
        self.save(22, text_expense("Data akun lain", 9000))
        report = make_report(self.store, 11, "semua")
        self.assertIn("Rp 123.200", report)
        self.assertIn("Jumlah transaksi: 1", report)
        self.assertNotIn("Data akun lain", report)
        path = export_excel(self.store, 11, "semua", Path(self.temp.name) / "exports")
        workbook = load_workbook(path, data_only=True)
        self.addCleanup(workbook.close)
        transactions = list(workbook["Transaksi"].values)
        self.assertEqual(len(transactions), 3)  # header, one expense, total
        self.assertEqual(transactions[1][6], 123200)
        self.assertEqual(transactions[2][6], 123200)
        self.assertEqual(list(workbook["Rincian Item"].values)[1][6], 112000)
        self.assertNotIn("Data akun lain", str(transactions))
        self.assertIn("Mie Goreng", format_detail(self.store, 11, expense_id))
        self.assertIn("tidak ditemukan", format_detail(self.store, 22, expense_id))

    def test_excel_strings_cannot_become_formulas(self):
        self.save(11, text_expense("=HYPERLINK(\"https://invalid.example\")"))
        path = export_excel(self.store, 11, "semua", self.temp.name)
        workbook = load_workbook(path, data_only=False)
        self.addCleanup(workbook.close)
        self.assertEqual(workbook["Transaksi"]["C2"].data_type, "s")
        self.assertEqual(workbook["Rincian Item"]["D2"].data_type, "s")

    def test_export_includes_more_than_old_1000_row_limit(self):
        for batch in range(21):
            draft = self.service.stage(11, [text_expense() for _ in range(50)], f"batch:{batch}")
            self.store.confirm(11, draft["id"])
        path = export_excel(self.store, 11, "semua", self.temp.name)
        workbook = load_workbook(path, data_only=True)
        self.addCleanup(workbook.close)
        self.assertEqual(workbook["Transaksi"].max_row, 1052)
        self.assertEqual(workbook["Transaksi"].cell(1052, 7).value, 1050 * 15000)


if __name__ == "__main__":
    unittest.main()
