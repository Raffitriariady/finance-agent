import copy
import unittest
from datetime import date

from tests.helpers import receipt, receipt_expense
from finbot.tools.validation import build_receipt_expense, build_text_expenses, money_minor, rupiah, transaction_date


class ReceiptValidationTests(unittest.TestCase):
    def test_tax_total_is_not_overwritten(self):
        expense = receipt_expense()
        self.assertEqual(expense["total_minor"], 12320000)
        self.assertEqual(expense["validasi"]["status"], "konsisten")
        self.assertEqual(expense["validasi"]["total_kalkulasi_minor"], 12320000)

    def test_mismatch_keeps_printed_total(self):
        expense = receipt_expense(total=125000)
        self.assertEqual(expense["total_minor"], 12500000)
        self.assertEqual(expense["validasi"]["status"], "tidak_konsisten")
        self.assertEqual(expense["validasi"]["total_kalkulasi_minor"], 12320000)

    def test_llm_cannot_change_numbers_or_add_items(self):
        raw = receipt()
        snapshot = copy.deepcopy(raw)
        expense = build_receipt_expense(raw, {"total": 1, "merchant": "Palsu", "items": [
            {"index": 0, "nama": "Mie Goreng", "qty": 1000, "subtotal": 1}]})
        self.assertEqual(expense["total_minor"], 12320000)
        self.assertEqual(expense["merchant"], "Toko Uji")
        self.assertEqual(expense["items"][0]["qty"], "2")
        self.assertEqual(expense["items"][0]["nama_asli"], "MIE GRNG")
        self.assertEqual(raw, snapshot)
        self.assertEqual(expense["asli"], snapshot)

    def test_added_or_duplicated_interpretation_index_rejected(self):
        for entries in ([{"index": 1, "nama": "Tambahan"}], [{"index": 0}, {"index": 0}], [{"index": True}]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                build_receipt_expense(receipt(), {"items": entries})

    def test_included_tax_is_not_added_twice(self):
        raw = receipt(total=112000)
        raw["komponen"][0]["perlakuan"] = "termasuk"
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "konsisten")
        self.assertEqual(expense["validasi"]["total_kalkulasi_minor"], 11200000)

    def test_discount_service_and_negative_rounding(self):
        raw = receipt(total=106950, komponen=[
            {"label_asli": "Diskon", "jenis": "diskon", "nominal": 10000, "perlakuan": "kurang"},
            {"label_asli": "Service", "jenis": "layanan", "nominal": 5000, "perlakuan": "tambah"},
            {"label_asli": "Pembulatan", "jenis": "pembulatan", "nominal": -50, "perlakuan": "tambah"},
        ])
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "konsisten")
        self.assertEqual(expense["total_minor"], 10695000)

    def test_negative_discount_is_not_subtracted_twice(self):
        raw = receipt(total=101950, komponen=[
            {"label_asli": "Diskon -10000", "jenis": "diskon", "nominal": -10000, "perlakuan": "kurang"},
            {"label_asli": "Pembulatan -50", "jenis": "pembulatan", "nominal": -50, "perlakuan": "kurang"},
        ])
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "konsisten")
        self.assertEqual(expense["komponen"][0]["nominal_minor"], -1000000)

    def test_negative_discount_rate_matches_its_magnitude(self):
        raw = receipt(total=100800, komponen=[{
            "label_asli": "Diskon 10%", "jenis": "diskon", "nominal": -11200,
            "persen": 10, "dasar": 112000, "perlakuan": "kurang",
        }])
        self.assertEqual(build_receipt_expense(raw)["validasi"]["status"], "konsisten")

    def test_rate_calculated_only_from_available_printed_base(self):
        raw = receipt()
        raw["komponen"][0].update(nominal=None, dasar=None)
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "belum_terverifikasi")
        expense = build_receipt_expense(raw, {"komponen": [
            {"index": 0, "jenis": "pajak", "perlakuan": "tambah", "dasar_ref": "subtotal_struk"}]})
        self.assertEqual(expense["validasi"]["status"], "konsisten")
        self.assertTrue(expense["komponen"][0]["dihitung_dari_persen"])

    def test_rate_amount_disagreement_is_flagged(self):
        raw = receipt()
        raw["komponen"][0]["nominal"] = 12000
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "tidak_konsisten")

    def test_unknown_fee_semantics_do_not_become_zero(self):
        raw = receipt()
        raw["komponen"][0]["perlakuan"] = "tidak_diketahui"
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["validasi"]["status"], "belum_terverifikasi")
        self.assertIsNone(expense["validasi"]["total_kalkulasi_minor"])

    def test_partial_reading_not_called_verified(self):
        for changes in ({"rincian_lengkap": False}, {"items": []}, {"subtotal": None, "items": []}):
            expense = build_receipt_expense(receipt(**changes))
            self.assertNotEqual(expense["validasi"]["status"], "konsisten")
            self.assertEqual(expense["total_minor"], 12320000)

    def test_invalid_total_is_not_overwritten(self):
        for total in (0, -1, True, "NaN", "Infinity", "Rp123.200"):
            with self.subTest(total=total), self.assertRaises(ValueError):
                build_receipt_expense(receipt(total=total))

    def test_estimate_does_not_add_inclusive_tax_twice_or_replace_missing_printed_total(self):
        raw = receipt(total=None)
        raw["komponen"][0]["perlakuan"] = "termasuk"
        expense = build_receipt_expense(raw)
        self.assertEqual(expense["total_minor"], 11200000)
        self.assertIsNone(expense["validasi"]["total_tercetak_minor"])
        self.assertEqual(expense["validasi"]["status"], "estimasi")
        raw["komponen"][0]["nominal"] = None
        with self.assertRaises(ValueError):
            build_receipt_expense(raw)

    def test_foreign_or_unknown_currency_is_not_recorded_as_rupiah(self):
        for currency in (None, "USD", "MYR"):
            with self.subTest(currency=currency), self.assertRaises(ValueError):
                build_receipt_expense(receipt(mata_uang=currency))

    def test_missing_quantity_stays_unknown(self):
        raw = receipt()
        raw["items"][0]["qty"] = None
        expense = build_receipt_expense(raw)
        self.assertIsNone(expense["items"][0]["qty"])

    def test_duplicate_item_lines_preserved(self):
        raw = receipt(subtotal=224000, total=224000, komponen=[])
        raw["items"].append(copy.deepcopy(raw["items"][0]))
        expense = build_receipt_expense(raw)
        self.assertEqual(len(expense["items"]), 2)
        self.assertEqual(expense["validasi"]["status"], "konsisten")

    def test_missing_source_name_cannot_be_invented_by_stage2(self):
        raw = receipt()
        raw["items"][0]["nama_asli_struk"] = None
        expense = build_receipt_expense(raw, {"items": [{"index": 0, "nama": "Barang palsu"}]})
        self.assertEqual(expense["items"][0]["nama"], "Item tidak terbaca")

    def test_date_fallback_is_disclosed_and_raw_retained(self):
        expense = build_receipt_expense(receipt(tanggal="tanggal rusak"), today=date(2026, 1, 2))
        self.assertEqual(expense["tanggal"], "2026-01-02")
        self.assertTrue(expense["tanggal_pengganti"])
        self.assertEqual(expense["asli"]["tanggal"], "tanggal rusak")

    def test_malformed_schema_rejected(self):
        for raw in ([], "text", receipt(items=None), receipt(komponen=["tax"])):
            with self.subTest(raw=type(raw)), self.assertRaises(ValueError):
                build_receipt_expense(raw)

    def test_missing_component_list_and_invalid_interpretation_rejected(self):
        raw = receipt()
        del raw["komponen"]
        with self.assertRaises(ValueError):
            build_receipt_expense(raw)
        with self.assertRaises(ValueError):
            build_receipt_expense(receipt(), [])


class TextAndMoneyTests(unittest.TestCase):
    def test_minor_units_are_exact(self):
        self.assertEqual(money_minor("0.29"), 29)
        self.assertEqual(money_minor("112000"), 11200000)
        self.assertEqual(rupiah(12320000), "Rp 123.200")

    def test_invalid_money_rejected(self):
        for value in (True, None, "15rb", "1,000", "112.001", "1e3", float("nan"), float("inf"), 10**13):
            with self.subTest(value=value), self.assertRaises(ValueError):
                money_minor(value)

    def test_text_multiple_expenses(self):
        expenses = build_text_expenses({"transaksi": [
            {"nama": "Makan", "harga": 15000, "qty": 1, "total": 15000},
            {"nama": "Ojek", "harga": 8000, "qty": 1, "total": 8000}], "tanggal": "kemarin"},
            today=date(2026, 11, 8))
        self.assertEqual(len(expenses), 2)
        self.assertEqual(sum(e["total_minor"] for e in expenses), 2300000)
        self.assertEqual(expenses[0]["tanggal"], "2026-11-07")

    def test_ambiguous_text_not_staged(self):
        with self.assertRaises(ValueError):
            build_text_expenses({"transaksi": [], "perlu_klarifikasi": "berapa?"})

    def test_inconsistent_text_total_rejected(self):
        with self.assertRaises(ValueError):
            build_text_expenses({"transaksi": [{"nama": "Makan", "harga": 100, "qty": 2, "total": 100}]})

    def test_invalid_calendar_date_uses_disclosed_fallback(self):
        value, fallback = transaction_date("2026-02-31", today=date(2026, 11, 8))
        self.assertTrue(fallback)
        self.assertEqual(value, "2026-11-08")


if __name__ == "__main__":
    unittest.main()
