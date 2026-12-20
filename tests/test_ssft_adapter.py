import io
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from tools.expense_service import ExpenseService
from tools.expense_store import ExpenseStore
from tools.expense_views import format_draft
from tools.receipt_pipeline import parse_expense_text, process_receipt
from tools.ssft_receipt import SSFT_PROMPT, build_ssft_expense, canonical_total, parse_object


ENV = {"FINANCE_MODEL_BACKEND": "llamacpp", "FINANCE_RECEIPT_MODE": "ssft",
       "FINANCE_RECEIPT_CURRENCY": "IDR", "FINANCE_VISION_MODEL": "FT", "FINANCE_TEXT_MODEL": "Q"}


def photo():
    stream = io.BytesIO()
    Image.new("RGB", (2000, 1000), "white").save(stream, "PNG")
    return stream.getvalue()


def native():
    return {"menu": [{"nm": "KOPI", "cnt": "2"}, {"nm": "KOPI"}],
            "total": {"total_price": "Rp 35.000"}, "date": "2020-01-01"}


@patch.dict(os.environ, ENV)
class SSFTTests(unittest.TestCase):
    def test_native_mapping_preserves_duplicates_and_unknowns(self):
        raw = native()
        expense = build_ssft_expense(raw, currency="IDR", today=date(2026, 12, 7))
        self.assertEqual(expense["total_minor"], 3500000)
        self.assertEqual(expense["asli"], raw)
        self.assertIsNot(expense["asli"], raw)
        self.assertEqual(expense["ekstraksi"]["menu_items_count"], 2)
        self.assertEqual([i["nama"] for i in expense["items"]], ["KOPI", "KOPI"])
        self.assertIsNone(expense["items"][0]["qty"])
        self.assertIsNone(expense["items"][0]["subtotal_minor"])
        self.assertIsNone(expense["merchant"])
        self.assertEqual(expense["tanggal"], "2026-12-07")
        self.assertTrue(expense["tanggal_pengganti"])
        self.assertEqual(expense["validasi"]["status"], "belum_terverifikasi")
        self.assertIsNone(expense["validasi"]["total_kalkulasi_minor"])
        self.assertIn("bukan deteksi mata uang", " ".join(expense["validasi"]["peringatan"]))

    def test_three_field_mapping_and_count_disagreement_not_corrected(self):
        raw = {"total_price": 25000, "item_names": ["a", "a"], "menu_items_count": 3}
        result = build_ssft_expense(raw, currency="IDR")
        self.assertEqual(result["ekstraksi"]["menu_items_count"], 3)
        self.assertEqual(len(result["items"]), 2)
        self.assertIn("berbeda", " ".join(result["validasi"]["peringatan"]))

    def test_nested_cord_and_list_name(self):
        raw = {"gt_parse": {"menu": [{"nm": ["KOPI", "SUSU"]}],
                            "total": {"total_price": ["", "156,000"]}}}
        result = build_ssft_expense(raw, currency="IDR")
        self.assertEqual(result["total_minor"], 15600000)
        self.assertEqual(result["items"][0]["nama"], "KOPI SUSU")

    def test_no_currency_assumption_by_default_and_foreign_refused(self):
        for currency in (None, "", "USD"):
            with self.subTest(currency=currency), self.assertRaises(ValueError):
                build_ssft_expense(native(), currency=currency)
        with self.assertRaises(ValueError):
            build_ssft_expense(dict(native(), currency="USD"), currency="IDR")
        with patch.dict(os.environ, {"FINANCE_RECEIPT_CURRENCY": ""}), self.assertRaises(ValueError):
            process_receipt(photo(), chat=Mock(side_effect=AssertionError("unexpected inference")))

    def test_monetary_conversion_is_strict_and_locale_explicit(self):
        for raw in (35000, 35000.0, "35000", "Rp 35.000", "35,000", "35.000,50", "35,000.50"):
            with self.subTest(raw=raw):
                self.assertIn(canonical_total(raw), ("35000", "35000.0", "35000.50"))
        for raw in (None, True, 0, -1, float("inf"), "USD 100", "1e6", "-35.000",
                    "total 35000", "35.00.0", "35,000 40,000", {}, ""):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                canonical_total(raw)

    def test_json_wrapper_not_repaired_or_silently_skipped(self):
        self.assertEqual(parse_object('```json\n{"total_price":35}\n```'), {"total_price": 35})
        for raw in ("none", "{}", '{"total_price":NaN,"menu":[{"nm":"x"}]}',
                    '{"total_price":1,"total_price":2}', '{"x":35,}',
                    '{"error":"not_receipt","nested":{"total_price":35}}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_object(raw)

    def test_invalid_structure_and_missing_total_fail_closed(self):
        for raw in ({"menu": [{"nm": "a"}]}, {"total_price": 35},
                    {"total_price": 35, "item_names": []},
                    {"total_price": 35, "item_names": [None]},
                    {"total_price": 35, "item_names": ["a"], "menu_items_count": True}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                build_ssft_expense(raw, currency="IDR")

    def test_photo_exactly_one_model_call_prompt_and_preprocessing(self):
        chat = Mock(return_value={"message": {"content": json.dumps(native())}, "done_reason": "stop"})
        result = process_receipt(photo(), chat=chat)
        chat.assert_called_once()
        request = chat.call_args.kwargs
        self.assertEqual(request["model"], "FT")
        self.assertEqual(request["messages"][0]["content"], SSFT_PROMPT)
        self.assertNotIn("format", request)  # Same prompt-only generation as research.
        with Image.open(io.BytesIO(request["messages"][0]["images"][0])) as image:
            self.assertEqual(image.size, (1200, 600))
        self.assertIsNone(result["pipeline"]["stage2"])
        self.assertEqual(result["pipeline"]["stage1"]["options"]["num_predict"], 1024)

    def test_failed_photo_does_not_retry_or_call_text_model(self):
        for response in ({"message": {"content": "bad"}, "done_reason": "stop"},
                         {"message": {"content": json.dumps(native())}, "done_reason": "length"}):
            chat = Mock(return_value=response)
            with self.assertRaises(ValueError):
                process_receipt(photo(), chat=chat)
            chat.assert_called_once()

    def test_qwen_text_separate_model_one_call(self):
        chat = Mock(return_value={"message": {"content": json.dumps({"transaksi": [
            {"nama": "Makan", "harga": 25000, "qty": 1}], "tanggal": "hari ini"})}})
        result = parse_expense_text("makan 25rb", chat=chat)
        chat.assert_called_once()
        self.assertEqual(chat.call_args.kwargs["model"], "Q")
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 1024)
        self.assertEqual(result[0]["total_minor"], 2500000)

    def test_persistence_one_parent_preview_and_confirmation_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            store = ExpenseStore(Path(temp) / "temporary.db")
            store.initialize()
            expense = build_ssft_expense(native(), currency="IDR")
            draft = ExpenseService(store).stage(11, [expense], "ssft-test")
            preview = format_draft(draft)
            self.assertIn("Jumlah baris prediksi: 2", preview)
            self.assertIn("Rp 35.000", preview)
            self.assertNotIn("• KOPI: Rp", preview)
            self.assertEqual(store.list_expenses(11, "semua"), [])
            store.confirm(11, draft["id"])
            store.confirm(11, draft["id"])
            rows = store.list_expenses(11, "semua")
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["data"]["items"]), 2)
            self.assertEqual(rows[0]["data"]["asli"], native())
