import io
import json
import unittest
from unittest.mock import Mock

from PIL import Image

from tests.helpers import receipt
from tools.receipt_pipeline import image_bytes, parse_expense_text, process_receipt, read_receipt


def image():
    output = io.BytesIO()
    Image.new("RGBA", (2000, 1000), (255, 255, 255, 255)).save(output, "PNG")
    return output.getvalue()


def response(value, reason="stop"):
    return {"message": {"content": json.dumps(value)}, "done_reason": reason}


class PipelineTests(unittest.TestCase):
    def test_image_is_resized_rgb_jpeg(self):
        with Image.open(io.BytesIO(image_bytes(image()))) as processed:
            self.assertEqual(processed.format, "JPEG")
            self.assertEqual(processed.mode, "RGB")
            self.assertEqual(processed.size, (1600, 800))

    def test_receipt_has_two_calls_and_preserves_evidence(self):
        raw = receipt()
        chat = Mock(side_effect=[response(raw), response({
            "items": [{"index": 0, "nama": "Mie Goreng", "kategori": "Makanan & Minuman"}],
            "komponen": [{"index": 0, "jenis": "pajak", "perlakuan": "tambah"}], "total": 1,
        })])
        expense = process_receipt(image(), chat=chat, mode="legacy_two_stage")
        self.assertEqual(chat.call_count, 2)
        first, second = [call.kwargs for call in chat.call_args_list]
        self.assertIn("images", first["messages"][1])
        self.assertNotIn("images", second["messages"][1])
        self.assertEqual(json.loads(second["messages"][1]["content"]), raw)
        self.assertEqual(expense["asli"], raw)
        self.assertEqual(expense["total_minor"], 12320000)
        self.assertEqual(expense["items"][0]["nama"], "Mie Goreng")
        self.assertIn("raw_response", expense["pipeline"]["stage1"])
        self.assertTrue(all(call.kwargs["format"] == "json" for call in chat.call_args_list))

    def test_unreadable_total_stops_before_stage2(self):
        chat = Mock(return_value=response(receipt(total=None)))
        with self.assertRaises(ValueError):
            process_receipt(image(), chat=chat, mode="legacy_two_stage")
        self.assertEqual(chat.call_count, 1)

    def test_invalid_json_schema_and_truncation_fail(self):
        values = [response([]), response({"error": "not_receipt"}),
                  response(receipt(), "length"), {"message": {"content": "no json"}}]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                read_receipt(image(), chat=Mock(return_value=value))

    def test_stage2_failure_does_not_silently_become_single_stage(self):
        chat = Mock(side_effect=[response(receipt()), RuntimeError("synthetic failure")])
        with self.assertRaises(RuntimeError):
            process_receipt(image(), chat=chat, mode="legacy_two_stage")

    def test_text_parser_only_one_call_and_ambiguity_rejected(self):
        chat = Mock(return_value=response({"transaksi": [
            {"nama": "Makan", "harga": 15000, "qty": 1, "total": 15000}],
            "tanggal": "hari ini", "perlu_klarifikasi": None}))
        expenses = parse_expense_text("makan 15rb", chat=chat)
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(expenses[0]["total_minor"], 1500000)
        with self.assertRaises(ValueError):
            parse_expense_text("makan berapa ya", chat=Mock(return_value=response({
                "transaksi": [], "perlu_klarifikasi": "berapa?"})))


if __name__ == "__main__":
    unittest.main()
