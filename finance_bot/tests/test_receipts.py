import copy
import io
import json
import os
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from finbot.tools.receipts import amount, map_receipt, parse_expense_text, parse_object, process_receipt
from tests.helpers import receipt_without_final_total


def image():
    stream = io.BytesIO()
    Image.new("RGB", (1800, 1000), "white").save(stream, "PNG")
    return stream.getvalue()


def native():
    return {"menu": [{"nm": "KOPI", "cnt": "2", "unitprice": "15,000", "price": "30,000"},
                     {"nm": "KOPI", "cnt": "1", "price": "15,000"}],
            "total": {"total_price": "45,000", "cashprice": "50,000", "changeprice": "5,000"}}


def response(obj, reason="stop"):
    return {"message": {"content": json.dumps(obj)}, "done_reason": reason}


class TextExpenseTests(unittest.TestCase):
    def test_model_groups_the_same_payment_without_combining_separate_purchases(self):
        raw = {"transaksi": [
            {"nama": "Makan siang", "items": [
                {"nama": "Nasi goreng", "qty": 1, "harga": 12000},
                {"nama": "Es teh", "qty": 1, "harga": 4000}]},
            {"nama": "Isi bensin", "items": [{"nama": "Isi bensin", "qty": 1, "harga": 3000}]},
        ]}
        for connector in (", lalu ", " dan "):
            with self.subTest(connector=connector):
                chat = Mock(return_value=response(raw))
                text = f"Tadi makan siang nasi goreng 12rb, es teh 4rb{connector}isi bensin 3rb"
                expenses = parse_expense_text(text, chat=chat)
                chat.assert_called_once()
                self.assertEqual([(e["nama"], e["total_minor"]) for e in expenses],
                                 [("Makan siang", 1600000), ("Isi bensin", 300000)])
                self.assertEqual([row["nama"] for row in expenses[0]["items"]], ["Nasi goreng", "Es teh"])

    def test_flat_model_output_cannot_silently_create_a_transaction_per_item(self):
        chat = Mock(return_value=response({"transaksi": [
            {"nama": "Nasi dan Es Teh", "qty": 1, "harga": 12000},
            {"nama": "Es Teh", "qty": 1, "harga": 4000},
        ]}))
        with self.assertRaisesRegex(ValueError, "Rincian pembelian"):
            parse_expense_text("Bayar satu pesanan nasi dan es teh, masing-masing Rp12.000 dan Rp4.000", chat=chat)

    def test_total_for_multiple_items_preserves_unknown_line_prices(self):
        chat = Mock(return_value=response({"transaksi": [
            {"nama": "Makan siang", "total": 16000, "items": [
                {"nama": "Nasi", "qty": 1}, {"nama": "Es teh", "qty": 2},
            ]},
        ]}))
        expense, = parse_expense_text("Bayar makan siang 16rb sudah termasuk nasi dan dua es teh", chat=chat)
        self.assertEqual(expense["total_minor"], 1600000)
        self.assertIsNone(expense["validasi"]["total_kalkulasi_minor"])
        self.assertEqual([row["qty"] for row in expense["items"]], ["1", "2"])
        self.assertTrue(all(row["subtotal_minor"] is None for row in expense["items"]))

    def test_declared_total_that_disagrees_with_item_prices_requires_clarification(self):
        chat = Mock(return_value=response({"transaksi": [
            {"nama": "Makan siang", "total": 16000, "items": [
                {"nama": "Nasi", "qty": 1, "harga": 12000},
                {"nama": "Es teh", "qty": 1, "harga": 6000},
            ]},
        ]}))
        with self.assertRaisesRegex(ValueError, "beda dari jumlah item"):
            parse_expense_text("Bayar makan siang total 16rb, nasi 12rb, es teh 6rb", chat=chat)


@patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"})
class ReceiptTests(unittest.TestCase):
    def test_single_stage_keeps_qty_unit_and_line_without_expansion(self):
        call = Mock(return_value=response(native()))
        result = process_receipt(image(), chat=call)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.kwargs["role"], "vision")
        self.assertNotIn("format", call.call_args.kwargs)
        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["items"][0]["qty"], "2")
        self.assertEqual(result["items"][0]["harga_minor"], 1500000)
        self.assertEqual(result["items"][0]["subtotal_minor"], 3000000)
        self.assertIsNone(result["items"][1]["harga_minor"])
        self.assertEqual(result["ekstraksi"]["menu_items_count"], 2)
        self.assertEqual(result["total_minor"], 4500000)
        self.assertEqual(result["asli"], native())
        self.assertIsNone(result["pipeline"]["stage2"])

    def test_unknown_qty_does_not_become_one(self):
        raw = native()
        del raw["menu"][0]["cnt"]
        result = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertIsNone(result["items"][0]["qty"])
        self.assertEqual(result["total_minor"], 4500000)

    def test_duplicate_names_and_submenus_not_promoted(self):
        raw = native()
        raw["menu"][0]["sub"] = [{"nm": "ES", "price": "1000"}]
        mapped, _ = map_receipt(raw)
        self.assertEqual(len(mapped["items"]), 2)
        self.assertEqual([x["nama_asli_struk"] for x in mapped["items"]], ["KOPI", "KOPI"])

    def test_two_stage_changes_only_indexed_labels_categories(self):
        enriched = {"items": [{"index": i, "nama": "Kopi", "kategori": "Makanan & Minuman"} for i in range(2)]}
        call = Mock(side_effect=[response(native()), response(enriched)])
        result = process_receipt(image(), mode="two_stage", chat=call)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args_list[1].kwargs["role"], "text")
        self.assertNotIn("images", call.call_args_list[1].kwargs["messages"][1])
        self.assertEqual(result["kategori"], "Makanan & Minuman")
        self.assertEqual(result["items"][0]["nama_asli"], "KOPI")
        self.assertEqual(result["items"][0]["nama"], "Kopi")
        self.assertEqual(result["total_minor"], 4500000)
        self.assertEqual(result["items"][0]["qty"], "2")
        self.assertEqual(result["items"][0]["subtotal_minor"], 3000000)
        self.assertEqual(result["asli"], native())

    def test_both_modes_share_stage1_request_and_evidence(self):
        a = Mock(return_value=response(native()))
        process_receipt(image(), chat=a)
        b = Mock(side_effect=[response(native()), response({"items": [
            {"index": i, "nama": "Kopi", "kategori": "Lain-lain"} for i in range(2)]})])
        process_receipt(image(), mode="two_stage", chat=b)
        self.assertEqual(a.call_args.kwargs, b.call_args_list[0].kwargs)

    def test_stage2_may_not_add_numbers_or_change_rows(self):
        invalid = [
            {"total": 1, "items": []},
            {"items": [{"index": 0, "nama": "Kopi", "qty": 9, "kategori": "Lain-lain"}]},
            {"items": [{"index": 0, "nama": "Kopi", "kategori": "Lain-lain"}] * 2},
            {"items": [{"index": i, "nama": "Kopi", "kategori": "unknown"} for i in range(2)]},
        ]
        for obj in invalid:
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                process_receipt(image(), mode="two_stage", chat=Mock(side_effect=[response(native()), response(obj)]))

    def test_stage2_unavailable_no_silent_fallback(self):
        call = Mock(side_effect=[response(native()), ValueError("synthetic")])
        with self.assertRaisesRegex(ValueError, "Tahap saran Qwen gagal"):
            process_receipt(image(), mode="two_stage", chat=call)
        self.assertEqual(call.call_count, 2)

    def test_unreadable_total_stops_before_stage2(self):
        raw = native()
        del raw["total"]["total_price"]
        call = Mock(return_value=response(raw))
        with self.assertRaises(ValueError):
            process_receipt(image(), mode="two_stage", chat=call)
        self.assertEqual(call.call_count, 1)

    def test_missing_final_total_calculates_subtotal_plus_tax_in_both_modes(self):
        raw = receipt_without_final_total()
        labels = {"items": [{"index": index, "nama": row["nm"], "kategori": "Makanan & Minuman"}
                            for index, row in enumerate(raw["menu"])]}
        single = Mock(return_value=response(raw))
        two_stage = Mock(side_effect=[response(raw), response(labels)])
        for mode, chat in (("single", single), ("two_stage", two_stage)):
            result = process_receipt(image(), mode=mode, chat=chat)
            self.assertEqual(result["asli"], raw)
            self.assertIsNone(result["pemetaan"]["total"])
            self.assertEqual(len(result["items"]), 9)
            self.assertEqual(result["total_minor"], 9054400)
            self.assertEqual(result["validasi"]["status"], "estimasi")
            self.assertIsNone(result["validasi"]["total_tercetak_minor"])
            self.assertEqual(result["validasi"]["subtotal_dasar_minor"], 8231300)
            self.assertEqual(result["validasi"]["total_kalkulasi_minor"], 9054400)
        self.assertEqual(single.call_args, two_stage.call_args_list[0])

    def test_missing_subtotal_sums_many_lines_with_known_tax_without_inventing_data(self):
        raw = receipt_without_final_total()
        del raw["sub_total"]["subtotal_price"]
        # This line has no printed subtotal; quantity and unit price are explicit.
        raw["menu"][3] = {"nm": "Lumpia", "cnt": "2", "unitprice": "5,000"}
        expense = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertEqual(expense["validasi"]["status"], "estimasi")
        self.assertEqual(expense["validasi"]["dasar_estimasi"], "jumlah_item")
        self.assertEqual(expense["total_minor"], 9054400)
        self.assertIsNone(expense["items"][3]["subtotal_minor"])
        self.assertEqual(expense["items"][3]["subtotal_dihitung_minor"], 1000000)

    def test_missing_fee_preserves_read_items_but_does_not_guess_final_total(self):
        raw = receipt_without_final_total()
        raw["sub_total"]["tax_price"] = "10%"
        expense = process_receipt(image(), chat=Mock(return_value=response(raw)), allow_partial=True)
        self.assertEqual(expense["validasi"]["status"], "perlu_total")
        self.assertEqual(expense["validasi"]["jumlah_item_terbaca_minor"], 8231300)
        self.assertIsNone(expense["total_minor"])
        self.assertEqual(len(expense["items"]), 9)

    def test_visible_total_wins_even_when_subtotal_plus_tax_gives_another_number(self):
        raw = receipt_without_final_total()
        raw["total"]["total_price"] = "91,000"
        result = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertEqual(result["total_minor"], 9100000)
        self.assertEqual(result["validasi"]["total_tercetak_minor"], 9100000)
        self.assertNotEqual(result["validasi"]["status"], "estimasi")

    def test_ambiguous_fees_conflicting_subtotals_and_partial_overcount_are_rejected(self):
        base = receipt_without_final_total()
        cases = [
            dict(base, sub_total={"subtotal_price": "82,313", "tax_price": "10%"}),
            dict(base, sub_total={"subtotal_price": "82,313", "tax_price": "8,231", "tax_included": True}),
            dict(base, subtotal="82,000"),
            dict(base, menu=[{"nm": "Item terlalu mahal", "price": "83,000"}, {"nm": "Item tanpa harga"}]),
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                chat = Mock(return_value=response(raw))
                with self.assertRaises(ValueError):
                    process_receipt(image(), mode="two_stage", chat=chat)
                chat.assert_called_once()

    def test_mismatch_warns_without_overwriting_total(self):
        raw = native()
        raw["menu"][0]["unitprice"] = "10,000"
        result = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertEqual(result["validasi"]["status"], "tidak_konsisten")
        self.assertEqual(result["total_minor"], 4500000)
        self.assertEqual(result["items"][0]["subtotal_minor"], 3000000)

    def test_optional_invalid_money_is_unknown_not_zero(self):
        raw = native()
        raw["menu"][0]["unitprice"] = "15rb maybe"
        mapped, details = map_receipt(raw)
        self.assertIsNone(mapped["items"][0]["harga_satuan"])
        self.assertTrue(details["warnings"])

    def test_canonical_and_native_prices_have_different_roles(self):
        raw = {"items": [{"name": "Kopi", "price": 15000}], "total": 15000}
        mapped, details = map_receipt(raw)
        self.assertIsNone(mapped["items"][0]["harga_satuan"])
        self.assertIsNone(mapped["items"][0]["subtotal"])
        self.assertIn("ambigu", " ".join(details["warnings"]))

    def test_metadata_is_used_only_when_explicit(self):
        raw = {"gt_parse": dict(native(), merchant="Toko Sintetis", date="2026-12-01")}
        result = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertEqual(result["merchant"], "Toko Sintetis")
        self.assertEqual(result["tanggal"], "2026-12-01")
        self.assertFalse(result["tanggal_pengganti"])
        result = process_receipt(image(), chat=Mock(return_value=response(native())))
        self.assertIsNone(result["merchant"])
        self.assertTrue(result["tanggal_pengganti"])
        self.assertEqual(result["mata_uang_sumber"], "pengaturan_IDR")

    def test_unknown_fees_not_assumed_added_or_included(self):
        raw = dict(native(), sub_total={"subtotal_price": "45,000", "tax_price": "5,000"})
        result = process_receipt(image(), chat=Mock(return_value=response(raw)))
        self.assertEqual(result["komponen"][0]["perlakuan"], "tidak_diketahui")
        self.assertEqual(result["validasi"]["status"], "belum_terverifikasi")
        self.assertEqual(result["total_minor"], 4500000)

    def test_currency_conflict_anywhere_refused(self):
        for raw in (dict(native(), currency="USD"), {"gt_parse": dict(native(), currency="USD")}):
            with self.assertRaises(ValueError):
                map_receipt(raw)
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": ""}), self.assertRaises(ValueError):
            map_receipt(native())

    def test_money_zero_signed_and_grouping(self):
        for value, expected in (("30,000", "30000"), ("30.000,50", "30000.50"), (0, "0"),
                                ("Rp 30.000", "30000"), ("30,000.50", "30000.50")):
            self.assertEqual(amount(value), expected)
        self.assertEqual(amount("-5,000", signed=True), "-5000")
        for value in (True, None, float("nan"), "1e3", "USD 30000", "30 000 40000", "3.00.0", "-100"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                amount(value)

    def test_json_strict_nonfinite_duplicate_keys_and_arrays(self):
        for text in ('{"total":NaN}', '{"total":1,"total":2}', '[{"total":1}]',
                     '```json\n[{"total":1}]\n```', '{"total":1,}', '{"error":"not_receipt"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_object(text)
        self.assertEqual(parse_object('```json\n{"total":1}\n```'), {"total": 1})

    def test_truncated_response_rejected(self):
        with self.assertRaises(ValueError):
            process_receipt(image(), chat=Mock(return_value=response(native(), "length")))

    def test_conflicting_totals_are_not_silently_selected(self):
        raw = dict(native(), grand_total=1)
        with self.assertRaises(ValueError):
            map_receipt(raw)

    def test_stage2_cannot_invent_numbers_inside_label(self):
        obj = {"items": [{"index": i, "nama": "Kopi Rp 1", "kategori": "Lain-lain"} for i in range(2)]}
        with self.assertRaises(ValueError):
            process_receipt(image(), mode="two_stage", chat=Mock(side_effect=[response(native()), response(obj)]))

    def test_explicit_currency_case_insensitive(self):
        _, details = map_receipt(dict(native(), currency="idr"))
        self.assertEqual(details["currency_source"], "pembacaan_model")
