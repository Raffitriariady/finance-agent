"""Small parser checks; no Tesseract, model weights, or GPU required."""

import unittest
import json

from lab_comparison_baselines import parse_ocr
from lab_rerun_corrected_accuracy import evaluate_records, extract_fields


def tsv(*lines):
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
    rows = [header]
    for line_number, words in enumerate(lines, start=1):
        for word_number, (left, word) in enumerate(words, start=1):
            rows.append(
                f"5\t1\t1\t1\t{line_number}\t{word_number}\t{left}\t{line_number * 30}"
                f"\t30\t15\t95\t{word}"
            )
    return "\n".join(rows)


class OCRParserTests(unittest.TestCase):
    def test_item_lines_and_grand_total_not_subtotal(self):
        result = parse_ocr(tsv(
            [(10, "NASI"), (65, "GORENG"), (240, "25.000")],
            [(10, "TEH"), (240, "5.000")],
            [(10, "Subtotal"), (240, "30.000")],
            [(10, "Tax"), (240, "3.000")],
            [(10, "GRAND"), (90, "TOTAL"), (240, "33.000")],
        ), image_width=300)
        self.assertEqual(result, {
            "total_price": "33.000", "item_names": ["NASI GORENG", "TEH"],
            "menu_items_count": 2,
        })
        predicted, _ = extract_fields(json.dumps(result))
        scores = evaluate_records([{
            "predicted": predicted,
            "ground_truth": {"total_price": "33000", "item_names": ["NASI GORENG", "TEH"],
                             "menu_items_count": "2"},
        }])
        self.assertEqual(scores["overall"]["f1"], 1.0)

    def test_repeated_items_preserve_both_lines(self):
        result = parse_ocr(tsv(
            [(10, "COFFEE"), (240, "10.000")],
            [(10, "COFFEE"), (240, "10.000")],
            [(10, "TOTAL"), (240, "20.000")],
        ), image_width=300)
        self.assertEqual(result["item_names"], ["COFFEE", "COFFEE"])
        self.assertEqual(result["menu_items_count"], 2)

    def test_missing_receipt_fields_are_not_guessed(self):
        result = parse_ocr(tsv([(10, "STORE"), (100, "NAME")]), image_width=300)
        self.assertEqual(result, {
            "total_price": "", "item_names": [], "menu_items_count": "",
        })

    def test_total_paid_label_is_accepted(self):
        result = parse_ocr(tsv(
            [(10, "TEA"), (240, "15.000")],
            [(10, "TOTAL"), (95, "PAID"), (240, "15.000")],
        ), image_width=300)
        self.assertEqual(result["total_price"], "15.000")
        self.assertEqual(result["item_names"], ["TEA"])


if __name__ == "__main__":
    unittest.main()
