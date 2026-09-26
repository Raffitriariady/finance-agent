# -*- coding: utf-8 -*-
"""Run the corrected three-field ICAITech accuracy experiment.

This protocol intentionally writes to a new output directory. It does not
overwrite the earlier experiment artifacts used to diagnose the metric issue.

Key protocol properties:
- P1-P3 use the strict-JSON Qwen2.5-VL Stage-1 outputs, making the generic
  single-stage and two-stage comparisons prompt-identical.
- Every single-stage and two-stage configuration is evaluated on the same
  three fields: total_price, item_names, and menu_items_count.
- A wrong non-empty scalar prediction contributes one FP and one FN.
- Item names use normalized exact one-to-one multiset matching. No substring
  or fuzzy credit is awarded, and duplicate item names are preserved.
- Overall F1 is the macro-average of the three field-level F1 scores.
- Bootstrap samples receipt IDs jointly, enabling paired Stage-2 delta CIs.

Run from the repository root, for example:
    python "Paper Acaitech/lab_rerun_corrected_accuracy.py" --preflight
    python "Paper Acaitech/lab_rerun_corrected_accuracy.py" --run-stage2
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_config import (  # noqa: E402
    ACCURACY_SAMPLE_SIZE,
    HF_CACHE_DIR,
    HF_DATASET_NAME,
    HF_DATASET_SPLIT,
)


PROTOCOL_VERSION = "icaitech-accuracy-v2-standard-ie-three-field"
BOOTSTRAP_SEED = 42
BOOTSTRAP_ITERATIONS = 1000
FIELDS = ("total_price", "item_names", "menu_items_count")

RESULTS_DIR = PROJECT_ROOT / "eval_results"
PINNED_DIR = RESULTS_DIR / "pinned_stage1"
OUTPUT_DIR = RESULTS_DIR / "accuracy_v2_corrected"
RAW_PROGRESS_FILE = OUTPUT_DIR / "twostage_progress.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "accuracy_summary.json"
SINGLE_STAGE_FILE = OUTPUT_DIR / "single_stage_metrics.json"
TWO_STAGE_FILE = OUTPUT_DIR / "two_stage_metrics.json"
DELTA_FILE = OUTPUT_DIR / "paired_stage2_deltas.json"
SINGLE_COMPARISON_FILE = OUTPUT_DIR / "paired_single_stage_comparisons.json"

STRICT_STAGE1_PROMPT = (
    "Extract the receipt from the image into a structured JSON. "
    "Your output should contain ONLY correct JSON!"
)

STAGE2_PROMPT_TEMPLATE = (
    "You are an assistant that parses receipt data into strict JSON.\n"
    "Given the receipt data below, return one JSON object with exactly these keys:\n"
    '- "total_price": number or string containing the grand total paid;\n'
    '- "item_names": array of strings containing every purchased menu-line name;\n'
    '- "menu_items_count": integer number of annotated menu lines. Count every '
    "listed line, including repeated names.\n"
    "Use null for a missing scalar field and [] for missing item_names.\n"
    "Return only the JSON object without markdown fences or explanation.\n\n"
    "Receipt data:\n{stage1_output}"
)

OLLAMA_OPTIONS = {
    "temperature": 0.0,
    "num_predict": 512,
    "num_ctx": 4096,
}

STAGE1_CONFIGS = {
    "SS_GENERIC": {
        "category": "generic_strict_json",
        "vlm_model": "qwen2.5vl",
        "pinned_file": "stage1_outputs_qwen2.5vl_strict_json.jsonl",
    },
    "SS_FINETUNED": {
        "category": "finetuned",
        "vlm_model": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf",
        "pinned_file": (
            "stage1_outputs_hf.co_ratlinghitman_"
            "qwen3vl-4b-receipt-extraction-gguf.jsonl"
        ),
    },
    "SS_BASE": {
        "category": "base_ablation",
        "vlm_model": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M",
        "pinned_file": (
            "stage1_outputs_hf.co_Qwen_"
            "Qwen3-VL-4B-Instruct-GGUF_Q4_K_M.jsonl"
        ),
    },
}

PIPELINES = [
    {
        "id": "P1",
        "single_stage_id": "SS_GENERIC",
        "text_model": "qwen2.5:14b",
    },
    {
        "id": "P2",
        "single_stage_id": "SS_GENERIC",
        "text_model": "gemma4:e4b",
    },
    {
        "id": "P3",
        "single_stage_id": "SS_GENERIC",
        "text_model": "llama3.1:8b",
    },
    {
        "id": "P4",
        "single_stage_id": "SS_FINETUNED",
        "text_model": "qwen2.5:14b",
    },
    {
        "id": "P5",
        "single_stage_id": "SS_FINETUNED",
        "text_model": "gemma4:e4b",
    },
    {
        "id": "P6",
        "single_stage_id": "SS_FINETUNED",
        "text_model": "llama3.1:8b",
    },
    {
        "id": "P7",
        "single_stage_id": "SS_BASE",
        "text_model": "qwen2.5:14b",
    },
    {
        "id": "P8",
        "single_stage_id": "SS_BASE",
        "text_model": "gemma4:e4b",
    },
    {
        "id": "P9",
        "single_stage_id": "SS_BASE",
        "text_model": "llama3.1:8b",
    },
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def load_json_object(raw_text: str) -> tuple[dict, dict]:
    """Return the first parseable JSON object and format diagnostics."""
    diagnostics = {
        "raw_json_compliant": False,
        "json_payload_parseable": False,
        "markdown_fenced": False,
    }
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {}, diagnostics

    stripped = raw_text.strip()
    diagnostics["markdown_fenced"] = stripped.startswith("```")

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            diagnostics["raw_json_compliant"] = True
            diagnostics["json_payload_parseable"] = True
            return parsed, diagnostics
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw_text):
        try:
            parsed, _ = decoder.raw_decode(raw_text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            diagnostics["json_payload_parseable"] = True
            return parsed, diagnostics

    return {}, diagnostics


def first_scalar(value):
    if isinstance(value, list):
        for item in value:
            scalar = first_scalar(item)
            if scalar not in (None, ""):
                return scalar
        return ""
    if isinstance(value, (str, int, float, Decimal)):
        return value
    return ""


def find_total_price(obj):
    if not isinstance(obj, dict):
        return ""

    for key in ("total_price", "grand_total", "total_amount", "total_sales"):
        if key in obj:
            value = first_scalar(obj[key])
            if value not in (None, ""):
                return value

    if "total" in obj:
        value = obj["total"]
        if isinstance(value, dict):
            nested = find_total_price(value)
            if nested not in (None, ""):
                return nested
        else:
            scalar = first_scalar(value)
            if scalar not in (None, ""):
                return scalar

    for value in obj.values():
        if isinstance(value, dict):
            nested = find_total_price(value)
            if nested not in (None, ""):
                return nested
    return ""


def coerce_item_name(value) -> str:
    if isinstance(value, list):
        return " ".join(str(item).strip() for item in value if str(item).strip()).strip()
    if value is None:
        return ""
    return str(value).strip()


def names_from_item_list(items: list) -> list[str]:
    names = []
    for item in items:
        if isinstance(item, str):
            if item.strip():
                names.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        for key in ("nm", "name", "description", "item_name", "product_name"):
            if key in item:
                name = coerce_item_name(item[key])
                if name:
                    names.append(name)
                break
    return names


def find_item_names(obj) -> list[str]:
    if not isinstance(obj, dict):
        return []

    if "item_names" in obj:
        value = obj["item_names"]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]

    for key in ("menu", "items", "item"):
        value = obj.get(key)
        if isinstance(value, list):
            return names_from_item_list(value)
        if isinstance(value, dict):
            return names_from_item_list([value])

    for value in obj.values():
        if isinstance(value, dict):
            nested = find_item_names(value)
            if nested:
                return nested
    return []


def find_menu_items_count(obj):
    if not isinstance(obj, dict):
        return ""

    if "menu_items_count" in obj:
        value = first_scalar(obj["menu_items_count"])
        if value not in (None, ""):
            return value

    for key in ("menu", "items", "item"):
        value = obj.get(key)
        if isinstance(value, list):
            return len(value)
        if isinstance(value, dict):
            return 1

    if isinstance(obj.get("item_names"), list):
        return len(obj["item_names"])

    for key in ("total_items", "menuqty_cnt"):
        if key in obj:
            value = first_scalar(obj[key])
            if value not in (None, ""):
                return value

    for value in obj.values():
        if isinstance(value, dict):
            nested = find_menu_items_count(value)
            if nested not in (None, ""):
                return nested
    return ""


def extract_fields(raw_text: str) -> tuple[dict, dict]:
    obj, diagnostics = load_json_object(raw_text)
    if not obj:
        return {
            "total_price": "",
            "item_names": [],
            "menu_items_count": "",
        }, diagnostics
    return {
        "total_price": str(first_scalar(find_total_price(obj)) or "").strip(),
        "item_names": find_item_names(obj),
        "menu_items_count": str(first_scalar(find_menu_items_count(obj)) or "").strip(),
    }, diagnostics


def normalize_name(value) -> str:
    if value is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    return "".join(char for char in normalized if char.isalnum())


def normalize_price(value) -> str:
    """Canonicalize common Indonesian and decimal currency representations."""
    value = first_scalar(value)
    if value in (None, ""):
        return ""

    raw = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    negative = "-" in raw
    numeric = re.sub(r"[^0-9.,]", "", raw)
    if not re.search(r"\d", numeric):
        return ""

    dot_position = numeric.rfind(".")
    comma_position = numeric.rfind(",")
    separator_position = max(dot_position, comma_position)
    canonical = numeric

    if separator_position >= 0:
        fractional_digits = len(numeric) - separator_position - 1
        separator = numeric[separator_position]
        same_separator_count = numeric.count(separator)

        if fractional_digits in (1, 2):
            integer_part = re.sub(r"[.,]", "", numeric[:separator_position]) or "0"
            fraction_part = re.sub(r"[.,]", "", numeric[separator_position + 1:])
            canonical = f"{integer_part}.{fraction_part}"
        elif fractional_digits == 3 or same_separator_count > 1:
            canonical = re.sub(r"[.,]", "", numeric)
        else:
            canonical = re.sub(r"[.,]", "", numeric)

    if negative:
        canonical = f"-{canonical}"

    try:
        number = Decimal(canonical)
    except InvalidOperation:
        return ""

    if number == number.to_integral():
        return str(number.quantize(Decimal("1")))
    return format(number.normalize(), "f")


def normalize_count(value) -> str:
    value = first_scalar(value)
    if value in (None, ""):
        return ""
    raw = unicodedata.normalize("NFKC", str(value)).strip()
    match = re.fullmatch(r"[+-]?\d+(?:\.0+)?", raw)
    if not match:
        return ""
    try:
        return str(int(Decimal(raw)))
    except (InvalidOperation, ValueError):
        return ""


def scalar_counts(predicted, ground_truth, normalizer) -> tuple[int, int, int]:
    """Standard IE accounting: a wrong value contributes both FP and FN."""
    pred = normalizer(predicted)
    gt = normalizer(ground_truth)
    if pred and gt and pred == gt:
        return 1, 0, 0
    return 0, int(bool(pred)), int(bool(gt))


def item_name_counts(predicted, ground_truth) -> tuple[int, int, int]:
    pred_values = predicted if isinstance(predicted, list) else []
    gt_values = ground_truth if isinstance(ground_truth, list) else []
    pred_counter = Counter(
        normalized
        for value in pred_values
        if (normalized := normalize_name(value))
    )
    gt_counter = Counter(
        normalized
        for value in gt_values
        if (normalized := normalize_name(value))
    )
    true_positive = sum((pred_counter & gt_counter).values())
    return (
        true_positive,
        sum(pred_counter.values()) - true_positive,
        sum(gt_counter.values()) - true_positive,
    )


def counts_to_metrics(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_records(records: list[dict], sample_indices=None) -> dict:
    selected = records if sample_indices is None else [records[index] for index in sample_indices]
    counts = {field: [0, 0, 0] for field in FIELDS}
    coverage = {
        field: {
            "predicted_all": 0,
            "predicted_with_ground_truth": 0,
            "ground_truth": 0,
        }
        for field in FIELDS
    }

    for record in selected:
        predicted = record["predicted"]
        ground_truth = record["ground_truth"]

        field_counts = {
            "total_price": scalar_counts(
                predicted.get("total_price"),
                ground_truth.get("total_price"),
                normalize_price,
            ),
            "item_names": item_name_counts(
                predicted.get("item_names", []),
                ground_truth.get("item_names", []),
            ),
            "menu_items_count": scalar_counts(
                predicted.get("menu_items_count"),
                ground_truth.get("menu_items_count"),
                normalize_count,
            ),
        }

        for field, (tp, fp, fn) in field_counts.items():
            counts[field][0] += tp
            counts[field][1] += fp
            counts[field][2] += fn

        presence = {
            "total_price": (
                bool(normalize_price(predicted.get("total_price"))),
                bool(normalize_price(ground_truth.get("total_price"))),
            ),
            "item_names": (
                any(normalize_name(value) for value in predicted.get("item_names", [])),
                any(normalize_name(value) for value in ground_truth.get("item_names", [])),
            ),
            "menu_items_count": (
                bool(normalize_count(predicted.get("menu_items_count"))),
                bool(normalize_count(ground_truth.get("menu_items_count"))),
            ),
        }
        for field, (predicted_present, ground_truth_present) in presence.items():
            coverage[field]["predicted_all"] += int(predicted_present)
            coverage[field]["ground_truth"] += int(ground_truth_present)
            coverage[field]["predicted_with_ground_truth"] += int(
                predicted_present and ground_truth_present
            )

    field_metrics = {}
    for field in FIELDS:
        metrics = counts_to_metrics(*counts[field])
        gt_present = coverage[field]["ground_truth"]
        metrics["receipt_coverage"] = (
            coverage[field]["predicted_with_ground_truth"] / gt_present
            if gt_present else 0.0
        )
        metrics["prediction_rate_all_receipts"] = (
            coverage[field]["predicted_all"] / len(selected)
            if selected else 0.0
        )
        metrics["ground_truth_annotation_rate"] = (
            gt_present / len(selected) if selected else 0.0
        )
        field_metrics[field] = metrics

    macro_precision = float(np.mean([field_metrics[field]["precision"] for field in FIELDS]))
    macro_recall = float(np.mean([field_metrics[field]["recall"] for field in FIELDS]))
    macro_f1 = float(np.mean([field_metrics[field]["f1"] for field in FIELDS]))

    return {
        "n_receipts": len(selected),
        "overall": {
            "aggregation": "macro_average_of_three_field_metrics",
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
        },
        "fields": field_metrics,
    }


def bootstrap_metrics(records: list[dict], bootstrap_indices: np.ndarray) -> dict:
    overall_values = []
    field_values = {field: [] for field in FIELDS}
    for indices in bootstrap_indices:
        result = evaluate_records(records, indices)
        overall_values.append(result["overall"]["f1"])
        for field in FIELDS:
            field_values[field].append(result["fields"][field]["f1"])

    return {
        "overall_f1_ci95": percentile_ci(overall_values),
        "field_f1_ci95": {
            field: percentile_ci(field_values[field])
            for field in FIELDS
        },
    }


def percentile_ci(values) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def rounded(value, digits=4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item, digits) for item in value]
    return value


def extract_ground_truth(dataset_item) -> dict:
    ground_truth = dataset_item.get("ground_truth", {})
    if isinstance(ground_truth, str):
        try:
            ground_truth = json.loads(ground_truth).get("gt_parse", {})
        except json.JSONDecodeError:
            ground_truth = {}
    elif isinstance(ground_truth, dict) and "gt_parse" in ground_truth:
        ground_truth = ground_truth["gt_parse"]

    total_price = ""
    total = ground_truth.get("total", {}) if isinstance(ground_truth, dict) else {}
    if isinstance(total, dict):
        total_price = first_scalar(total.get("total_price"))

    menu = ground_truth.get("menu", []) if isinstance(ground_truth, dict) else []
    if isinstance(menu, dict):
        menu = [menu]
    elif not isinstance(menu, list):
        menu = []

    item_names = []
    for menu_item in menu:
        if not isinstance(menu_item, dict) or "nm" not in menu_item:
            continue
        item_name = coerce_item_name(menu_item["nm"])
        if item_name:
            item_names.append(item_name)

    return {
        "total_price": str(total_price or "").strip(),
        "item_names": item_names,
        "menu_items_count": str(len(menu)),
    }


def load_ground_truth_map() -> dict[int, dict]:
    from datasets import load_dataset

    cache_dir = Path(HF_CACHE_DIR)
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_ROOT / cache_dir
    dataset = load_dataset(
        HF_DATASET_NAME,
        split=HF_DATASET_SPLIT,
        cache_dir=str(cache_dir),
    )
    # Accuracy scoring only needs annotations; avoiding image decoding also
    # keeps score-only/preflight usable on machines without Pillow installed.
    if "image" in dataset.column_names:
        dataset = dataset.remove_columns("image")
    total = min(len(dataset), ACCURACY_SAMPLE_SIZE)
    return {
        index: extract_ground_truth(dataset[index])
        for index in range(total)
    }


def load_stage1_records(config: dict, expected_ids: set[int]) -> dict[int, dict]:
    path = PINNED_DIR / config["pinned_file"]
    records = read_jsonl(path)
    by_id = {}
    for record in records:
        image_idx = record.get("image_idx")
        if image_idx in by_id:
            raise ValueError(f"Duplicate image_idx={image_idx} in {path}")
        by_id[image_idx] = record

    actual_ids = set(by_id)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            f"Incomplete Stage-1 file {path}. Missing={missing[:10]}, extra={extra[:10]}"
        )

    errors = [record["image_idx"] for record in records if record.get("error")]
    if errors:
        raise ValueError(f"Stage-1 errors in {path}: image IDs {errors[:10]}")

    for record in records:
        prompt = record.get("prompt_used")
        if prompt != STRICT_STAGE1_PROMPT:
            raise ValueError(
                f"Unexpected Stage-1 prompt in {path} at image {record['image_idx']}: {prompt!r}"
            )
    return by_id


def validate_pinned_ground_truth(
    stage1_records: dict[int, dict],
    ground_truth_map: dict[int, dict],
    source_name: str,
) -> None:
    for image_idx, record in stage1_records.items():
        pinned_gt = record.get("ground_truth", {})
        current_gt = ground_truth_map[image_idx]
        if normalize_price(pinned_gt.get("total_price")) != normalize_price(
            current_gt.get("total_price")
        ):
            raise ValueError(f"Ground-truth total mismatch in {source_name}, image {image_idx}")
        if normalize_count(pinned_gt.get("menu_items_count")) != normalize_count(
            current_gt.get("menu_items_count")
        ):
            raise ValueError(f"Ground-truth count mismatch in {source_name}, image {image_idx}")


def load_all_stage1(ground_truth_map: dict[int, dict]) -> dict[str, dict[int, dict]]:
    expected_ids = set(ground_truth_map)
    all_records = {}
    for single_stage_id, config in STAGE1_CONFIGS.items():
        records = load_stage1_records(config, expected_ids)
        validate_pinned_ground_truth(records, ground_truth_map, config["pinned_file"])
        all_records[single_stage_id] = records
    return all_records


def preflight(check_ollama: bool) -> tuple[dict[int, dict], dict[str, dict[int, dict]]]:
    print(f"Protocol: {PROTOCOL_VERSION}")
    print(f"Project root: {PROJECT_ROOT}")
    ground_truth_map = load_ground_truth_map()
    if len(ground_truth_map) != ACCURACY_SAMPLE_SIZE:
        raise ValueError(
            f"Expected {ACCURACY_SAMPLE_SIZE} test receipts, found {len(ground_truth_map)}"
        )
    stage1_records = load_all_stage1(ground_truth_map)
    print(f"Dataset: {HF_DATASET_NAME}/{HF_DATASET_SPLIT}, N={len(ground_truth_map)}")
    for single_stage_id, config in STAGE1_CONFIGS.items():
        path = PINNED_DIR / config["pinned_file"]
        print(
            f"{single_stage_id}: {len(stage1_records[single_stage_id])} records, "
            f"sha256={sha256_file(path)}"
        )

    if check_ollama:
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError(
                "Python package 'ollama' is not installed in this environment. "
                "Activate the lab environment or install the project requirements."
            ) from exc

        for model in sorted({pipeline["text_model"] for pipeline in PIPELINES}):
            try:
                ollama.show(model)
            except Exception as exc:
                raise RuntimeError(f"Ollama model is unavailable: {model}: {exc}") from exc
            print(f"Ollama model available: {model}")

    print("Preflight passed.")
    return ground_truth_map, stage1_records


def load_existing_progress() -> tuple[list[dict], set[tuple[str, int]]]:
    records = read_jsonl(RAW_PROGRESS_FILE)
    completed = set()
    for record in records:
        if record.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError(
                f"Protocol mismatch in {RAW_PROGRESS_FILE}. Move the old file before rerunning."
            )
        key = (record.get("pipeline_id"), record.get("image_idx"))
        if record.get("error"):
            continue
        if key in completed:
            raise ValueError(f"Duplicate successful progress record: {key}")
        completed.add(key)
    return records, completed


def missing_progress_keys() -> list[tuple[str, int]]:
    _, completed = load_existing_progress()
    expected = {
        (pipeline["id"], image_idx)
        for pipeline in PIPELINES
        for image_idx in range(ACCURACY_SAMPLE_SIZE)
    }
    return sorted(expected - completed)


def run_stage2(
    ground_truth_map: dict[int, dict],
    stage1_records: dict[str, dict[int, dict]],
    selected_pipeline_ids: set[str],
) -> None:
    import ollama
    from tqdm import tqdm

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, completed = load_existing_progress()

    with RAW_PROGRESS_FILE.open("a", encoding="utf-8") as output:
        for pipeline in PIPELINES:
            pipeline_id = pipeline["id"]
            if pipeline_id not in selected_pipeline_ids:
                continue
            single_stage_id = pipeline["single_stage_id"]
            text_model = pipeline["text_model"]
            source_records = stage1_records[single_stage_id]
            print(f"Running {pipeline_id}: {single_stage_id} + {text_model}")

            for image_idx in tqdm(sorted(ground_truth_map), desc=pipeline_id):
                key = (pipeline_id, image_idx)
                if key in completed:
                    continue

                stage1_record = source_records[image_idx]
                raw_stage1_output = stage1_record.get("raw_vlm_output", "")
                prompt = STAGE2_PROMPT_TEMPLATE.format(stage1_output=raw_stage1_output)
                started = time.perf_counter()
                try:
                    response = ollama.generate(
                        model=text_model,
                        prompt=prompt,
                        options=OLLAMA_OPTIONS,
                    )
                    raw_llm_output = response.get("response", "")
                    error = None
                    response_metadata = {
                        "done_reason": response.get("done_reason"),
                        "load_duration_ns": response.get("load_duration"),
                        "prompt_eval_count": response.get("prompt_eval_count"),
                        "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
                        "eval_count": response.get("eval_count"),
                        "eval_duration_ns": response.get("eval_duration"),
                    }
                except Exception as exc:
                    raw_llm_output = ""
                    error = str(exc)
                    response_metadata = {}
                duration = time.perf_counter() - started

                predicted, parser_diagnostics = extract_fields(raw_llm_output)
                record = {
                    "protocol_version": PROTOCOL_VERSION,
                    "pipeline_id": pipeline_id,
                    "single_stage_id": single_stage_id,
                    "image_idx": image_idx,
                    "vlm_model": STAGE1_CONFIGS[single_stage_id]["vlm_model"],
                    "text_model": text_model,
                    "stage1_file": STAGE1_CONFIGS[single_stage_id]["pinned_file"],
                    "stage1_prompt": stage1_record.get("prompt_used"),
                    "stage2_prompt_template": STAGE2_PROMPT_TEMPLATE,
                    "ollama_options": OLLAMA_OPTIONS,
                    "ground_truth": ground_truth_map[image_idx],
                    "predicted": predicted,
                    "parser_diagnostics": parser_diagnostics,
                    "raw_llm_output": raw_llm_output,
                    "stage2_duration_s": round(duration, 6),
                    "response_metadata": response_metadata,
                    "timestamp_utc": utc_now(),
                    "error": error,
                }
                output.write(json.dumps(record, ensure_ascii=True) + "\n")
                output.flush()
                if error is None:
                    completed.add(key)


def build_single_stage_eval_records(
    ground_truth_map: dict[int, dict],
    stage1_records: dict[str, dict[int, dict]],
) -> dict[str, list[dict]]:
    configs = {}
    for single_stage_id, records in stage1_records.items():
        eval_records = []
        for image_idx in sorted(ground_truth_map):
            source = records[image_idx]
            predicted, diagnostics = extract_fields(source.get("raw_vlm_output", ""))
            eval_records.append({
                "image_idx": image_idx,
                "ground_truth": ground_truth_map[image_idx],
                "predicted": predicted,
                "parser_diagnostics": diagnostics,
                "error": source.get("error"),
            })
        configs[single_stage_id] = eval_records
    return configs


def build_two_stage_eval_records(
    ground_truth_map: dict[int, dict],
) -> dict[str, list[dict]]:
    raw_records, _ = load_existing_progress()
    by_pipeline = {pipeline["id"]: {} for pipeline in PIPELINES}
    for record in raw_records:
        if record.get("error"):
            continue
        pipeline_id = record.get("pipeline_id")
        if pipeline_id not in by_pipeline:
            continue
        image_idx = record.get("image_idx")
        if image_idx in by_pipeline[pipeline_id]:
            raise ValueError(
                f"Duplicate successful record for {pipeline_id}, image {image_idx}"
            )
        predicted, diagnostics = extract_fields(record.get("raw_llm_output", ""))
        by_pipeline[pipeline_id][image_idx] = {
            "image_idx": image_idx,
            "ground_truth": ground_truth_map[image_idx],
            "predicted": predicted,
            "parser_diagnostics": diagnostics,
            "response_metadata": record.get("response_metadata", {}),
            "error": record.get("error"),
        }

    expected_ids = set(ground_truth_map)
    result = {}
    for pipeline_id, records in by_pipeline.items():
        if set(records) != expected_ids:
            missing = sorted(expected_ids - set(records))
            raise ValueError(
                f"{pipeline_id} is incomplete in {RAW_PROGRESS_FILE}; missing {missing[:10]}"
            )
        result[pipeline_id] = [records[index] for index in sorted(records)]
    return result


def format_diagnostics(records: list[dict]) -> dict:
    total = len(records)
    payloads = sum(
        int(record["parser_diagnostics"].get("json_payload_parseable", False))
        for record in records
    )
    raw_compliant = sum(
        int(record["parser_diagnostics"].get("raw_json_compliant", False))
        for record in records
    )
    errors = sum(int(bool(record.get("error"))) for record in records)
    length_truncations = sum(
        int(record.get("response_metadata", {}).get("done_reason") == "length")
        for record in records
    )
    return {
        "parseable_json_payload_count": payloads,
        "parseable_json_payload_rate": payloads / total if total else 0.0,
        "raw_json_compliant_count": raw_compliant,
        "raw_json_compliant_rate": raw_compliant / total if total else 0.0,
        "inference_error_count": errors,
        "length_truncation_count": length_truncations,
        "length_truncation_rate": length_truncations / total if total else 0.0,
    }


def conditional_semantic_diagnostics(records: list[dict]) -> dict:
    parseable_records = [
        record for record in records
        if record["parser_diagnostics"].get("json_payload_parseable", False)
    ]
    if not parseable_records:
        return {
            "n_parseable": 0,
            "overall_f1": None,
            "field_f1": {field: None for field in FIELDS},
        }
    metrics = evaluate_records(parseable_records)
    return {
        "n_parseable": len(parseable_records),
        "overall_f1": metrics["overall"]["f1"],
        "field_f1": {
            field: metrics["fields"][field]["f1"]
            for field in FIELDS
        },
        "interpretation": (
            "Diagnostic score conditioned on parseable outputs; "
            "not the primary end-to-end score."
        ),
    }


def evaluate_all(
    ground_truth_map: dict[int, dict],
    stage1_records: dict[str, dict[int, dict]],
    bootstrap_iterations: int,
    seed: int,
) -> dict:
    single_records = build_single_stage_eval_records(ground_truth_map, stage1_records)
    two_stage_records = build_two_stage_eval_records(ground_truth_map)
    n = len(ground_truth_map)
    rng = np.random.default_rng(seed)
    bootstrap_indices = rng.integers(0, n, size=(bootstrap_iterations, n))

    single_results = []
    single_result_map = {}
    for single_stage_id, records in single_records.items():
        metrics = evaluate_records(records)
        ci = bootstrap_metrics(records, bootstrap_indices)
        result = {
            "configuration_id": single_stage_id,
            **STAGE1_CONFIGS[single_stage_id],
            **metrics,
            **ci,
            "format_diagnostics": format_diagnostics(records),
            "conditional_semantic_diagnostics": conditional_semantic_diagnostics(records),
        }
        single_results.append(rounded(result))
        single_result_map[single_stage_id] = result

    two_stage_results = []
    two_result_map = {}
    for pipeline in PIPELINES:
        pipeline_id = pipeline["id"]
        records = two_stage_records[pipeline_id]
        metrics = evaluate_records(records)
        ci = bootstrap_metrics(records, bootstrap_indices)
        result = {
            "pipeline_id": pipeline_id,
            "single_stage_id": pipeline["single_stage_id"],
            "vlm_model": STAGE1_CONFIGS[pipeline["single_stage_id"]]["vlm_model"],
            "vlm_category": STAGE1_CONFIGS[pipeline["single_stage_id"]]["category"],
            "text_model": pipeline["text_model"],
            **metrics,
            **ci,
            "format_diagnostics": format_diagnostics(records),
            "conditional_semantic_diagnostics": conditional_semantic_diagnostics(records),
        }
        two_stage_results.append(rounded(result))
        two_result_map[pipeline_id] = result

    single_comparison_specs = [
        ("FT_MINUS_BASE", "SS_FINETUNED", "SS_BASE"),
        ("GENERIC_MINUS_BASE", "SS_GENERIC", "SS_BASE"),
        ("FT_MINUS_GENERIC", "SS_FINETUNED", "SS_GENERIC"),
    ]
    single_stage_comparisons = []
    for comparison_id, left_id, right_id in single_comparison_specs:
        overall_deltas = []
        field_deltas = {field: [] for field in FIELDS}
        for indices in bootstrap_indices:
            left_boot = evaluate_records(single_records[left_id], indices)
            right_boot = evaluate_records(single_records[right_id], indices)
            overall_deltas.append(
                left_boot["overall"]["f1"] - right_boot["overall"]["f1"]
            )
            for field in FIELDS:
                field_deltas[field].append(
                    left_boot["fields"][field]["f1"]
                    - right_boot["fields"][field]["f1"]
                )

        single_stage_comparisons.append(rounded({
            "comparison_id": comparison_id,
            "left_configuration_id": left_id,
            "right_configuration_id": right_id,
            "delta_left_minus_right": (
                single_result_map[left_id]["overall"]["f1"]
                - single_result_map[right_id]["overall"]["f1"]
            ),
            "delta_ci95": percentile_ci(overall_deltas),
            "field_delta_left_minus_right": {
                field: (
                    single_result_map[left_id]["fields"][field]["f1"]
                    - single_result_map[right_id]["fields"][field]["f1"]
                )
                for field in FIELDS
            },
            "field_delta_ci95": {
                field: percentile_ci(field_deltas[field])
                for field in FIELDS
            },
        }))

    delta_results = []
    for pipeline in PIPELINES:
        pipeline_id = pipeline["id"]
        single_stage_id = pipeline["single_stage_id"]
        single_metric = single_result_map[single_stage_id]["overall"]["f1"]
        two_metric = two_result_map[pipeline_id]["overall"]["f1"]
        bootstrap_deltas = []
        field_bootstrap_deltas = {field: [] for field in FIELDS}

        for indices in bootstrap_indices:
            single_boot = evaluate_records(single_records[single_stage_id], indices)
            two_boot = evaluate_records(two_stage_records[pipeline_id], indices)
            bootstrap_deltas.append(
                two_boot["overall"]["f1"] - single_boot["overall"]["f1"]
            )
            for field in FIELDS:
                field_bootstrap_deltas[field].append(
                    two_boot["fields"][field]["f1"]
                    - single_boot["fields"][field]["f1"]
                )

        delta_results.append(rounded({
            "pipeline_id": pipeline_id,
            "single_stage_id": single_stage_id,
            "single_stage_overall_f1": single_metric,
            "two_stage_overall_f1": two_metric,
            "delta_stage2_minus_single": two_metric - single_metric,
            "delta_ci95": percentile_ci(bootstrap_deltas),
            "field_delta_stage2_minus_single": {
                field: (
                    two_result_map[pipeline_id]["fields"][field]["f1"]
                    - single_result_map[single_stage_id]["fields"][field]["f1"]
                )
                for field in FIELDS
            },
            "field_delta_ci95": {
                field: percentile_ci(field_bootstrap_deltas[field])
                for field in FIELDS
            },
        }))

    provenance = {
        "protocol_version": PROTOCOL_VERSION,
        "scoring_revision": 2,
        "generated_at_utc": utc_now(),
        "dataset": HF_DATASET_NAME,
        "dataset_split": HF_DATASET_SPLIT,
        "n_receipts": n,
        "fields": list(FIELDS),
        "overall_aggregation": "macro-average of three field-level F1 scores",
        "scalar_error_rule": "wrong non-empty prediction adds one FP and one FN",
        "item_name_rule": "NFKC casefolded alphanumeric exact multiset matching",
        "bootstrap": {
            "method": "paired receipt-level percentile bootstrap with replacement",
            "iterations": bootstrap_iterations,
            "seed": seed,
        },
        "stage1_prompt": STRICT_STAGE1_PROMPT,
        "stage2_prompt_template": STAGE2_PROMPT_TEMPLATE,
        "ollama_options": OLLAMA_OPTIONS,
        "input_sha256": {
            config_id: sha256_file(PINNED_DIR / config["pinned_file"])
            for config_id, config in STAGE1_CONFIGS.items()
        },
        "raw_progress_sha256": sha256_file(RAW_PROGRESS_FILE),
        "scoring_script_sha256": sha256_file(Path(__file__).resolve()),
    }

    write_json(SINGLE_STAGE_FILE, single_results)
    write_json(TWO_STAGE_FILE, two_stage_results)
    write_json(DELTA_FILE, delta_results)
    write_json(SINGLE_COMPARISON_FILE, single_stage_comparisons)
    summary = {
        "provenance": provenance,
        "single_stage": single_results,
        "paired_single_stage_comparisons": single_stage_comparisons,
        "two_stage": two_stage_results,
        "paired_stage2_deltas": delta_results,
    }
    write_json(SUMMARY_FILE, summary)
    print_results(
        single_results,
        single_stage_comparisons,
        two_stage_results,
        delta_results,
    )
    return summary


def print_results(
    single_results: list[dict],
    single_comparisons: list[dict],
    two_results: list[dict],
    deltas: list[dict],
) -> None:
    print("\nCORRECTED SINGLE-STAGE METRICS")
    print("ID              Overall F1   95% CI              Total     Names     Count")
    for result in single_results:
        ci = result["overall_f1_ci95"]
        fields = result["fields"]
        print(
            f"{result['configuration_id']:<15} "
            f"{result['overall']['f1']:<12.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}]  "
            f"{fields['total_price']['f1']:.4f}    "
            f"{fields['item_names']['f1']:.4f}    "
            f"{fields['menu_items_count']['f1']:.4f}"
        )

    print("\nPAIRED SINGLE-STAGE COMPARISONS")
    print("Comparison          Delta      95% paired CI")
    for result in single_comparisons:
        ci = result["delta_ci95"]
        print(
            f"{result['comparison_id']:<19} "
            f"{result['delta_left_minus_right']:+.4f}    "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
        )

    print("\nCORRECTED TWO-STAGE METRICS")
    print("ID   Overall F1   95% CI              Total     Names     Count")
    for result in two_results:
        ci = result["overall_f1_ci95"]
        fields = result["fields"]
        print(
            f"{result['pipeline_id']:<4} "
            f"{result['overall']['f1']:<12.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}]  "
            f"{fields['total_price']['f1']:.4f}    "
            f"{fields['item_names']['f1']:.4f}    "
            f"{fields['menu_items_count']['f1']:.4f}"
        )

    print("\nPAIRED STAGE-2 DELTAS")
    print("ID   Stage2 - Single   95% paired CI")
    for result in deltas:
        ci = result["delta_ci95"]
        print(
            f"{result['pipeline_id']:<4} "
            f"{result['delta_stage2_minus_single']:+.4f}            "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
        )

    print(f"\nOutputs written to: {OUTPUT_DIR}")


def run_self_tests() -> None:
    assert normalize_price("Rp 60.000") == "60000"
    assert normalize_price("60,000") == "60000"
    assert normalize_price("60000.00") == "60000"
    assert normalize_price("8.000,50") == "8000.5"
    assert normalize_count("3.0") == "3"

    assert scalar_counts("wrong", "right", normalize_name) == (0, 1, 1)
    assert item_name_counts(["Tea", "Tea"], ["tea", "Coffee"]) == (1, 1, 1)
    assert item_name_counts(["DONAT GULA @11000"], ["DONAT GULA"]) == (0, 1, 1)

    native_json = json.dumps({
        "menu": [{"nm": ["Tea"]}, {"nm": "Coffee"}],
        "total": {"total_price": ["60,000"]},
    })
    fields, diagnostics = extract_fields(native_json)
    assert diagnostics["raw_json_compliant"] is True
    assert fields == {
        "total_price": "60,000",
        "item_names": ["Tea", "Coffee"],
        "menu_items_count": "2",
    }

    fenced = f"```json\n{native_json}\n```"
    _, diagnostics = extract_fields(fenced)
    assert diagnostics["json_payload_parseable"] is True
    assert diagnostics["raw_json_compliant"] is False

    records = [{
        "predicted": {
            "total_price": "60000",
            "item_names": ["Tea"],
            "menu_items_count": "2",
        },
        "ground_truth": {
            "total_price": "60.000",
            "item_names": ["Tea"],
            "menu_items_count": "1",
        },
    }]
    result = evaluate_records(records)
    assert result["fields"]["total_price"]["f1"] == 1.0
    assert result["fields"]["item_names"]["f1"] == 1.0
    assert result["fields"]["menu_items_count"]["f1"] == 0.0
    assert abs(result["overall"]["f1"] - (2 / 3)) < 1e-12
    print("All self-tests passed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Corrected three-field accuracy runner for the ICAITech revision."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Validate inputs and Ollama models.")
    mode.add_argument("--run-stage2", action="store_true", help="Run/resume all Stage-2 calls, then score.")
    mode.add_argument("--score-only", action="store_true", help="Score an already-complete v2 run.")
    mode.add_argument("--self-test", action="store_true", help="Run local metric/parser tests only.")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=[pipeline["id"] for pipeline in PIPELINES],
        default=[pipeline["id"] for pipeline in PIPELINES],
        help="Pipeline IDs to run. Omit to run all P1-P9.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=BOOTSTRAP_ITERATIONS,
    )
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_tests()
        return

    ground_truth_map, stage1_records = preflight(check_ollama=not args.score_only)
    if args.preflight:
        return

    if args.run_stage2:
        run_stage2(ground_truth_map, stage1_records, set(args.pipelines))
        missing = missing_progress_keys()
        if missing:
            print(
                f"Run is not complete: {len(missing)} pipeline/image calls remain. "
                "Rerun the same command to resume."
            )
            print(f"First missing keys: {missing[:10]}")
            return

    evaluate_all(
        ground_truth_map,
        stage1_records,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
