"""Two reviewer-requested baselines for the corrected ICAITech receipt study.

On the RTX 4070 lab machine (Python environment with datasets, Pillow and numpy):
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline ocr --mode preflight
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline ocr --mode validation
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline ocr --mode accuracy
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline ocr --mode latency
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline donut --mode preflight
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline donut --mode accuracy
  python "Paper Acaitech/lab_comparison_baselines.py" --baseline donut --mode latency

OCR requires the Tesseract executable and eng + ind language data. Donut requires
PyTorch (CUDA), transformers, sentencepiece and the published CORD-v2 weights.
Preflight performs one validation-image inference; the Donut preflight downloads
the checkpoint if it is not already cached. Accuracy saves all raw outputs and
three-field F1; latency uses the same 20 images and three repetitions as VLMs.
No test-set outputs or annotations are used to select the OCR parsing rules.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import platform
import random
import re
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_config import HF_CACHE_DIR, HF_DATASET_NAME, RESULTS_DIR
from lab_rerun_corrected_accuracy import (
    bootstrap_metrics,
    evaluate_records,
    extract_fields,
    extract_ground_truth,
    rounded,
)
from lab_rerun_speed_vram_benchmark import (
    VRAMTracker,
    get_vram_usage_mib,
    image_to_bytes,
    repetition_image_order,
    unload_all_models,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / RESULTS_DIR / "comparison_baselines_v1"
DONUT_ID = "naver-clova-ix/donut-base-finetuned-cord-v2"
DONUT_REVISION = "8003d433113256b4ce3a0f5bf604b29ff78a7451"
OCR_LANGUAGE = "eng+ind"
SAMPLE_SIZE = 20
REPETITIONS = 3
SEED = 42
MAX_DONUT_TOKENS = 768
EMPTY = {"total_price": "", "item_names": [], "menu_items_count": ""}

# Fixed, merchant-independent rules. Any proposed adjustment must be evaluated
# on the validation split and frozen before running --mode accuracy.
TOTAL_LABEL = re.compile(
    r"\b(?:grand\s*total|total(?:\s*(?:pay(?:able|ment)?|bayar|harga|belanja|amount))?"
    r"|jumlah(?:\s*bayar)?|amount\s*due|balance\s*due)\b",
    re.I,
)
NON_TOTAL = re.compile(
    r"\b(?:sub\s*total|discount|diskon|tax|pajak|ppn|service|cash|tunai|kembali|change)\b",
    re.I,
)
NON_ITEM = re.compile(
    r"\b(?:total|subtotal|sub\s*total|discount|diskon|tax|pajak|ppn|service|cash|"
    r"kembali|change|payment|pembayaran|receipt|struk|invoice|telp|phone|date|tanggal)\b",
    re.I,
)
MONEY = re.compile(r"(?:rp\.?\s*)?\d[\d.,]*", re.I)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def script_hash() -> str:
    return sha256(Path(__file__).read_bytes())


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=True)


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ocr_lines(tsv: str) -> list[dict]:
    """Keep Tesseract's line and bounding-box information, including repeated lines."""
    groups: dict[tuple[int, ...], list[dict]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        word = (row.get("text") or "").strip()
        if row.get("level") != "5" or not word:
            continue
        try:
            group = tuple(int(row[key]) for key in ("page_num", "block_num", "par_num", "line_num"))
            groups[group].append({
                "text": word,
                "x": int(row["left"]),
                "y": int(row["top"]),
                "width": int(row["width"]),
            })
        except (KeyError, TypeError, ValueError):
            continue
    return [
        {"text": " ".join(w["text"] for w in words), "words": words,
         "y": min(w["y"] for w in words)}
        for _, group_words in sorted(groups.items(), key=lambda pair: min(w["y"] for w in pair[1]))
        for words in [sorted(group_words, key=lambda w: w["x"])]
    ]


def line_amount(line: dict) -> str:
    """Prefer the last monetary token on a line; do not use item quantities."""
    candidates = [value for value in MONEY.findall(line["text"])
                  if len(re.sub(r"\D", "", value)) >= 3]
    return candidates[-1] if candidates else ""


def parse_ocr(tsv: str, image_width: int) -> dict:
    lines = ocr_lines(tsv)
    total_candidates = []
    for position, line in enumerate(lines):
        label = line["text"]
        if TOTAL_LABEL.search(label) and not NON_TOTAL.search(label):
            amount = line_amount(line)
            if not amount and position + 1 < len(lines):
                amount = line_amount(lines[position + 1])
            if amount:
                total_candidates.append((position, amount))

    # Menu lines normally precede the receipt summary. Do not learn per-merchant
    # positions or use a value printed elsewhere as a replacement for missing OCR.
    summary_start = min((i for i, _ in total_candidates), default=len(lines))
    names = []
    for line in lines[:summary_start]:
        if NON_ITEM.search(line["text"]):
            continue
        words = line["words"]
        trailing = next(
            (i for i in range(len(words) - 1, -1, -1)
             if MONEY.fullmatch(words[i]["text"].strip())
             and words[i]["x"] >= image_width * 0.45
             and len(re.sub(r"\D", "", words[i]["text"])) >= 3),
            None,
        )
        if trailing is None:
            continue
        name = " ".join(word["text"] for word in words[:trailing]).strip()
        name = re.sub(r"^\s*(?:\d{1,2}\s*[xX*]?\s+)", "", name).strip(" -:.")
        if name and re.search(r"[A-Za-z]", name) and len(name) > 2:
            names.append(name)

    return {
        "total_price": total_candidates[-1][1] if total_candidates else "",
        "item_names": names,
        "menu_items_count": len(names) if names else "",
    }


def check_environment(baseline: str, mode: str) -> dict:
    versions = {
        "baseline": baseline, "script_sha256": script_hash(),
        "platform": platform.platform(), "python": platform.python_version(),
    }
    if baseline == "ocr":
        try:
            versions["tesseract"] = subprocess.check_output(
                ["tesseract", "--version"], stderr=subprocess.STDOUT, text=True, timeout=15
            ).splitlines()[0]
            langs = subprocess.check_output(
                ["tesseract", "--list-langs"], stderr=subprocess.STDOUT, text=True, timeout=15
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Install Tesseract and put tesseract.exe on PATH") from exc
        missing = set(OCR_LANGUAGE.split("+")) - set(langs.splitlines())
        if missing:
            raise RuntimeError(f"Missing Tesseract language packs: {sorted(missing)}")
        versions["languages"] = OCR_LANGUAGE
    else:
        try:
            import torch
            import transformers
            import sentencepiece  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Donut requires torch (CUDA), transformers and sentencepiece") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("Donut baseline requires a CUDA GPU; use the RTX 4070 lab machine")
        versions.update({"torch": torch.__version__, "transformers": transformers.__version__})
        versions["donut_model"] = DONUT_ID
        versions["donut_revision"] = DONUT_REVISION
    if mode == "latency" or baseline == "donut":
        try:
            gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
                text=True, timeout=15,
            ).strip().splitlines()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("nvidia-smi is required on the lab PC") from exc
        if len(gpu) != 1 or "RTX 4070," not in gpu[0] or "12282 MiB" not in gpu[0]:
            raise RuntimeError(f"Expected the single RTX 4070 (12 GB) lab GPU; found {gpu}")
        versions["gpu"] = gpu[0]
    return versions


def load_donut():
    import torch
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    processor = DonutProcessor.from_pretrained(DONUT_ID, revision=DONUT_REVISION)
    model = VisionEncoderDecoderModel.from_pretrained(
        DONUT_ID, revision=DONUT_REVISION, torch_dtype=torch.float16
    ).to("cuda")
    model.eval()
    return processor, model


def infer(baseline: str, image_bytes: bytes, model=None) -> tuple[str, dict]:
    if baseline == "ocr":
        from PIL import Image

        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", OCR_LANGUAGE, "--psm", "3", "tsv"],
            input=image_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[:500])
        tsv = result.stdout.decode("utf-8", errors="replace")
        with Image.open(io.BytesIO(image_bytes)) as image:
            obj = parse_ocr(tsv, image.width)
        return json.dumps(obj, ensure_ascii=True), {"ocr_tsv": tsv}

    import torch
    from PIL import Image

    processor, network = model
    with Image.open(io.BytesIO(image_bytes)) as image:
        pixels = processor(image.convert("RGB"), return_tensors="pt").pixel_values.to("cuda", dtype=torch.float16)
    prompt = processor.tokenizer("<s_cord-v2>", add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    with torch.inference_mode():
        output = network.generate(
            pixels, decoder_input_ids=prompt, max_length=MAX_DONUT_TOKENS,
            pad_token_id=processor.tokenizer.pad_token_id,
            eos_token_id=processor.tokenizer.eos_token_id, use_cache=True,
            bad_words_ids=(
                [[processor.tokenizer.unk_token_id]]
                if processor.tokenizer.unk_token_id is not None else None
            ),
        )
    raw = processor.batch_decode(output)[0]
    cleaned = raw.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
    cleaned = re.sub(r"^<s_cord-v2>", "", cleaned).strip()
    obj = processor.token2json(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Donut did not produce a JSON object")
    return json.dumps(obj, ensure_ascii=True), {
        "raw_model_output": raw, "generated_tokens": output.shape[-1],
        "length_capped": output.shape[-1] >= MAX_DONUT_TOKENS,
    }


def dataset_for(split: str):
    from datasets import load_dataset

    cache = Path(HF_CACHE_DIR)
    if not cache.is_absolute():
        cache = ROOT / cache
    return load_dataset(HF_DATASET_NAME, split=split, cache_dir=str(cache))


def paths(baseline: str, mode: str) -> tuple[Path, Path, Path]:
    stem = f"{baseline}_{mode}"
    return (OUTPUT_DIR / f"{stem}_manifest.json", OUTPUT_DIR / f"{stem}_progress.jsonl",
            OUTPUT_DIR / f"{stem}_summary.json")


def prepare_run(baseline: str, mode: str, indices: list[int], fingerprint: str | None,
                environment: dict, restart: bool) -> tuple[Path, Path, Path, dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path, progress_path, summary_path = paths(baseline, mode)
    if restart:
        for path in (manifest_path, progress_path, summary_path):
            path.unlink(missing_ok=True)
    expected = {
        "baseline": baseline, "mode": mode, "script_sha256": script_hash(),
        "dataset": HF_DATASET_NAME, "dataset_split": "validation" if mode == "validation" else "test",
        "dataset_fingerprint": fingerprint, "indices": indices, "environment": environment,
        "preprocessing": "RGB, max dimension 1200px, JPEG quality 85",
        "scorer": "lab_rerun_corrected_accuracy.py: three-field standard IE macro-F1",
        "seed": SEED, "repetitions": REPETITIONS if mode == "latency" else 1,
    }
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != expected:
            raise ValueError(f"{manifest_path} belongs to a different run; use --restart")
    else:
        if progress_path.exists() or summary_path.exists():
            raise ValueError(f"Orphan outputs at {progress_path}; use --restart")
        write_json(manifest_path, expected)
    return manifest_path, progress_path, summary_path, expected


def run_accuracy(baseline: str, mode: str, restart: bool, environment: dict) -> None:
    split = "validation" if mode == "validation" else "test"
    if baseline == "ocr" and mode == "accuracy":
        validation_manifest = paths("ocr", "validation")[0]
        validation_summary = paths("ocr", "validation")[2]
        if not validation_manifest.exists() or not validation_summary.exists():
            raise RuntimeError("Run OCR --mode validation and review its result before test")
        with validation_manifest.open(encoding="utf-8") as handle:
            if json.load(handle)["script_sha256"] != script_hash():
                raise RuntimeError("OCR rules changed after validation; rerun validation first")
    ds = dataset_for(split)
    if len(ds) != 100:
        raise ValueError(f"Expected 100 {split} receipts, found {len(ds)}")
    indices = list(range(len(ds)))
    _, progress_path, summary_path, _ = prepare_run(
        baseline, mode, indices, getattr(ds, "_fingerprint", None), environment, restart
    )
    previous = read_jsonl(progress_path)
    by_index = {record["image_idx"]: record for record in previous}
    if len(by_index) != len(previous) or any(i not in indices or record.get("baseline") != baseline
                                                for i, record in by_index.items()):
        raise ValueError("Existing progress has duplicate or invalid receipt IDs")
    for index, record in by_index.items():
        if (record.get("image_sha256") != sha256(image_to_bytes(ds[index]["image"]))
                or record.get("ground_truth") != extract_ground_truth(ds[index])):
            raise ValueError(f"Existing record {index} does not match this dataset; use --restart")
    model = load_donut() if baseline == "donut" and len(by_index) < len(indices) else None
    for index in indices:
        if index in by_index:
            continue
        image_bytes = image_to_bytes(ds[index]["image"])
        ground_truth = extract_ground_truth(ds[index])
        started = time.perf_counter()
        try:
            output, diagnostic = infer(baseline, image_bytes, model)
            predicted, parse_diagnostic = extract_fields(output)
            error = None
        except Exception as exc:
            output, diagnostic = "", {}
            predicted, parse_diagnostic = dict(EMPTY), {}
            error = f"{type(exc).__name__}: {exc}"
        record = {
            "baseline": baseline, "image_idx": index, "image_sha256": sha256(image_bytes),
            "ground_truth": ground_truth, "predicted": predicted, "raw_output": output,
            "diagnostics": diagnostic, "parser_diagnostics": parse_diagnostic,
            "duration_s": time.perf_counter() - started, "error": error,
        }
        append_jsonl(progress_path, record)
        by_index[index] = record
        print(f"{baseline} {split} {index + 1}/100", "ERROR: " + error if error else "OK", flush=True)

    records = [by_index[index] for index in indices]
    metrics_input = [{"predicted": record["predicted"], "ground_truth": record["ground_truth"]}
                     for record in records]
    bootstrap = np.random.default_rng(SEED).integers(0, len(records), size=(1000, len(records)))
    report = {
        "baseline": baseline, "split": split, "n_receipts": len(records),
        "n_errors": sum(bool(record["error"]) for record in records),
        "metrics": rounded(evaluate_records(metrics_input)),
        "confidence_intervals": rounded(bootstrap_metrics(metrics_input, bootstrap)),
        "raw_progress_sha256": sha256(progress_path.read_bytes()),
    }
    if report["n_errors"] == len(records):
        raise RuntimeError(f"Every {baseline} request failed; inspect {progress_path} and rerun with --restart")
    write_json(summary_path, report)
    print(f"{baseline} {split} macro-F1: {report['metrics']['overall']['f1']:.4f}")
    print(f"Saved: {summary_path}")


def run_latency(baseline: str, restart: bool, environment: dict) -> None:
    accuracy_summary = paths(baseline, "accuracy")[2]
    accuracy_progress = paths(baseline, "accuracy")[1]
    if not accuracy_summary.exists():
        raise RuntimeError(f"First complete {baseline} --mode accuracy")
    with accuracy_summary.open(encoding="utf-8") as handle:
        accuracy_report = json.load(handle)
    if (accuracy_report.get("baseline") != baseline or accuracy_report.get("n_receipts") != 100
            or not accuracy_progress.exists()
            or accuracy_report.get("raw_progress_sha256") != sha256(accuracy_progress.read_bytes())):
        raise RuntimeError("The accuracy run is incomplete or changed; rerun accuracy first")
    environment = {**environment, "accuracy_raw_progress_sha256": accuracy_report["raw_progress_sha256"]}
    ds = dataset_for("test")
    if len(ds) != 100:
        raise ValueError("Latency protocol requires the 100-receipt CORD-v2 test split")
    sampled = random.Random(SEED).sample(range(len(ds)), SAMPLE_SIZE)
    _, progress_path, summary_path, _ = prepare_run(
        baseline, "latency", sampled, getattr(ds, "_fingerprint", None), environment, restart
    )
    if progress_path.exists() and len(read_jsonl(progress_path)) != SAMPLE_SIZE * REPETITIONS:
        raise RuntimeError("Latency must restart an interrupted run to preserve cold labels; use --restart")
    if progress_path.exists():
        if summary_path.exists():
            print(f"Already complete: {summary_path}")
            return
        raise RuntimeError("Raw latency run has no summary; rerun with --restart")
    images = {idx: image_to_bytes(ds[idx]["image"]) for idx in sampled}
    for repetition in range(1, REPETITIONS + 1):
        unload_all_models()  # outside the timed interval; verify Ollama is idle
        model = None
        if baseline == "donut":
            import torch

            torch.cuda.empty_cache()
        idle = get_vram_usage_mib()
        for request_index, idx in enumerate(repetition_image_order(sampled, repetition)):
            tracker = VRAMTracker() if baseline == "donut" else None
            if tracker:
                tracker.start()
            started = time.perf_counter()
            try:
                if baseline == "donut" and model is None:
                    model = load_donut()  # cold request includes weight loading
                output, diagnostic = infer(baseline, images[idx], model)
            except Exception:
                if tracker:
                    tracker.stop()
                raise
            ended = time.perf_counter()
            if tracker:
                tracker.stop()
                tracker.validate_coverage(started, ended)
                samples = tracker.values_between(started, ended)
                if not samples:
                    raise RuntimeError("No VRAM sample during Donut request")
            else:
                samples = []  # CPU OCR does not have a GPU memory footprint
            append_jsonl(progress_path, {
                "baseline": baseline, "repetition": repetition, "request_index": request_index,
                "image_idx": idx, "image_sha256": sha256(images[idx]),
                "first_after_unload": request_index == 0,
                "latency_s": ended - started,
                "idle_gpu_vram_mib": idle if tracker else None,
                "peak_gpu_vram_mib": max(samples) if samples else None,
                "output_sha256": sha256(output.encode("utf-8")),
                "length_capped": diagnostic.get("length_capped", False),
            })
            print(f"{baseline} latency rep {repetition}/{REPETITIONS} {request_index + 1}/{SAMPLE_SIZE}", flush=True)
        if baseline == "donut":
            del model
            gc.collect()
            torch.cuda.empty_cache()
    records = read_jsonl(progress_path)
    cold = [r["latency_s"] for r in records if r["first_after_unload"]]
    post = [r["latency_s"] for r in records if not r["first_after_unload"]]
    report = {
        "baseline": baseline, "n_requests": len(records), "n_first_after_unload": len(cold),
        "n_post_cold": len(post), "first_mean_s": round(statistics.mean(cold), 3),
        "post_cold_mean_s": round(statistics.mean(post), 3),
        "post_cold_p95_s": round(float(np.percentile(post, 95)), 3),
        "peak_gpu_vram_mib": max((r["peak_gpu_vram_mib"] or 0) for r in records) if baseline == "donut" else None,
        "note": ("OCR launches a CPU process on every request; 'first' is not a model cold load."
                 if baseline == "ocr" else "First request includes model initialization; subsequent requests reuse the model."),
        "raw_progress_sha256": sha256(progress_path.read_bytes()),
    }
    write_json(summary_path, report)
    print(f"Saved: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, choices=("ocr", "donut"))
    parser.add_argument("--mode", required=True, choices=("preflight", "validation", "accuracy", "latency"))
    parser.add_argument("--restart", action="store_true", help="Replace only the chosen baseline/mode outputs")
    args = parser.parse_args()
    if args.mode == "validation" and args.baseline != "ocr":
        parser.error("Validation is only needed for the OCR rule-based baseline")
    environment = check_environment(args.baseline, args.mode)
    print(json.dumps(environment, indent=2))
    if args.mode == "preflight":
        ds = dataset_for("validation")
        image_bytes = image_to_bytes(ds[0]["image"])
        model = load_donut() if args.baseline == "donut" else None
        output, diagnostic = infer(args.baseline, image_bytes, model)
        predicted, _ = extract_fields(output)
        print("Validation-image smoke test:", json.dumps(predicted, ensure_ascii=True))
        print("Output diagnostic:", json.dumps({
            "output_chars": len(output), "length_capped": diagnostic.get("length_capped", False)
        }))
        return
    if args.mode in ("validation", "accuracy"):
        run_accuracy(args.baseline, args.mode, args.restart, environment)
    else:
        run_latency(args.baseline, args.restart, environment)


if __name__ == "__main__":
    main()
