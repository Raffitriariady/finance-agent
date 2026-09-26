"""Controlled three-field latency and VRAM benchmark for the ICAITech revision.

This protocol deliberately writes to a new output directory. The previous timing
run used a two-field prompt and an invalid cold-start label, so its files must not
be mixed with this run.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import io
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from eval_config import (
    HF_CACHE_DIR,
    HF_DATASET_NAME,
    HF_DATASET_SPLIT,
    RESULTS_DIR,
)


PROTOCOL_VERSION = "icaitech-latency-v2-three-field-controlled"
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / RESULTS_DIR / "latency_v2_corrected"
PROGRESS_FILE = OUTPUT_DIR / "latency_progress.jsonl"
PROBE_FILE = OUTPUT_DIR / "residency_probes.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "latency_summary.json"
MANIFEST_FILE = OUTPUT_DIR / "run_manifest.json"
RUN_LOCK_FILE = OUTPUT_DIR / ".run.lock"

SAMPLE_SIZE = 20
REPETITIONS = 3
RANDOM_SEED = 42

STAGE1_PROMPT = (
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

STAGE1_OPTIONS = {"temperature": 0.0, "num_predict": 1024, "num_ctx": 4096}
STAGE2_OPTIONS = {"temperature": 0.0, "num_predict": 512, "num_ctx": 4096}
KEEP_ALIVE = "10m"
VRAM_POLL_INTERVAL_MS = 100
FLUSH_TIMEOUT_S = 60
GPU_INDEX = 0

VLM_CONFIGS = [
    {
        "single_id": "SS_GENERIC",
        "vlm": "qwen2.5vl",
        "category": "generic_strict_json",
    },
    {
        "single_id": "SS_FINETUNED",
        "vlm": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf",
        "category": "finetuned",
    },
    {
        "single_id": "SS_BASE",
        "vlm": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M",
        "category": "base_ablation",
    },
]
TEXT_MODELS = ["qwen2.5:14b", "gemma4:e4b", "llama3.1:8b"]

CONFIGURATIONS = [
    {
        "id": vlm["single_id"],
        "architecture": "single_stage",
        "vlm": vlm["vlm"],
        "text": None,
        "category": vlm["category"],
    }
    for vlm in VLM_CONFIGS
]

pipeline_number = 1
for vlm in VLM_CONFIGS:
    for text_model in TEXT_MODELS:
        CONFIGURATIONS.append(
            {
                "id": f"P{pipeline_number}",
                "architecture": "two_stage",
                "vlm": vlm["vlm"],
                "text": text_model,
                "category": vlm["category"],
            }
        )
        pipeline_number += 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
    temp_path.replace(path)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    recovered_trailing_record = False
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                is_unterminated_last_line = (
                    line_number == len(lines) and not line.endswith("\n")
                )
                if is_unterminated_last_line:
                    recovered_trailing_record = True
                    break
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    if recovered_trailing_record:
        print(f"Recovering interrupted trailing record in {path}")
        rewrite_jsonl(path, records)
    return records


def rewrite_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    temp_path.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_command(command: list[str], timeout: int = 15) -> str:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command failed ({' '.join(command)}): {stderr}")
    return result.stdout.strip()


def get_vram_usage_mib() -> int:
    output = run_command(
        [
            "nvidia-smi",
            "-i",
            str(GPU_INDEX),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        timeout=10,
    )
    first_value = output.splitlines()[0].strip()
    try:
        return int(first_value)
    except ValueError as exc:
        raise RuntimeError(f"Unexpected nvidia-smi memory value: {first_value!r}") from exc


def ollama_ps_snapshot() -> dict:
    raw = run_command(["ollama", "ps"], timeout=10)
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    models = []
    if len(lines) > 1:
        models = [line.split()[0] for line in lines[1:] if line.split()]
    return {
        "captured_at_utc": utc_now(),
        "models": models,
        "raw": raw,
    }


class VRAMTracker:
    """Collect GPU memory samples through one persistent nvidia-smi process."""

    def __init__(self, interval_ms: int = VRAM_POLL_INTERVAL_MS):
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, int]] = []
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.first_sample = threading.Event()
        self.stderr = ""
        self.exited_early = False
        self.stopped = False

    def start(self) -> None:
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                str(GPU_INDEX),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-lms",
                str(self.interval_ms),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.thread = threading.Thread(target=self._read_samples, daemon=True)
        self.thread.start()
        if not self.first_sample.wait(timeout=5):
            self.stop()
            raise RuntimeError("nvidia-smi monitor did not produce a VRAM sample")

    def _read_samples(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            value = line.strip()
            if not value:
                continue
            try:
                memory_mib = int(value)
            except ValueError:
                continue
            self.samples.append((time.perf_counter(), memory_mib))
            self.first_sample.set()

    def peak_between(self, start: float, end: float) -> int:
        values = self.values_between(start, end)
        return max(values) if values else 0

    def values_between(self, start: float, end: float) -> list[int]:
        return [value for timestamp, value in self.samples if start <= timestamp <= end]

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        if self.process is not None and self.process.poll() is not None:
            self.exited_early = True
        elif self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.thread is not None:
            self.thread.join(timeout=3)
        if self.process is not None and self.process.stderr is not None:
            self.stderr = self.process.stderr.read().strip()

    def validate_coverage(self, start: float, end: float) -> None:
        if self.exited_early:
            raise RuntimeError("nvidia-smi monitor exited before the request completed")
        tolerance_s = 2 * self.interval_ms / 1000
        if not self.samples or self.samples[-1][0] < end - tolerance_s:
            raise RuntimeError("nvidia-smi samples do not cover the request endpoint")
        if self.samples[0][0] > start:
            raise RuntimeError("nvidia-smi samples do not cover the request start")


def unload_all_models() -> dict:
    before = ollama_ps_snapshot()
    for model_name in before["models"]:
        run_command(["ollama", "stop", model_name], timeout=30)

    deadline = time.monotonic() + FLUSH_TIMEOUT_S
    after = ollama_ps_snapshot()
    while after["models"] and time.monotonic() < deadline:
        time.sleep(1)
        after = ollama_ps_snapshot()
    if after["models"]:
        raise RuntimeError(f"Ollama models remained resident after unload: {after['models']}")

    idle_samples = []
    idle_deadline = time.monotonic() + FLUSH_TIMEOUT_S
    while time.monotonic() < idle_deadline:
        idle_samples.append(get_vram_usage_mib())
        if len(idle_samples) >= 3 and max(idle_samples[-3:]) - min(idle_samples[-3:]) <= 16:
            break
        time.sleep(1)
    if len(idle_samples) < 3:
        raise RuntimeError("VRAM did not reach a measurable idle state after unload")

    return {
        "resident_before_unload": before,
        "resident_after_unload": after,
        "idle_vram_samples_mib": idle_samples,
        "idle_vram_mib": round(statistics.median(idle_samples[-3:])),
    }


def image_to_bytes(pil_image: Any) -> bytes:
    image = pil_image
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    max_size = 1200
    width, height = image.size
    if width > max_size or height > max_size:
        scale = max_size / max(width, height)
        image = image.resize((int(width * scale), int(height * scale)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def response_value(response: Any, key: str, default: Any = None) -> Any:
    if isinstance(response, dict):
        return response.get(key, default)
    return getattr(response, key, default)


def stream_generate(**kwargs: Any) -> tuple[str, dict]:
    import ollama

    output_parts = []
    final_chunk: Any = {}
    first_token_elapsed_s = None
    started = time.perf_counter()
    for chunk in ollama.generate(stream=True, keep_alive=KEEP_ALIVE, **kwargs):
        final_chunk = chunk
        text = response_value(chunk, "response", "") or ""
        if text and first_token_elapsed_s is None:
            first_token_elapsed_s = time.perf_counter() - started
        output_parts.append(text)
    duration_s = time.perf_counter() - started
    output = "".join(output_parts)
    if not final_chunk or not bool(response_value(final_chunk, "done", False)):
        raise RuntimeError("Ollama stream ended without a completed final response")

    eval_count = response_value(final_chunk, "eval_count", 0) or 0
    eval_duration_ns = response_value(final_chunk, "eval_duration", 0) or 0
    throughput = (
        eval_count / (eval_duration_ns / 1e9)
        if eval_count and eval_duration_ns
        else None
    )
    metadata = {
        "duration_s": duration_s,
        "ttft_s": first_token_elapsed_s,
        "tokens_per_second": throughput,
        "done": True,
        "done_reason": response_value(final_chunk, "done_reason"),
        "load_duration_ns": response_value(final_chunk, "load_duration"),
        "prompt_eval_count": response_value(final_chunk, "prompt_eval_count"),
        "prompt_eval_duration_ns": response_value(
            final_chunk, "prompt_eval_duration"
        ),
        "eval_count": eval_count,
        "eval_duration_ns": eval_duration_ns,
        "total_duration_ns": response_value(final_chunk, "total_duration"),
        "response_chars": len(output),
        "response_sha256": sha256_text(output),
    }
    return output, metadata


def config_execution_order() -> list[dict]:
    configurations = [dict(config) for config in CONFIGURATIONS]
    random.Random(RANDOM_SEED).shuffle(configurations)
    return configurations


def repetition_image_order(
    sampled_indices: list[int], repetition: int
) -> list[int]:
    indices = list(sampled_indices)
    random.Random(f"{RANDOM_SEED}:images:{repetition}").shuffle(indices)
    return indices


def required_models() -> list[str]:
    models = {config["vlm"] for config in CONFIGURATIONS}
    models.update(config["text"] for config in CONFIGURATIONS if config["text"])
    return sorted(models)


def package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "unknown"


def parse_ollama_inventory(raw_inventory: str) -> list[dict]:
    lines = [line.split() for line in raw_inventory.splitlines()[1:] if line.strip()]
    return [
        {"name": columns[0], "model_id": columns[1] if len(columns) > 1 else None}
        for columns in lines
    ]


def preflight() -> dict:
    import ollama

    gpu_inventory = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        timeout=10,
    )
    gpu_rows = [row.strip() for row in gpu_inventory.splitlines() if row.strip()]
    if len(gpu_rows) != 1:
        raise RuntimeError(
            "This protocol requires exactly one visible NVIDIA GPU so Ollama "
            "inference and VRAM telemetry cannot be mismatched"
        )
    if not gpu_rows[0].startswith(f"{GPU_INDEX},"):
        raise RuntimeError(f"The only visible NVIDIA GPU is not index {GPU_INDEX}")

    ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    parsed_host = urlparse(
        ollama_host if "://" in ollama_host else f"http://{ollama_host}"
    ).hostname
    if parsed_host not in {"127.0.0.1", "localhost", "::1"}:
        raise RuntimeError(
            f"OLLAMA_HOST must be local for paired GPU telemetry, got {ollama_host!r}"
        )

    ollama_version = run_command(["ollama", "--version"], timeout=10)
    ollama_models = run_command(["ollama", "list"], timeout=15)
    for model_name in required_models():
        try:
            ollama.show(model_name)
        except Exception as exc:
            raise RuntimeError(f"Required Ollama model is unavailable: {model_name}") from exc
    return {
        "gpu": gpu_rows[0],
        "gpu_inventory": gpu_inventory,
        "gpu_index": GPU_INDEX,
        "ollama_host": ollama_host,
        "ollama_cli_version": ollama_version,
        "ollama_model_inventory": ollama_models,
        "ollama_model_identities": parse_ollama_inventory(ollama_models),
        "ollama_python_version": package_version("ollama"),
        "python_version": sys.version,
        "platform": platform.platform(),
    }


def run_request(
    config: dict,
    execution_position: int,
    sequence_index: int,
    repetition: int,
    request_index_in_repetition: int,
    image_idx: int,
    image_bytes: bytes,
    flush_evidence: dict,
) -> dict:
    record = {
        "protocol_version": PROTOCOL_VERSION,
        "configuration_id": config["id"],
        "architecture": config["architecture"],
        "category": config["category"],
        "execution_position": execution_position,
        "sequence_index": sequence_index,
        "repetition": repetition,
        "request_index_in_repetition": request_index_in_repetition,
        "image_idx": image_idx,
        "image_jpeg_sha256": sha256_bytes(image_bytes),
        "is_cold_start": request_index_in_repetition == 0,
        "cold_start_definition": "first request after verified Ollama model unload",
        "vlm_model": config["vlm"],
        "text_model": config["text"],
        "stage1_prompt_sha256": sha256_text(STAGE1_PROMPT),
        "stage2_prompt_template_sha256": sha256_text(STAGE2_PROMPT_TEMPLATE),
        "stage1_options": STAGE1_OPTIONS,
        "stage2_options": STAGE2_OPTIONS if config["text"] else None,
        "keep_alive": KEEP_ALIVE,
        "idle_vram_mib": flush_evidence["idle_vram_mib"],
        "flush_evidence": flush_evidence if request_index_in_repetition == 0 else None,
        "started_at_utc": utc_now(),
    }

    tracker = VRAMTracker()
    try:
        tracker.start()

        stage1_started = time.perf_counter()
        stage1_output, stage1_metadata = stream_generate(
            model=config["vlm"],
            prompt=STAGE1_PROMPT,
            images=[image_bytes],
            options=STAGE1_OPTIONS,
        )
        stage1_ended = time.perf_counter()

        stage2_metadata = None
        stage2_output = ""
        stage2_started = None
        stage2_ended = None
        if config["text"]:
            stage2_prompt = STAGE2_PROMPT_TEMPLATE.format(stage1_output=stage1_output)
            stage2_started = time.perf_counter()
            stage2_output, stage2_metadata = stream_generate(
                model=config["text"],
                prompt=stage2_prompt,
                options=STAGE2_OPTIONS,
            )
            stage2_ended = time.perf_counter()
        request_ended = stage2_ended or stage1_ended
        tracker.stop()
        tracker.validate_coverage(stage1_started, request_ended)
        stage1_samples = tracker.values_between(stage1_started, stage1_ended)
        if not stage1_samples:
            raise RuntimeError("No VRAM samples were captured during Stage 1")
        stage1_peak = tracker.peak_between(stage1_started, stage1_ended)
        stage2_peak = None
        if stage2_started is not None and stage2_ended is not None:
            stage2_samples = tracker.values_between(stage2_started, stage2_ended)
            if not stage2_samples:
                raise RuntimeError("No VRAM samples were captured during Stage 2")
            stage2_peak = tracker.peak_between(stage2_started, stage2_ended)
        request_samples = tracker.values_between(stage1_started, request_ended)
        if not request_samples:
            raise RuntimeError("No VRAM samples were captured during the request")
        request_peak = max(request_samples)

        stage1_duration = stage1_metadata["duration_s"]
        stage2_duration = stage2_metadata["duration_s"] if stage2_metadata else 0.0
        record.update(
            {
                "stage1": stage1_metadata,
                "stage2": stage2_metadata,
                "pipeline_latency_s": request_ended - stage1_started,
                "summed_stage_api_duration_s": stage1_duration + stage2_duration,
                "vram": {
                    "gpu_index": GPU_INDEX,
                    "stage1_peak_mib": stage1_peak,
                    "stage2_peak_mib": stage2_peak,
                    "request_peak_mib": request_peak,
                    "request_peak_delta_from_idle_mib": (
                        request_peak - flush_evidence["idle_vram_mib"]
                    ),
                    "poll_interval_ms": VRAM_POLL_INTERVAL_MS,
                    "sample_count": len(request_samples),
                    "monitor_stderr": tracker.stderr,
                    "samples": [
                        {
                            "offset_from_request_start_s": round(
                                timestamp - stage1_started, 6
                            ),
                            "used_mib": used_mib,
                        }
                        for timestamp, used_mib in tracker.samples
                        if stage1_started <= timestamp <= request_ended
                    ],
                },
                "stage1_output_sha256": sha256_text(stage1_output),
                "stage1_output_chars": len(stage1_output),
                "stage1_output": stage1_output,
                "stage2_output_sha256": (
                    sha256_text(stage2_output) if stage2_metadata else None
                ),
                "stage2_output_chars": len(stage2_output) if stage2_metadata else None,
                "stage2_output": stage2_output if stage2_metadata else None,
                "completed_at_utc": utc_now(),
                "error": None,
            }
        )
        return record
    except Exception as exc:
        tracker.stop()
        record.update(
            {
                "completed_at_utc": utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return record


def run_residency_probe(
    config: dict,
    execution_position: int,
    image_idx: int,
    image_bytes: bytes,
    flush_evidence: dict,
) -> dict:
    record = {
        "protocol_version": PROTOCOL_VERSION,
        "configuration_id": config["id"],
        "architecture": config["architecture"],
        "execution_position": execution_position,
        "image_idx": image_idx,
        "image_jpeg_sha256": sha256_bytes(image_bytes),
        "vlm_model": config["vlm"],
        "text_model": config["text"],
        "flush_evidence": flush_evidence,
        "started_at_utc": utc_now(),
        "cycles": [],
    }
    try:
        for cycle_index in range(2):
            cycle = {
                "cycle_index": cycle_index,
                "state": "cold" if cycle_index == 0 else "steady_probe",
                "before_stage1": ollama_ps_snapshot(),
                "vram_before_stage1_mib": get_vram_usage_mib(),
            }
            stage1_output, stage1_metadata = stream_generate(
                model=config["vlm"],
                prompt=STAGE1_PROMPT,
                images=[image_bytes],
                options=STAGE1_OPTIONS,
            )
            cycle.update(
                {
                    "stage1": stage1_metadata,
                    "stage1_output_sha256": sha256_text(stage1_output),
                    "stage1_output_chars": len(stage1_output),
                    "after_stage1": ollama_ps_snapshot(),
                    "vram_after_stage1_mib": get_vram_usage_mib(),
                }
            )

            if config["text"]:
                stage2_output, stage2_metadata = stream_generate(
                    model=config["text"],
                    prompt=STAGE2_PROMPT_TEMPLATE.format(stage1_output=stage1_output),
                    options=STAGE2_OPTIONS,
                )
                cycle.update(
                    {
                        "stage2": stage2_metadata,
                        "stage2_output_sha256": sha256_text(stage2_output),
                        "stage2_output_chars": len(stage2_output),
                        "after_stage2": ollama_ps_snapshot(),
                        "vram_after_stage2_mib": get_vram_usage_mib(),
                    }
                )
            else:
                cycle.update(
                    {
                        "stage2": None,
                        "stage2_output_sha256": None,
                        "stage2_output_chars": None,
                        "after_stage2": None,
                        "vram_after_stage2_mib": None,
                    }
                )
            record["cycles"].append(cycle)

        record.update({"completed_at_utc": utc_now(), "error": None})
        return record
    except Exception as exc:
        record.update(
            {
                "completed_at_utc": utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return record


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def rounded(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None else None


def mean_metric(records: list[dict], stage: str, field: str) -> float | None:
    values = [
        record[stage][field]
        for record in records
        if record.get(stage) and record[stage].get(field) is not None
    ]
    return statistics.mean(values) if values else None


def metric_count(records: list[dict], stage: str, field: str) -> int:
    return sum(
        1
        for record in records
        if record.get(stage) and record[stage].get(field) is not None
    )


def aggregate_decode_tps(records: list[dict], stage: str) -> float | None:
    stage_records = [
        record[stage]
        for record in records
        if record.get(stage)
        and record[stage].get("eval_count")
        and record[stage].get("eval_duration_ns")
    ]
    total_tokens = sum(record.get("eval_count") or 0 for record in stage_records)
    total_duration_ns = sum(record.get("eval_duration_ns") or 0 for record in stage_records)
    if not total_tokens or not total_duration_ns:
        return None
    return total_tokens / (total_duration_ns / 1e9)


def mean_ns_as_seconds(records: list[dict], stage: str, field: str) -> float | None:
    value = mean_metric(records, stage, field)
    return value / 1e9 if value is not None else None


def residency_counts(
    probes: list[dict], snapshot_name: str, cycle_state: str
) -> dict[str, int]:
    observed = Counter()
    for probe in probes:
        for cycle in probe.get("cycles", []):
            if cycle.get("state") != cycle_state:
                continue
            snapshot = cycle.get(snapshot_name)
            if snapshot is None:
                continue
            models = sorted(snapshot.get("models", []))
            observed[" | ".join(models) if models else "<none>"] += 1
    return dict(sorted(observed.items()))


def summarize(
    records: list[dict], probes: list[dict], execution_order: list[dict]
) -> dict:
    expected_count = SAMPLE_SIZE * REPETITIONS
    rows = []
    for config in CONFIGURATIONS:
        config_records = sorted(
            [record for record in records if record["configuration_id"] == config["id"]],
            key=lambda record: record["sequence_index"],
        )
        if len(config_records) != expected_count:
            raise ValueError(
                f"{config['id']} has {len(config_records)} records; expected {expected_count}"
            )
        errors = [record for record in config_records if record.get("error")]
        if errors:
            raise ValueError(f"{config['id']} contains {len(errors)} failed requests")
        config_probes = [
            probe for probe in probes if probe["configuration_id"] == config["id"]
        ]
        if len(config_probes) != 1:
            raise ValueError(
                f"{config['id']} has {len(config_probes)} residency probes; "
                "expected 1"
            )
        if any(probe.get("error") for probe in config_probes):
            raise ValueError(f"{config['id']} contains a failed residency probe")

        cold_records = [record for record in config_records if record["is_cold_start"]]
        steady_records = [record for record in config_records if not record["is_cold_start"]]
        if len(cold_records) != REPETITIONS:
            raise ValueError(
                f"{config['id']} must contain exactly {REPETITIONS} cold requests"
            )

        cold_latencies = [record["pipeline_latency_s"] for record in cold_records]
        steady_latencies = [record["pipeline_latency_s"] for record in steady_records]
        all_latencies = [record["pipeline_latency_s"] for record in config_records]
        peak_record = max(
            config_records, key=lambda record: record["vram"]["request_peak_mib"]
        )
        peak_vram = peak_record["vram"]["request_peak_mib"]
        peak_delta = max(
            record["vram"]["request_peak_delta_from_idle_mib"]
            for record in config_records
        )
        idle_vram = round(
            statistics.median(record["idle_vram_mib"] for record in cold_records)
        )
        row = {
            "configuration_id": config["id"],
            "architecture": config["architecture"],
            "category": config["category"],
            "vlm_model": config["vlm"],
            "text_model": config["text"],
            "n_requests": len(config_records),
            "n_cold_requests": len(cold_records),
            "n_steady_state_requests": len(steady_records),
            "cold_first_request_latency_mean_s": rounded(statistics.mean(cold_latencies)),
            "cold_first_request_latency_std_s": rounded(
                statistics.pstdev(cold_latencies)
            ),
            "cold_first_request_latencies_s": [rounded(value) for value in cold_latencies],
            "steady_state_latency_mean_s": rounded(statistics.mean(steady_latencies)),
            "steady_state_latency_std_s": rounded(statistics.pstdev(steady_latencies)),
            "steady_state_latency_median_s": rounded(statistics.median(steady_latencies)),
            "steady_state_latency_p95_s": rounded(percentile(steady_latencies, 0.95)),
            "all_request_latency_mean_s": rounded(statistics.mean(all_latencies)),
            "stage1_visible_ttft_mean_s": rounded(
                mean_metric(config_records, "stage1", "ttft_s")
            ),
            "stage1_visible_ttft_valid_count": metric_count(
                config_records, "stage1", "ttft_s"
            ),
            "stage2_visible_ttft_mean_s": rounded(
                mean_metric(config_records, "stage2", "ttft_s")
            ),
            "stage2_visible_ttft_valid_count": metric_count(
                config_records, "stage2", "ttft_s"
            ),
            "stage1_decode_tps": rounded(
                aggregate_decode_tps(config_records, "stage1"), 2
            ),
            "stage2_decode_tps": rounded(
                aggregate_decode_tps(config_records, "stage2"), 2
            ),
            "stage1_load_duration_mean_s": rounded(
                mean_ns_as_seconds(config_records, "stage1", "load_duration_ns")
            ),
            "stage2_load_duration_mean_s": rounded(
                mean_ns_as_seconds(config_records, "stage2", "load_duration_ns")
            ),
            "idle_vram_mib": idle_vram,
            "peak_vram_mib": peak_vram,
            "peak_vram_associated_idle_mib": peak_record["idle_vram_mib"],
            "maximum_paired_peak_delta_from_idle_mib": peak_delta,
            "stage1_length_stop_count": sum(
                record["stage1"].get("done_reason") == "length"
                for record in config_records
            ),
            "stage2_length_stop_count": sum(
                bool(record.get("stage2"))
                and record["stage2"].get("done_reason") == "length"
                for record in config_records
            ),
            "cold_probe_resident_sets_after_stage1": residency_counts(
                config_probes, "after_stage1", "cold"
            ),
            "cold_probe_resident_sets_after_stage2": residency_counts(
                config_probes, "after_stage2", "cold"
            ),
            "steady_probe_resident_sets_after_stage1": residency_counts(
                config_probes, "after_stage1", "steady_probe"
            ),
            "steady_probe_resident_sets_after_stage2": residency_counts(
                config_probes, "after_stage2", "steady_probe"
            ),
        }
        rows.append(row)

    return {
        "protocol_version": PROTOCOL_VERSION,
        "generated_at_utc": utc_now(),
        "cold_start_definition": (
            "only the first request after verified model unload in each repetition"
        ),
        "steady_state_definition": (
            "all requests after the first post-unload request in each repetition; "
            "model reloads may still occur and are reported separately"
        ),
        "execution_order": [config["id"] for config in execution_order],
        "configurations": rows,
    }


def print_summary(summary: dict) -> None:
    columns = (
        f"{'ID':<14} {'Arch':<12} {'Cold(s)':>9} {'Steady mean':>12} "
        f"{'p95':>9} {'Peak MiB':>9}"
    )
    print("\n" + columns)
    print("-" * len(columns))
    for row in summary["configurations"]:
        print(
            f"{row['configuration_id']:<14} {row['architecture']:<12} "
            f"{row['cold_first_request_latency_mean_s']:>9.3f} "
            f"{row['steady_state_latency_mean_s']:>12.3f} "
            f"{row['steady_state_latency_p95_s']:>9.3f} "
            f"{row['peak_vram_mib']:>9}"
        )


def build_manifest(
    sampled_indices: list[int],
    sample_image_sha256: dict[str, str],
    dataset_fingerprint: str | None,
    execution_order: list[dict],
    environment: dict,
) -> dict:
    environment_identity = {
        "gpu": environment["gpu"],
        "gpu_index": environment["gpu_index"],
        "ollama_host": environment["ollama_host"],
        "ollama_cli_version": environment["ollama_cli_version"],
        "ollama_python_version": environment["ollama_python_version"],
        "ollama_model_identities": environment["ollama_model_identities"],
        "python_version": environment["python_version"],
        "platform": environment["platform"],
    }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "running",
        "started_at_utc": utc_now(),
        "script_sha256": sha256_file(Path(__file__)),
        "dataset": HF_DATASET_NAME,
        "dataset_split": HF_DATASET_SPLIT,
        "dataset_fingerprint": dataset_fingerprint,
        "sample_size": SAMPLE_SIZE,
        "sample_indices": sampled_indices,
        "sample_image_jpeg_sha256": sample_image_sha256,
        "repetitions": REPETITIONS,
        "random_seed": RANDOM_SEED,
        "cold_start_definition": (
            "only request_index_in_repetition=0 after verified model unload"
        ),
        "configuration_execution_order": [config["id"] for config in execution_order],
        "stage1_prompt": STAGE1_PROMPT,
        "stage2_prompt_template": STAGE2_PROMPT_TEMPLATE,
        "stage1_options": STAGE1_OPTIONS,
        "stage2_options": STAGE2_OPTIONS,
        "keep_alive": KEEP_ALIVE,
        "vram_poll_interval_ms": VRAM_POLL_INTERVAL_MS,
        "gpu_index": GPU_INDEX,
        "configuration_definitions": CONFIGURATIONS,
        "environment": environment,
        "environment_identity": environment_identity,
        "output_files": {
            "progress": str(PROGRESS_FILE.relative_to(PROJECT_ROOT)),
            "residency_probes": str(PROBE_FILE.relative_to(PROJECT_ROOT)),
            "summary": str(SUMMARY_FILE.relative_to(PROJECT_ROOT)),
        },
    }


def validate_or_create_manifest(
    sampled_indices: list[int],
    sample_image_sha256: dict[str, str],
    dataset_fingerprint: str | None,
    execution_order: list[dict],
    environment: dict,
) -> dict:
    expected = build_manifest(
        sampled_indices,
        sample_image_sha256,
        dataset_fingerprint,
        execution_order,
        environment,
    )
    if not MANIFEST_FILE.exists():
        leftovers = [
            path.name for path in OUTPUT_DIR.iterdir() if path != RUN_LOCK_FILE
        ]
        if leftovers:
            raise ValueError(
                "Latency output directory is not empty and has no manifest. "
                f"Re-run with --restart. Files: {sorted(leftovers)}"
            )
        write_json(MANIFEST_FILE, expected)
        return expected

    existing = read_json(MANIFEST_FILE)
    if existing.get("status") not in {"running", "completed"}:
        raise ValueError("Existing manifest has an invalid run status")
    immutable_fields = (
        "protocol_version",
        "script_sha256",
        "dataset",
        "dataset_split",
        "dataset_fingerprint",
        "sample_size",
        "sample_indices",
        "sample_image_jpeg_sha256",
        "repetitions",
        "random_seed",
        "configuration_execution_order",
        "stage1_prompt",
        "stage2_prompt_template",
        "stage1_options",
        "stage2_options",
        "keep_alive",
        "vram_poll_interval_ms",
        "gpu_index",
        "configuration_definitions",
        "environment_identity",
    )
    mismatches = [
        field
        for field in immutable_fields
        if existing.get(field) != expected.get(field)
    ]
    if mismatches:
        raise ValueError(
            "Existing latency run uses a different protocol. Re-run with --restart. "
            f"Mismatched fields: {mismatches}"
        )
    if existing["status"] == "completed":
        hashed_outputs = (
            (PROGRESS_FILE, "progress_sha256"),
            (PROBE_FILE, "residency_probes_sha256"),
            (SUMMARY_FILE, "summary_sha256"),
        )
        for path, hash_field in hashed_outputs:
            if not path.exists() or sha256_file(path) != existing.get(hash_field):
                raise ValueError(
                    f"Completed run output failed integrity validation: {path.name}"
                )
    return existing


def remove_outputs() -> None:
    for path in (
        PROGRESS_FILE,
        PROBE_FILE,
        SUMMARY_FILE,
        MANIFEST_FILE,
    ):
        if path.exists():
            path.unlink()
        temp_path = path.with_suffix(path.suffix + ".tmp")
        if temp_path.exists():
            temp_path.unlink()


def acquire_run_lock() -> Any:
    RUN_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    handle = RUN_LOCK_FILE.open("a+b")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Another latency benchmark process is active") from exc
    atexit.register(handle.close)
    return handle


def validate_existing_data(
    records: list[dict],
    probes: list[dict],
    execution_order: list[dict],
    sampled_indices: list[int],
    sample_image_sha256: dict[str, str],
) -> None:
    config_by_id = {config["id"]: config for config in execution_order}
    position_by_id = {
        config["id"]: position
        for position, config in enumerate(execution_order, start=1)
    }
    seen_records: set[tuple[str, int]] = set()
    for record in records:
        config_id = record.get("configuration_id")
        if config_id not in config_by_id:
            raise ValueError(f"Progress contains unknown configuration: {config_id!r}")
        config = config_by_id[config_id]
        sequence_index = record.get("sequence_index")
        if not isinstance(sequence_index, int) or not 0 <= sequence_index < SAMPLE_SIZE * REPETITIONS:
            raise ValueError(f"{config_id} has invalid sequence index: {sequence_index!r}")
        record_key = (config_id, sequence_index)
        if record_key in seen_records:
            raise ValueError(f"Progress contains duplicate record: {record_key}")
        seen_records.add(record_key)

        repetition, request_index = divmod(sequence_index, SAMPLE_SIZE)
        repetition += 1
        expected_image_idx = repetition_image_order(
            sampled_indices, repetition
        )[request_index]
        expected_values = {
            "protocol_version": PROTOCOL_VERSION,
            "configuration_id": config_id,
            "architecture": config["architecture"],
            "execution_position": position_by_id[config_id],
            "repetition": repetition,
            "request_index_in_repetition": request_index,
            "image_idx": expected_image_idx,
            "image_jpeg_sha256": sample_image_sha256[str(expected_image_idx)],
            "is_cold_start": request_index == 0,
            "vlm_model": config["vlm"],
            "text_model": config["text"],
            "stage1_prompt_sha256": sha256_text(STAGE1_PROMPT),
            "stage2_prompt_template_sha256": sha256_text(STAGE2_PROMPT_TEMPLATE),
            "stage1_options": STAGE1_OPTIONS,
            "stage2_options": STAGE2_OPTIONS if config["text"] else None,
            "keep_alive": KEEP_ALIVE,
        }
        mismatches = [
            key for key, expected in expected_values.items() if record.get(key) != expected
        ]
        if mismatches:
            raise ValueError(
                f"Existing {config_id} record {sequence_index} does not match the "
                f"manifest: {mismatches}. Re-run with --restart."
            )
        if not record.get("error"):
            if record.get("pipeline_latency_s", 0) <= 0:
                raise ValueError(f"Existing {config_id} record has invalid latency")
            if not record.get("vram", {}).get("samples"):
                raise ValueError(f"Existing {config_id} record lacks VRAM samples")
            if record["vram"].get("gpu_index") != GPU_INDEX:
                raise ValueError(f"Existing {config_id} record uses another GPU")

    seen_probes: set[str] = set()
    expected_probe_image_idx = repetition_image_order(sampled_indices, 1)[0]
    for probe in probes:
        config_id = probe.get("configuration_id")
        if config_id not in config_by_id:
            raise ValueError(f"Probes contain unknown configuration: {config_id!r}")
        if config_id in seen_probes:
            raise ValueError(f"Probes contain duplicate configuration: {config_id}")
        seen_probes.add(config_id)
        config = config_by_id[config_id]
        expected_probe_values = {
            "protocol_version": PROTOCOL_VERSION,
            "configuration_id": config_id,
            "architecture": config["architecture"],
            "execution_position": position_by_id[config_id],
            "image_idx": expected_probe_image_idx,
            "image_jpeg_sha256": sample_image_sha256[str(expected_probe_image_idx)],
            "vlm_model": config["vlm"],
            "text_model": config["text"],
        }
        mismatches = [
            key
            for key, expected in expected_probe_values.items()
            if probe.get(key) != expected
        ]
        if mismatches:
            raise ValueError(
                f"Existing {config_id} residency probe does not "
                f"match the manifest: {mismatches}. Re-run with --restart."
            )
        cycle_states = [cycle.get("state") for cycle in probe.get("cycles", [])]
        if not probe.get("error") and cycle_states != ["cold", "steady_probe"]:
            raise ValueError(
                f"Existing {config_id} residency probe has invalid cycles"
            )


def validate_protocol() -> None:
    expected_ids = {"SS_GENERIC", "SS_FINETUNED", "SS_BASE"}
    expected_ids.update(f"P{index}" for index in range(1, 10))
    actual_ids = {config["id"] for config in CONFIGURATIONS}
    if (SAMPLE_SIZE, REPETITIONS, RANDOM_SEED) != (20, 3, 42):
        raise RuntimeError("Latency protocol constants must remain fixed at 20/3/42")
    if len(CONFIGURATIONS) != 12 or actual_ids != expected_ids:
        raise RuntimeError("Latency protocol must contain the approved 12 configurations")


def print_plan() -> None:
    print(f"Protocol: {PROTOCOL_VERSION}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Requests per configuration: {SAMPLE_SIZE * REPETITIONS}")
    print(
        f"Cold/steady requests per configuration: {REPETITIONS}/"
        f"{SAMPLE_SIZE * REPETITIONS - REPETITIONS}"
    )
    print("Residency probes per configuration: 1 (separate from latency samples)")
    print(f"Total configurations: {len(CONFIGURATIONS)} (3 single-stage + 9 two-stage)")
    print("Randomized execution order:")
    for position, config in enumerate(config_execution_order(), start=1):
        stage2 = f" + {config['text']}" if config["text"] else ""
        print(f"  {position:02d}. {config['id']}: {config['vlm']}{stage2}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the corrected three-field latency and VRAM benchmark."
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Delete only latency_v2_corrected outputs and restart the protocol.",
    )
    parser.add_argument(
        "--print-plan",
        action="store_true",
        help="Print the deterministic execution plan without running models.",
    )
    args = parser.parse_args()
    validate_protocol()

    if args.print_plan:
        print_plan()
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_lock = acquire_run_lock()
    if args.restart:
        remove_outputs()

    from datasets import load_dataset
    from tqdm import tqdm

    print(f"Protocol: {PROTOCOL_VERSION}")
    print("Running environment preflight...")
    environment = preflight()
    print(f"GPU: {environment['gpu']}")

    cache_dir = Path(HF_CACHE_DIR)
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_ROOT / cache_dir
    dataset = load_dataset(
        HF_DATASET_NAME,
        split=HF_DATASET_SPLIT,
        cache_dir=str(cache_dir),
    )
    if len(dataset) < SAMPLE_SIZE:
        raise ValueError(
            f"Dataset has {len(dataset)} rows; speed sample requires {SAMPLE_SIZE}"
        )
    sampled_indices = random.Random(RANDOM_SEED).sample(
        range(len(dataset)), SAMPLE_SIZE
    )
    execution_order = config_execution_order()

    print("Preprocessing sampled images on CPU...")
    image_bytes = {
        image_idx: image_to_bytes(dataset[image_idx]["image"])
        for image_idx in sampled_indices
    }
    sample_image_sha256 = {
        str(image_idx): sha256_bytes(image_bytes[image_idx])
        for image_idx in sampled_indices
    }
    dataset_fingerprint = getattr(dataset, "_fingerprint", None)
    manifest = validate_or_create_manifest(
        sampled_indices,
        sample_image_sha256,
        dataset_fingerprint,
        execution_order,
        environment,
    )

    expected_count = SAMPLE_SIZE * REPETITIONS
    records = read_jsonl(PROGRESS_FILE)
    probes = read_jsonl(PROBE_FILE)
    validate_existing_data(
        records,
        probes,
        execution_order,
        sampled_indices,
        sample_image_sha256,
    )

    for execution_position, config in enumerate(execution_order, start=1):
        config_records = [
            record for record in records if record["configuration_id"] == config["id"]
        ]
        config_probes = [
            probe for probe in probes if probe["configuration_id"] == config["id"]
        ]
        sequence_indices = {record.get("sequence_index") for record in config_records}
        complete = (
            len(config_records) == expected_count
            and sequence_indices == set(range(expected_count))
            and not any(record.get("error") for record in config_records)
            and len(config_probes) == 1
            and not any(probe.get("error") for probe in config_probes)
        )
        if complete:
            print(f"Skipping completed configuration {config['id']}")
            continue
        if config_records or config_probes:
            print(f"Discarding incomplete configuration {config['id']} and rerunning it")
            records = [
                record
                for record in records
                if record["configuration_id"] != config["id"]
            ]
            probes = [
                probe
                for probe in probes
                if probe["configuration_id"] != config["id"]
            ]
            rewrite_jsonl(PROGRESS_FILE, records)
            rewrite_jsonl(PROBE_FILE, probes)

        print(
            f"\n[{execution_position}/{len(execution_order)}] {config['id']} "
            f"({config['architecture']}): {config['vlm']}"
            + (f" + {config['text']}" if config["text"] else "")
        )
        sequence_index = 0
        for repetition in range(1, REPETITIONS + 1):
            flush_evidence = unload_all_models()
            if flush_evidence["resident_after_unload"]["models"]:
                raise RuntimeError("Model unload verification failed")

            image_order = repetition_image_order(sampled_indices, repetition)
            progress = tqdm(
                image_order,
                desc=f"{config['id']} rep {repetition}/{REPETITIONS}",
                unit="request",
            )
            for request_index, image_idx in enumerate(progress):
                progress.set_postfix_str("cold" if request_index == 0 else "steady")
                record = run_request(
                    config=config,
                    execution_position=execution_position,
                    sequence_index=sequence_index,
                    repetition=repetition,
                    request_index_in_repetition=request_index,
                    image_idx=image_idx,
                    image_bytes=image_bytes[image_idx],
                    flush_evidence=flush_evidence,
                )
                append_jsonl(PROGRESS_FILE, record)
                records.append(record)
                if record.get("error"):
                    raise RuntimeError(
                        f"{config['id']} request {sequence_index} failed: "
                        f"{record['error']}"
                    )
                sequence_index += 1

        probe_flush_evidence = unload_all_models()
        probe_image_idx = repetition_image_order(sampled_indices, 1)[0]
        probe = run_residency_probe(
            config=config,
            execution_position=execution_position,
            image_idx=probe_image_idx,
            image_bytes=image_bytes[probe_image_idx],
            flush_evidence=probe_flush_evidence,
        )
        append_jsonl(PROBE_FILE, probe)
        probes.append(probe)
        if probe.get("error"):
            raise RuntimeError(
                f"{config['id']} residency probe failed: {probe['error']}"
            )

    summary = summarize(records, probes, execution_order)
    write_json(SUMMARY_FILE, summary)
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = utc_now()
    manifest["progress_sha256"] = sha256_file(PROGRESS_FILE)
    manifest["residency_probes_sha256"] = sha256_file(PROBE_FILE)
    manifest["summary_sha256"] = sha256_file(SUMMARY_FILE)
    write_json(MANIFEST_FILE, manifest)
    print_summary(summary)
    print(f"\nManifest: {MANIFEST_FILE}")
    print(f"Raw records: {PROGRESS_FILE}")
    print(f"Residency probes: {PROBE_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    run_lock.close()


if __name__ == "__main__":
    main()
