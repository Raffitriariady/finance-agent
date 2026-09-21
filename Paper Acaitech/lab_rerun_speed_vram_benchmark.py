# -*- coding: utf-8 -*-
"""
lab_rerun_speed_vram_benchmark.py
════════════════════════════════════════════════════════════════════════════════
Eksperimen Revisi ICAITech: Re-run Latensi & VRAM Benchmark (9 Pipeline)
Menjawab Reviewer 1, 2, dan 3:
1. Mengukur penggunaan VRAM puncak (VRAM Peak MB/GB) riil via nvidia-smi.
2. Memisahkan pengukuran Cold-Start Latency vs Warm-Start Latency.
3. Melakukan pembersihan VRAM (VRAM Flush / model unload) antar-pipeline untuk
   menghilangkan artefak warm VRAM residency (seperti P9 0.01s).
4. Menghitung rata-rata, standar deviasi, median, dan p95 latensi.
════════════════════════════════════════════════════════════════════════════════
"""

import os
import io
import sys
import json
import time
import random
import threading
import subprocess
import numpy as np
from tqdm import tqdm
from PIL import Image
import ollama
from datasets import load_dataset

from eval_config import (
    VLM_MODELS, TEXT_MODELS, HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    SPEED_SAMPLE_SIZE, SPEED_REPETITIONS, SPEED_RANDOM_SEED, RESULTS_DIR
)

RAW_SPEED_FILE = os.path.join(RESULTS_DIR, "speed_benchmark_vram_rerun.jsonl")
FINAL_TABLE3_FILE = os.path.join(RESULTS_DIR, "final_data", "table3_speed_vram_rerun.json")

# ── 9 Konfigurasi Pipeline Resmi ─────────────────────────────────────────────
PIPELINES = [
    {"id": "P1", "vlm": "qwen2.5vl", "text": "qwen2.5:14b", "category": "generic"},
    {"id": "P2", "vlm": "qwen2.5vl", "text": "gemma4:e4b", "category": "generic"},
    {"id": "P3", "vlm": "qwen2.5vl", "text": "llama3.1:8b", "category": "generic"},
    {"id": "P4", "vlm": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf", "text": "qwen2.5:14b", "category": "finetuned"},
    {"id": "P5", "vlm": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf", "text": "gemma4:e4b", "category": "finetuned"},
    {"id": "P6", "vlm": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf", "text": "llama3.1:8b", "category": "finetuned"},
    {"id": "P7", "vlm": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M", "text": "qwen2.5:14b", "category": "base_ablation"},
    {"id": "P8", "vlm": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M", "text": "gemma4:e4b", "category": "base_ablation"},
    {"id": "P9", "vlm": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M", "text": "llama3.1:8b", "category": "base_ablation"},
]

PROMPTS = {
    "vlm_strict": "Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!",
    "vlm_generic": (
        "Extract all the text and information from this receipt image accurately. "
        "Pay special attention to the names of the items purchased, the quantities, "
        "the individual prices, the merchant name, the date, and the total/grand total amount."
    ),
    "text_struct": (
        "You are an assistant that parses receipt data into strict JSON.\n"
        "Given the raw text extracted from a receipt below, parse it into JSON with these exact keys:\n"
        '- "total_price": number or string, the grand total amount paid.\n'
        '- "menu_items_count": integer, the number of distinct items/menus bought.\n'
        "If a field is not found, set it to null.\n"
        "Return ONLY valid raw JSON without markdown code blocks, explanations, or extra text.\n\n"
        "Raw Receipt Text:\n{raw_text}"
    )
}

# ── VRAM Monitoring & Flush Utilities ─────────────────────────────────────────
def get_vram_usage_mb() -> int:
    """Ambil memori VRAM GPU yang sedang terpakai saat ini (MB)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        return int(res.stdout.strip().split("\n")[0])
    except Exception:
        return 0

class VRAMTracker:
    """Thread pemantau VRAM untuk mencatat puncak penggunaan VRAM (peak MB)."""
    def __init__(self, interval_s=0.1):
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.peak_mb = 0
        self.samples = []
        self.thread = None

    def start(self):
        self.stop_event.clear()
        self.peak_mb = get_vram_usage_mb()
        self.samples = [self.peak_mb]
        self.thread = threading.Thread(target=self._monitor)
        self.thread.daemon = True
        self.thread.thread_running = True
        self.thread.start()

    def _monitor(self):
        while not self.stop_event.is_set():
            v = get_vram_usage_mb()
            if v > self.peak_mb:
                self.peak_mb = v
            self.samples.append(v)
            time.sleep(self.interval_s)

    def stop(self) -> int:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1.0)
        final_v = get_vram_usage_mb()
        if final_v > self.peak_mb:
            self.peak_mb = final_v
        return self.peak_mb

def flush_vram():
    """
    Membersihkan memori VRAM:
    1. Unload model aktif di Ollama dengan mengirim stop/keep_alive=0.
    2. Menunggu hingga pemakaian VRAM stabil di kondisi idle.
    """
    try:
        # Coba panggil ollama stop untuk model yang berjalan
        res = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        lines = res.stdout.strip().split("\n")
        if len(lines) > 1:
            for line in lines[1:]:
                parts = line.split()
                if parts:
                    m_name = parts[0]
                    subprocess.run(["ollama", "stop", m_name], capture_output=True, timeout=5)
    except Exception:
        pass

    # Jeda singkat agar driver melepaskan buffer VRAM
    time.sleep(2.0)

def image_to_bytes(pil_image) -> bytes:
    buffer = io.BytesIO()
    if pil_image.mode in ("RGBA", "P"):
        pil_image = pil_image.convert("RGB")
    max_size = 1200
    w, h = pil_image.size
    if w > max_size or h > max_size:
        if w > h:
            new_w = max_size
            new_h = int(h * (max_size / w))
        else:
            new_h = max_size
            new_w = int(w * (max_size / h))
        pil_image = pil_image.resize((new_w, new_h))
    pil_image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()

# ── Main Benchmark Function ──────────────────────────────────────────────────
def main():
    print("=" * 85)
    print("⚡ [ICAITECH REVISION] Speed & VRAM Benchmark Re-run (9 Pipelines)")
    print("=" * 85)
    print(f"Sample Size : {SPEED_SAMPLE_SIZE} gambar (seed = {SPEED_RANDOM_SEED})")
    print(f"Repetitions : {SPEED_REPETITIONS} kali (Run 1 = Cold, Run 2-3 = Warm)")
    print(f"VRAM Flush  : Aktif (Membersihkan residu antar-pipeline)")
    print("=" * 85)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "final_data"), exist_ok=True)

    # 1. Load Dataset & Sample
    print("\n📂 Memuat subset gambar untuk pengujian kecepatan...")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    random.seed(SPEED_RANDOM_SEED)
    total_ds = len(ds)
    sampled_indices = random.sample(range(total_ds), min(SPEED_SAMPLE_SIZE, total_ds))
    sampled_images = [(idx, ds[idx]["image"]) for idx in sampled_images if idx < total_ds] if False else [(idx, ds[idx]["image"]) for idx in sampled_indices]

    # Pre-convert gambar ke bytes
    print("🖼️ Melakukan pre-processing citra...")
    image_bytes_map = {}
    for idx, img in sampled_images:
        image_bytes_map[idx] = image_to_bytes(img)

    # 2. Checkpointing
    completed_pipeline_ids = set()
    raw_records = []
    if os.path.exists(RAW_SPEED_FILE):
        with open(RAW_SPEED_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    raw_records.append(r)
        
        from collections import Counter
        counts = Counter(r["pipeline_id"] for r in raw_records)
        expected_per_pipe = len(sampled_images) * SPEED_REPETITIONS
        for pid, c in counts.items():
            if c >= expected_per_pipe:
                completed_pipeline_ids.add(pid)
        print(f"ℹ️ Checkpoint: Pipeline yang sudah selesai penuh: {completed_pipeline_ids}")

    # 3. Jalankan Pengujian per Pipeline
    # Untuk menghilangkan efek urutan sekuensial tetap, kita bisa iterasi pipelines
    summary_results = []

    for pipe in PIPELINES:
        pid = pipe["id"]
        vlm_model = pipe["vlm"]
        text_model = pipe["text"]
        cat = pipe["category"]

        if pid in completed_pipeline_ids:
            print(f"\n⏩ [SKIP] Pipeline {pid} ({vlm_model} + {text_model}) sudah selesai.")
            continue

        print(f"\n" + "─" * 80)
        print(f"▶ Menjalankan Pipeline {pid}: [{vlm_model}] + [{text_model}]")
        print("─" * 80)

        # Lakukan pembersihan VRAM sebelum pipeline baru
        print("🧹 Membersihkan VRAM (VRAM Flush)...")
        flush_vram()
        idle_vram_mb = get_vram_usage_mb()
        print(f"   VRAM Baseline (Idle): {idle_vram_mb} MB ({idle_vram_mb/1024:.2f} GB)")

        # Tracker VRAM untuk seluruh pipeline ini
        vram_tracker = VRAMTracker(interval_s=0.05)
        vram_tracker.start()

        vlm_prompt = PROMPTS["vlm_generic"] if cat == "generic" else PROMPTS["vlm_strict"]
        pipe_records = []

        for rep in range(1, SPEED_REPETITIONS + 1):
            is_cold = (rep == 1)
            desc_str = f"Rep {rep}/{SPEED_REPETITIONS} ({'Cold' if is_cold else 'Warm'})"

            for img_idx, _ in tqdm(sampled_images, desc=f"{pid} {desc_str}"):
                img_bytes = image_bytes_map[img_idx]

                # --- STAGE 1: VLM ---
                t_vlm_start = time.time()
                resp_vlm = ollama.generate(
                    model=vlm_model,
                    prompt=vlm_prompt,
                    images=[img_bytes],
                    options={"temperature": 0.0, "num_predict": 1024, "num_ctx": 4096}
                )
                t_vlm_end = time.time()
                vlm_dur = t_vlm_end - t_vlm_start
                vlm_out = resp_vlm.get("response", "")

                vlm_eval_count = resp_vlm.get("eval_count") or 0
                vlm_eval_dur_ns = resp_vlm.get("eval_duration") or 0
                vlm_prompt_dur_ns = resp_vlm.get("prompt_eval_duration") or 0

                vlm_tps = (vlm_eval_count / (vlm_eval_dur_ns / 1e9)) if (vlm_eval_count and vlm_eval_dur_ns) else 0.0
                vlm_ttft = (vlm_prompt_dur_ns / 1e9) if vlm_prompt_dur_ns else 0.0

                # --- STAGE 2: TEXT LLM ---
                stage2_prompt = PROMPTS["text_struct"].format(raw_text=vlm_out)
                t_text_start = time.time()
                resp_text = ollama.generate(
                    model=text_model,
                    prompt=stage2_prompt,
                    options={"temperature": 0.0, "num_predict": 512, "num_ctx": 4096}
                )
                t_text_end = time.time()
                text_dur = t_text_end - t_text_start

                text_eval_count = resp_text.get("eval_count") or 0
                text_eval_dur_ns = resp_text.get("eval_duration") or 0
                text_tps = (text_eval_count / (text_eval_dur_ns / 1e9)) if (text_eval_count and text_eval_dur_ns) else 0.0

                total_dur = vlm_dur + text_dur

                record = {
                    "pipeline_id": pid,
                    "repetition": rep,
                    "is_cold_start": is_cold,
                    "image_idx": img_idx,
                    "vlm_model": vlm_model,
                    "text_model": text_model,
                    "vision_ttft_s": round(vlm_ttft, 3),
                    "vision_tps": round(vlm_tps, 2),
                    "text_tps": round(text_tps, 2),
                    "vlm_duration_s": round(vlm_dur, 3),
                    "text_duration_s": round(text_dur, 3),
                    "total_latency_s": round(total_dur, 3),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                }

                pipe_records.append(record)
                raw_records.append(record)

                with open(RAW_SPEED_FILE, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(record) + "\n")

        peak_mb = vram_tracker.stop()
        print(f"   VRAM Peak Tercatat : {peak_mb} MB ({peak_mb/1024:.2f} GB)")
        print(f"   Delta Penggunaan   : {peak_mb - idle_vram_mb} MB ({(peak_mb - idle_vram_mb)/1024:.2f} GB)")

    # 4. Agregasi Hasil Menjadi Tabel III Lengkap
    print("\n" + "=" * 95)
    print("📊 MENGOMPILASI TABEL III: SPEED & VRAM BENCHMARK RESMI")
    print("=" * 95)

    final_table3 = []
    # Kelompokkan raw_records per pipeline
    records_by_pipe = {}
    for r in raw_records:
        records_by_pipe.setdefault(r["pipeline_id"], []).append(r)

    for pipe in PIPELINES:
        pid = pipe["id"]
        recs = records_by_pipe.get(pid, [])
        if not recs:
            continue

        cold_recs = [r for r in recs if r["is_cold_start"]]
        warm_recs = [r for r in recs if not r["is_cold_start"]]

        cold_latencies = [r["total_latency_s"] for r in cold_recs]
        warm_latencies = [r["total_latency_s"] for r in warm_recs]
        all_latencies = [r["total_latency_s"] for r in recs]

        vision_ttfts = [r["vision_ttft_s"] for r in recs if r["vision_ttft_s"] > 0]
        vision_tpss = [r["vision_tps"] for r in recs if r["vision_tps"] > 0]
        text_tpss = [r["text_tps"] for r in recs if r["text_tps"] > 0]

        mean_cold = np.mean(cold_latencies) if cold_latencies else 0.0
        mean_warm = np.mean(warm_latencies) if warm_latencies else 0.0
        std_warm = np.std(warm_latencies) if warm_latencies else 0.0
        mean_total = np.mean(all_latencies) if all_latencies else 0.0
        median_total = np.median(all_latencies) if all_latencies else 0.0
        p95_total = np.percentile(all_latencies, 95) if all_latencies else 0.0

        mean_ttft = np.mean(vision_ttfts) if vision_ttfts else 0.0
        mean_vtps = np.mean(vision_tpss) if vision_tpss else 0.0
        mean_ttps = np.mean(text_tpss) if text_tpss else 0.0

        row_data = {
            "pipeline_id": pid,
            "vlm": pipe["vlm"],
            "text_llm": pipe["text"],
            "category": pipe["category"],
            "vision_ttft_s": round(mean_ttft, 2),
            "vision_tps": round(mean_vtps, 1),
            "text_tps": round(mean_ttps, 1),
            "cold_latency_s": round(mean_cold, 2),
            "warm_latency_mean_s": round(mean_warm, 2),
            "warm_latency_std_s": round(std_warm, 2),
            "total_mean_latency_s": round(mean_total, 2),
            "median_latency_s": round(median_total, 2),
            "p95_latency_s": round(p95_total, 2)
        }
        final_table3.append(row_data)

    with open(FINAL_TABLE3_FILE, "w", encoding="utf-8") as f:
        json.dump(final_table3, f, indent=2)

    # Cetak Tabel Markdown Resmi
    print(f"{'PID':<4} | {'Pipeline':<35} | {'TTFT(s)':<8} | {'V-TPS':<6} | {'T-TPS':<6} | {'Cold(s)':<8} | {'Warm Mean±Std(s)':<18} | {'Total(s)':<8}")
    print("─" * 110)
    for r in final_table3:
        pipe_desc = f"{r['vlm'].split('/')[-1][:15]} + {r['text_llm']}"
        warm_str = f"{r['warm_latency_mean_s']} ± {r['warm_latency_std_s']}"
        print(f"{r['pipeline_id']:<4} | {pipe_desc:<35} | {r['vision_ttft_s']:<8} | {r['vision_tps']:<6} | {r['text_tps']:<6} | {r['cold_latency_s']:<8} | {warm_str:<18} | {r['total_mean_latency_s']:<8}")

    print("\n✅ Hasil lengkap tersimpan di:")
    print(f"   1. {RAW_SPEED_FILE}")
    print(f"   2. {FINAL_TABLE3_FILE}\n")

if __name__ == "__main__":
    main()
