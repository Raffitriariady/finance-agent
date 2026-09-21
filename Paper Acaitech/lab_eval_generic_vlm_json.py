# -*- coding: utf-8 -*-
"""
lab_eval_generic_vlm_json.py
════════════════════════════════════════════════════════════════════════════════
Eksperimen Revisi ICAITech: Uji Single-Stage Qwen2.5-VL 7B dengan Prompt JSON Ketat
Menjawab Kritik Reviewer 2: Menguji Generic VLM dengan target skema JSON yang sama
persis seperti model Fine-Tuned dan Base Ablation.
════════════════════════════════════════════════════════════════════════════════
"""

import os
import io
import sys
import json
import time
import re
import numpy as np
from tqdm import tqdm
from PIL import Image
import ollama
from datasets import load_dataset

from eval_config import (
    HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    ACCURACY_SAMPLE_SIZE, RESULTS_DIR
)

# ── Konfigurasi Model & Prompt ────────────────────────────────────────────────
MODEL_NAME = "qwen2.5vl"  # Nama model di Ollama Lab RIS
JSON_STRICT_PROMPT = (
    "Extract the receipt from the image into a structured JSON. "
    "Your output should contain ONLY correct JSON!"
)

OUTPUT_DIR_PINNED = os.path.join(RESULTS_DIR, "pinned_stage1")
OUTPUT_DIR_FINAL = os.path.join(RESULTS_DIR, "final_data")
RAW_OUTPUT_FILE = os.path.join(OUTPUT_DIR_PINNED, "stage1_outputs_qwen2.5vl_strict_json.jsonl")
SUMMARY_METRICS_FILE = os.path.join(OUTPUT_DIR_FINAL, "qwen2.5vl_strict_json_metrics.json")

# ── Normalisasi & Parser Kanonik ─────────────────────────────────────────────
def normalize_value(value):
    if value is None:
        return ""
    value = str(value).lower().strip()
    return re.sub(r"[.,\-\s]+", "", value)

def find_total_price_recursive(obj):
    if isinstance(obj, dict):
        for key in ["total_price", "grand_total", "total_amount", "total", "totals", "total_sales"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, (str, int, float)):
                    return str(val)
                elif isinstance(val, list) and len(val) > 0:
                    return str(val[0])
                elif isinstance(val, dict):
                    res = find_total_price_recursive(val)
                    if res: return res
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_total_price_recursive(v)
                if res: return res
    return ""

def find_menu_count_recursive(obj):
    if isinstance(obj, dict):
        if "menu_items_count" in obj and obj["menu_items_count"] not in (0, "0", None, ""):
            try:
                return int(obj["menu_items_count"])
            except Exception:
                pass
        for key in ["menu", "items", "item"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, list):
                    return len(val)
                elif isinstance(val, dict):
                    return 1
        if "total_items" in obj and str(obj["total_items"]).isdigit():
            return int(obj["total_items"])
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_menu_count_recursive(v)
                if res > 0: return res
    return 0

def extract_fields(raw_text: str) -> dict:
    if not raw_text or not isinstance(raw_text, str):
        return {"total_price": "", "menu_items_count": "0", "is_valid_json": False}
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != -1:
            j = json.loads(raw_text[start:end])
            tp = find_total_price_recursive(j)
            mc = find_menu_count_recursive(j)
            return {"total_price": str(tp).strip(), "menu_items_count": str(mc), "is_valid_json": True}
    except Exception:
        pass
    return {"total_price": "", "menu_items_count": "0", "is_valid_json": False}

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

def map_cord_ground_truth(item) -> dict:
    gt_parse = item.get("ground_truth", {})
    if isinstance(gt_parse, str):
        try:
            gt_parse = json.loads(gt_parse).get("gt_parse", {})
        except Exception:
            gt_parse = {}
    elif isinstance(gt_parse, dict) and "gt_parse" in gt_parse:
        gt_parse = gt_parse["gt_parse"]

    # total_price
    total_price = ""
    if "total" in gt_parse and isinstance(gt_parse["total"], dict):
        total_price = str(gt_parse["total"].get("total_price") or "")

    # menu_items_count
    menu = gt_parse.get("menu", [])
    menu_count = len(menu) if isinstance(menu, list) else (1 if menu else 0)

    return {
        "total_price": total_price,
        "menu_items_count": str(menu_count)
    }

# ── Main Runner ──────────────────────────────────────────────────────────────
def main():
    print("=" * 80)
    print("🚀 [ICAITECH REVISION] Evaluasi Qwen2.5-VL 7B dengan Prompt JSON Ketat")
    print("=" * 80)
    print(f"Model        : {MODEL_NAME}")
    print(f"Prompt       : \"{JSON_STRICT_PROMPT}\"")
    print(f"Sample Size  : {ACCURACY_SAMPLE_SIZE} gambar (CORD-v2 test split)")
    print(f"Target Output: {RAW_OUTPUT_FILE}")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR_PINNED, exist_ok=True)
    os.makedirs(OUTPUT_DIR_FINAL, exist_ok=True)

    # 1. Load Dataset
    print("\n📂 Memuat CORD-v2 test dataset...")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    total_images = min(len(ds), ACCURACY_SAMPLE_SIZE)
    ds = ds.select(range(total_images))

    # 2. Checkpointing
    completed_indices = set()
    existing_records = []
    if os.path.exists(RAW_OUTPUT_FILE):
        with open(RAW_OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing_records.append(r)
                    completed_indices.add(r["image_idx"])
        print(f"ℹ️ Ditemukan checkpoint: {len(completed_indices)}/{total_images} gambar sudah selesai.")

    # 3. Jalankan Inferensi
    print("\n⚡ Menjalankan inferensi VLM...")
    with open(RAW_OUTPUT_FILE, "a", encoding="utf-8") as f_out:
        for idx in tqdm(range(total_images), desc="Inference Qwen2.5-VL JSON"):
            if idx in completed_indices:
                continue

            item = ds[idx]
            img = item["image"]
            gt = map_cord_ground_truth(item)
            img_bytes = image_to_bytes(img)

            t_start = time.time()
            try:
                response = ollama.generate(
                    model=MODEL_NAME,
                    prompt=JSON_STRICT_PROMPT,
                    images=[img_bytes],
                    options={
                        "temperature": 0.0,
                        "num_predict": 1024,
                        "num_ctx": 4096
                    }
                )
                raw_vlm_output = response.get("response", "")
                err = None
            except Exception as e:
                raw_vlm_output = ""
                err = str(e)
            t_end = time.time()

            record = {
                "image_idx": idx,
                "vlm_model": MODEL_NAME,
                "vlm_type": "generic_strict_json",
                "prompt_used": JSON_STRICT_PROMPT,
                "ground_truth": gt,
                "raw_vlm_output": raw_vlm_output,
                "duration_s": round(t_end - t_start, 3),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "error": err
            }
            f_out.write(json.dumps(record) + "\n")
            f_out.flush()
            existing_records.append(record)

    # 4. Hitung Metrik & Bootstrap CI
    print("\n📊 Menghitung Precision, Recall, F1, dan 95% Bootstrap CI...")
    eval_samples = []
    valid_json_count = 0
    durations = []

    for r in existing_records:
        if r.get("error"):
            continue
        parsed = extract_fields(r["raw_vlm_output"])
        if parsed.get("is_valid_json"):
            valid_json_count += 1
        gt = r["ground_truth"]
        eval_samples.append((parsed, gt))
        if "duration_s" in r:
            durations.append(r["duration_s"])

    def calc_metrics(data_subset):
        tp, fp, fn = 0, 0, 0
        tp_price, fp_price, fn_price = 0, 0, 0
        tp_count, fp_count, fn_count = 0, 0, 0

        for p, g in data_subset:
            # Overall fields
            for fld in ["total_price", "menu_items_count"]:
                pv = normalize_value(p.get(fld))
                gv = normalize_value(g.get(fld))
                if gv == "": continue
                if pv == "": fn += 1
                elif pv == gv: tp += 1
                else: fp += 1

            # total_price
            pv_t = normalize_value(p.get("total_price"))
            gv_t = normalize_value(g.get("total_price"))
            if gv_t != "":
                if pv_t == "": fn_price += 1
                elif pv_t == gv_t: tp_price += 1
                else: fp_price += 1

            # menu_items_count
            pv_m = normalize_value(p.get("menu_items_count"))
            gv_m = normalize_value(g.get("menu_items_count"))
            if gv_m != "":
                if pv_m == "": fn_count += 1
                elif pv_m == gv_m: tp_count += 1
                else: fp_count += 1

        p_all = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_all = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_all = 2 * p_all * r_all / (p_all + r_all) if (p_all + r_all) > 0 else 0.0

        p_t = tp_price / (tp_price + fp_price) if (tp_price + fp_price) > 0 else 0.0
        r_t = tp_price / (tp_price + fn_price) if (tp_price + fn_price) > 0 else 0.0
        f1_t = 2 * p_t * r_t / (p_t + r_t) if (p_t + r_t) > 0 else 0.0

        p_m = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
        r_m = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0
        f1_m = 2 * p_m * r_m / (p_m + r_m) if (p_m + r_m) > 0 else 0.0

        return {
            "overall": {"p": p_all, "r": r_all, "f1": f1_all},
            "total_price": {"p": p_t, "r": r_t, "f1": f1_t},
            "menu_items_count": {"p": p_m, "r": r_m, "f1": f1_m}
        }

    base_results = calc_metrics(eval_samples)

    # Bootstrap 95% CI
    np.random.seed(42)
    n = len(eval_samples)
    boot_overall_f1 = []
    boot_tp_f1 = []
    boot_mc_f1 = []

    for _ in range(1000):
        boot_idx = np.random.choice(n, n, replace=True)
        boot_subset = [eval_samples[i] for i in boot_idx]
        b_res = calc_metrics(boot_subset)
        boot_overall_f1.append(b_res["overall"]["f1"])
        boot_tp_f1.append(b_res["total_price"]["f1"])
        boot_mc_f1.append(b_res["menu_items_count"]["f1"])

    ci_overall = np.percentile(boot_overall_f1, [2.5, 97.5])
    ci_tp = np.percentile(boot_tp_f1, [2.5, 97.5])
    ci_mc = np.percentile(boot_mc_f1, [2.5, 97.5])

    avg_lat = sum(durations) / len(durations) if durations else 0.0
    valid_json_rate = (valid_json_count / len(eval_samples)) * 100 if eval_samples else 0.0

    final_payload = {
        "model": MODEL_NAME,
        "prompt": JSON_STRICT_PROMPT,
        "n_samples": len(eval_samples),
        "valid_json_rate_pct": round(valid_json_rate, 2),
        "overall_f1": round(base_results["overall"]["f1"], 4),
        "overall_ci95": [round(ci_overall[0], 4), round(ci_overall[1], 4)],
        "precision": round(base_results["overall"]["p"], 4),
        "recall": round(base_results["overall"]["r"], 4),
        "total_price_f1": round(base_results["total_price"]["f1"], 4),
        "total_price_ci95": [round(ci_tp[0], 4), round(ci_tp[1], 4)],
        "menu_items_count_f1": round(base_results["menu_items_count"]["f1"], 4),
        "menu_items_count_ci95": [round(ci_mc[0], 4), round(ci_mc[1], 4)],
        "avg_latency_s": round(avg_lat, 2)
    }

    with open(SUMMARY_METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    # 5. Tampilkan Tabel Rekapitulasi
    print("\n" + "=" * 95)
    print("🎯 HASIL RESMI: EVALUASI FAIRNESS GENERIC VLM (QWEN2.5-VL 7B)")
    print("=" * 95)
    print(f"Valid JSON Compliance : {valid_json_count}/{len(eval_samples)} ({valid_json_rate:.1f}%)")
    print(f"Overall F1 Score      : {final_payload['overall_f1']:.4f} [95% CI: {final_payload['overall_ci95'][0]:.4f}, {final_payload['overall_ci95'][1]:.4f}]")
    print(f"Overall Precision     : {final_payload['precision']:.4f}")
    print(f"Overall Recall        : {final_payload['recall']:.4f}")
    print(f"total_price F1        : {final_payload['total_price_f1']:.4f} [95% CI: {final_payload['total_price_ci95'][0]:.4f}, {final_payload['total_price_ci95'][1]:.4f}]")
    print(f"menu_items_count F1   : {final_payload['menu_items_count_f1']:.4f} [95% CI: {final_payload['menu_items_count_ci95'][0]:.4f}, {final_payload['menu_items_count_ci95'][1]:.4f}]")
    print(f"Average Latency       : {final_payload['avg_latency_s']} detik per gambar")
    print("=" * 95)
    print(f"✅ Data tersimpan di:\n   1. {RAW_OUTPUT_FILE}\n   2. {SUMMARY_METRICS_FILE}\n")

if __name__ == "__main__":
    main()
