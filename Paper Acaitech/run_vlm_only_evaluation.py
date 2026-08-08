# -*- coding: utf-8 -*-
"""
run_vlm_only_evaluation.py
═══════════════════════════════════════════════════════════════════════════
EVALUASI BASELINE SINGLE-STAGE (VLM-ONLY TANPA STAGE 2) UNTUK RQ3
═══════════════════════════════════════════════════════════════════════════
Script ini mengevaluasi VLM secara langsung (single-stage) pada 100 gambar 
CORD-v2 test split dengan metrik Precision/Recall/F1 yang PERSIS SAMA dengan 
evaluasi pipeline 2-tahap.

Model yang dievaluasi:
1. Qwen3-VL 4B Fine-Tuned (ratlinghitman/qwen3vl-4b-receipt-extraction-gguf)
2. Qwen3-VL 4B Base Untuned (Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M)
3. Qwen2.5-VL 7B (Generic Zero-Shot)

Hasil disimpan terpisah ke: eval_results/vlm_only_accuracy_progress.jsonl
═══════════════════════════════════════════════════════════════════════════
"""

import os
import json
import argparse
import time
from datasets import load_dataset
from tqdm import tqdm

from eval_config import (
    VLM_MODELS, HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    ACCURACY_SAMPLE_SIZE, RESULTS_DIR
)
from eval_metrics import compute_prf1
from eval_pipeline import (
    extract_with_vlm, parse_json_from_text,
    map_cord_ground_truth, map_model_output
)

VLM_ONLY_PROGRESS_FILE = f"{RESULTS_DIR}/vlm_only_accuracy_progress.jsonl"


def load_progress(file_path):
    if not os.path.exists(file_path):
        return []
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def save_progress(file_path, record):
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')


def get_completed_set(progress):
    completed = set()
    for row in progress:
        completed.add((row['image_idx'], row['vlm_model']))
    return completed


def run_vlm_only_accuracy():
    print("=" * 70)
    print(f"🚀 Memulai Evaluasi Single-Stage (VLM-Only) pada {ACCURACY_SAMPLE_SIZE} gambar...")
    print("=" * 70)
    
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    ds = ds.select(range(min(len(ds), ACCURACY_SAMPLE_SIZE)))
    
    progress = load_progress(VLM_ONLY_PROGRESS_FILE)
    completed = get_completed_set(progress)
    print(f"Melanjutkan dari {len(progress)} data yang sudah tercatat...\n")
    
    for vlm in VLM_MODELS:
        vlm_name = vlm['name']
        vlm_type = vlm.get('type', 'generic')
        print(f"\n▶ Menjalankan Single-Stage Baseline: {vlm_name} ({vlm_type})")
        
        for idx, item in enumerate(tqdm(ds, desc=f"VLM-Only: {vlm_name[:20]}")):
            if (idx, vlm_name) in completed:
                continue
            
            img = item['image']
            gt_mapped = map_cord_ground_truth(item['ground_truth'])
            
            try:
                t0 = time.time()
                # Ekstraksi VLM langsung tanpa Stage 2 LLM
                vlm_res = extract_with_vlm(img, vlm_name, temperature=0.0)
                raw_text = vlm_res.get('response', '')
                duration_s = round(time.time() - t0, 3)
                
                # Parse JSON langsung dari output VLM
                pred_mapped = parse_any_vlm_output(raw_text)
                
                record = {
                    'image_idx': idx,
                    'vlm_model': vlm_name,
                    'vlm_type': vlm_type,
                    'ground_truth': gt_mapped,
                    'predicted': pred_mapped,
                    'raw_vlm_output': raw_text,
                    'duration_s': duration_s
                }
            except Exception as e:
                record = {
                    'image_idx': idx,
                    'vlm_model': vlm_name,
                    'vlm_type': vlm_type,
                    'ground_truth': gt_mapped,
                    'predicted': {},
                    'error': str(e)
                }
            
            save_progress(VLM_ONLY_PROGRESS_FILE, record)
            completed.add((idx, vlm_name))


def find_total_price_recursive(obj):
    """Mencari nilai total/total_price/grand_total di berbagai level JSON."""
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
    """Mencari jumlah item menu dari key 'menu' atau 'items'."""
    if isinstance(obj, dict):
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


def parse_any_vlm_output(raw_text):
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != -1:
            j = json.loads(raw_text[start:end])
            tp = find_total_price_recursive(j)
            mc = find_menu_count_recursive(j)
            return {'total_price': str(tp).strip(), 'menu_items_count': str(mc)}
    except Exception:
        pass
    return {'total_price': '', 'menu_items_count': '0'}


def print_vlm_only_report():
    print("\n" + "=" * 70)
    print("📊 HASIL EVALUASI SINGLE-STAGE (VLM-ONLY) vs TWO-STAGE PIPELINE")
    print("=" * 70)
    
    progress = load_progress(VLM_ONLY_PROGRESS_FILE)
    if not progress:
        print("Belum ada data evaluasi single-stage.")
        return
    
    models = {}
    for row in progress:
        if 'error' in row:
            continue
        m_name = row['vlm_model']
        if m_name not in models:
            models[m_name] = {"total_price": [], "menu_items_count": [], "all": [], "times": []}
        
        gt = row['ground_truth']
        # Gunakan parser cerdas
        pred = parse_any_vlm_output(row.get('raw_vlm_output', ''))
        
        models[m_name]["total_price"].append({
            "field": "total_price",
            "predicted": pred.get("total_price", ""),
            "ground_truth": gt.get("total_price", "")
        })
        models[m_name]["menu_items_count"].append({
            "field": "menu_items_count",
            "predicted": pred.get("menu_items_count", "0"),
            "ground_truth": gt.get("menu_items_count", "0")
        })
        models[m_name]["all"].append({
            "field": "total_price",
            "predicted": pred.get("total_price", ""),
            "ground_truth": gt.get("total_price", "")
        })
        models[m_name]["all"].append({
            "field": "menu_items_count",
            "predicted": pred.get("menu_items_count", "0"),
            "ground_truth": gt.get("menu_items_count", "0")
        })
        
        if 'duration_s' in row:
            models[m_name]["times"].append(row['duration_s'])
            
    print(f"\n{'Model VLM (Single-Stage)':<45} | {'Overall F1':<10} | {'Total F1':<10} | {'Count F1':<10} | {'Avg Latency':<10}")
    print("-" * 95)
    
    for m_name, data in models.items():
        all_prf = compute_prf1(data["all"])
        tp_prf  = compute_prf1(data["total_price"])
        mc_prf  = compute_prf1(data["menu_items_count"])
        avg_t   = sum(data["times"]) / len(data["times"]) if data["times"] else 0.0
        
        print(f"{m_name[:45]:<45} | {all_prf['f1']:<10.4f} | {tp_prf['f1']:<10.4f} | {mc_prf['f1']:<10.4f} | {avg_t:<8.2f}s")
    
    print("\n" + "=" * 70)
    print("💡 Bandingkan angka di atas langsung dengan Two-Stage P5 (Overall F1: 0.9256, Total F1: 0.9840)!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    parser = argparse.ArgumentParser(description="Evaluasi Single-Stage VLM-Only")
    parser.add_argument("--report-only", action="store_true", help="Hanya tampilkan laporan hasil")
    args = parser.parse_args()
    
    if args.report_only:
        print_vlm_only_report()
    else:
        run_vlm_only_accuracy()
        print_vlm_only_report()
