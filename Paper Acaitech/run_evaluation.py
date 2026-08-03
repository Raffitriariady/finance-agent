"""
Sistem Evaluasi Pipeline Resi (VLM + LLM)
Versi 3.0 (2 Agustus 2026)
Mendukung 2 mode (--accuracy dan --speed), resumable, 6 kombinasi pipeline, 
dan meload data dari HuggingFace (CORD-v2).
"""

import os
import json
import argparse
import random
from datetime import datetime

# Pastikan `datasets` sudah di-install: pip install datasets
from datasets import load_dataset
# Pastikan `tqdm` sudah di-install: pip install tqdm
from tqdm import tqdm

from eval_config import (
    VLM_MODELS, TEXT_MODELS, HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    ACCURACY_SAMPLE_SIZE, SPEED_SAMPLE_SIZE, SPEED_REPETITIONS, SPEED_RANDOM_SEED,
    RESULTS_DIR, ACCURACY_PROGRESS_FILE, SPEED_PROGRESS_FILE
)
from eval_metrics import measure_ollama_call, compute_prf1
from eval_pipeline import (
    extract_with_vlm, structure_with_llm, parse_json_from_text,
    map_cord_ground_truth, map_model_output
)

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

def get_accuracy_completed_set(progress):
    completed = set()
    for row in progress:
        completed.add((row['image_idx'], row['vlm_model'], row['text_model']))
    return completed

def get_speed_completed_set(progress):
    completed = set()
    for row in progress:
        completed.add((row['image_idx'], row['vlm_model'], row['text_model'], row['rep']))
    return completed

def inspect_dataset():
    print(f"Membuka dataset: {HF_DATASET_NAME} (Split: {HF_DATASET_SPLIT})")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    print(f"Total baris di test split: {len(ds)}")
    
    sample = ds[0]
    print("\nStruktur 'ground_truth' (Sampel 1):")
    print("-" * 50)
    print(sample['ground_truth'])
    print("-" * 50)
    print("Contoh mapping ke field evaluasi:")
    print(json.dumps(map_cord_ground_truth(sample['ground_truth']), indent=2))
    
def run_accuracy_mode():
    print(f"Memulai Mode AKURASI ({ACCURACY_SAMPLE_SIZE} gambar)...")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    ds = ds.select(range(min(len(ds), ACCURACY_SAMPLE_SIZE)))
    
    progress = load_progress(ACCURACY_PROGRESS_FILE)
    completed = get_accuracy_completed_set(progress)
    print(f"Melanjutkan dari {len(progress)} data yang sudah selesai...\n")
    
    for vlm in VLM_MODELS:
        vlm_name = vlm['name']
        for text_model in TEXT_MODELS:
            print(f"\n▶ Pipeline: {vlm_name} + {text_model}")
            
            for idx, item in enumerate(tqdm(ds, desc="Progress Akurasi")):
                if (idx, vlm_name, text_model) in completed:
                    continue
                
                img = item['image']
                gt_mapped = map_cord_ground_truth(item['ground_truth'])
                
                try:
                    # 1. Ekstraksi VLM (temperature = 0)
                    vlm_res = extract_with_vlm(img, vlm_name, temperature=0.0)
                    raw_text = vlm_res.get('response', '')
                    
                    # 2. Strukturisasi LLM (temperature = 0)
                    llm_res = structure_with_llm(raw_text, text_model, temperature=0.0)
                    parsed_json = parse_json_from_text(llm_res.get('response', ''))
                    
                    pred_mapped = map_model_output(parsed_json)
                    
                    record = {
                        'image_idx': idx,
                        'vlm_model': vlm_name,
                        'text_model': text_model,
                        'ground_truth': gt_mapped,
                        'predicted': pred_mapped,
                        'raw_vlm_output': raw_text,
                        'raw_llm_output': llm_res.get('response', '')
                    }
                except Exception as e:
                    record = {
                        'image_idx': idx,
                        'vlm_model': vlm_name,
                        'text_model': text_model,
                        'ground_truth': gt_mapped,
                        'predicted': {},
                        'error': str(e)
                    }
                
                save_progress(ACCURACY_PROGRESS_FILE, record)
                completed.add((idx, vlm_name, text_model))

def run_speed_mode():
    print(f"Memulai Mode KECEPATAN (Subset: {SPEED_SAMPLE_SIZE} gambar, Repetisi: {SPEED_REPETITIONS}x)...")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    
    # Pilih subset acak, fix seed
    random.seed(SPEED_RANDOM_SEED)
    indices = list(range(len(ds)))
    random.shuffle(indices)
    subset_indices = indices[:min(SPEED_SAMPLE_SIZE, len(ds))]
    ds_subset = ds.select(subset_indices)
    
    progress = load_progress(SPEED_PROGRESS_FILE)
    completed = get_speed_completed_set(progress)
    print(f"Melanjutkan dari {len(progress)} repetisi yang sudah selesai...\n")
    
    for vlm in VLM_MODELS:
        vlm_name = vlm['name']
        for text_model in TEXT_MODELS:
            print(f"\n▶ Pipeline: {vlm_name} + {text_model}")
            
            # --- WARMUP RUN (3x per kombinasi model sesuai instruksi dosen) ---
            print("  🔥 [WARMUP] Melakukan 3x warmup run untuk alokasi CUDA context & VRAM cache...")
            try:
                warmup_img = ds_subset[0]['image']
                for w_idx in range(3):
                    w_vlm = extract_with_vlm(warmup_img, vlm_name, 0.1)
                    w_raw = w_vlm.get('response', '')
                    structure_with_llm(w_raw, text_model, 0.1)
                print("  ✅ [WARMUP COMPLETE] GPU & VRAM siap untuk pengukuran kecepatan.")
            except Exception as e:
                print(f"  ⚠️ [WARMUP WARNING] Warmup gagal/di-skip: {e}")
            
            for local_idx, item in enumerate(tqdm(ds_subset, desc="Progress Kecepatan")):
                global_idx = subset_indices[local_idx]
                img = item['image']
                
                for rep in range(SPEED_REPETITIONS):
                    if (global_idx, vlm_name, text_model, rep) in completed:
                        continue
                    
                    try:
                        # Ukur VLM
                        v_metrics = measure_ollama_call(extract_with_vlm, img, vlm_name, 0.1)
                        raw_text = v_metrics['raw_response'].get('response', '')
                        
                        # Ukur LLM
                        t_metrics = measure_ollama_call(structure_with_llm, raw_text, text_model, 0.1)
                        
                        record = {
                            'image_idx': global_idx,
                            'vlm_model': vlm_name,
                            'text_model': text_model,
                            'rep': rep,
                            'vision_ttft_s': v_metrics['ttft_s'],
                            'vision_tps': v_metrics['tps'],
                            'vision_vram_delta_mb': v_metrics['vram_delta_mb'],
                            'text_ttft_s': t_metrics['ttft_s'],
                            'text_tps': t_metrics['tps'],
                            'text_vram_delta_mb': t_metrics['vram_delta_mb'],
                            'total_duration_s': v_metrics['total_duration_s'] + t_metrics['total_duration_s']
                        }
                    except Exception as e:
                        record = {
                            'image_idx': global_idx,
                            'vlm_model': vlm_name,
                            'text_model': text_model,
                            'rep': rep,
                            'error': str(e)
                        }
                    
                    save_progress(SPEED_PROGRESS_FILE, record)
                    completed.add((global_idx, vlm_name, text_model, rep))

def print_reports():
    print("\n--- RINGKASAN AKURASI (Berdasarkan Data Saat Ini) ---")
    progress_acc = load_progress(ACCURACY_PROGRESS_FILE)
    if not progress_acc:
        print("Belum ada data akurasi.")
    else:
        # Kelompokkan berdasar pipeline
        pipelines = {}
        for row in progress_acc:
            if 'error' in row: continue
            pid = f"{row['vlm_model']} + {row['text_model']}"
            if pid not in pipelines:
                pipelines[pid] = []
            
            # format untuk compute_prf1
            for field in ['total_price', 'menu_items_count']:
                pipelines[pid].append({
                    "field": field,
                    "predicted": row['predicted'].get(field, ""),
                    "ground_truth": row['ground_truth'].get(field, "")
                })
        
        for pid, results in pipelines.items():
            prf1 = compute_prf1(results)
            print(f"[{pid}] F1: {prf1['f1']:.4f} | Prec: {prf1['precision']:.4f} | Rec: {prf1['recall']:.4f}")

    print("\n--- RINGKASAN KECEPATAN (Rata-rata) ---")
    progress_speed = load_progress(SPEED_PROGRESS_FILE)
    if not progress_speed:
        print("Belum ada data kecepatan.")
    else:
        pipelines_s = {}
        for row in progress_speed:
            if 'error' in row: continue
            pid = f"{row['vlm_model']} + {row['text_model']}"
            if pid not in pipelines_s:
                pipelines_s[pid] = {"ttft": [], "tps_v": [], "tps_t": [], "total_s": []}
            
            if row.get('vision_ttft_s'): pipelines_s[pid]['ttft'].append(row['vision_ttft_s'])
            if row.get('vision_tps'): pipelines_s[pid]['tps_v'].append(row['vision_tps'])
            if row.get('text_tps'): pipelines_s[pid]['tps_t'].append(row['text_tps'])
            if row.get('total_duration_s'): pipelines_s[pid]['total_s'].append(row['total_duration_s'])
            
        for pid, metrics in pipelines_s.items():
            avg_ttft = sum(metrics['ttft']) / len(metrics['ttft']) if metrics['ttft'] else 0
            avg_total = sum(metrics['total_s']) / len(metrics['total_s']) if metrics['total_s'] else 0
            print(f"[{pid}] Avg TTFT (Vision): {avg_ttft:.2f}s | Avg Total Duration: {avg_total:.2f}s")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    parser = argparse.ArgumentParser(description="Evaluasi Pipeline Resi (VLM+LLM)")
    parser.add_argument("--mode", choices=["accuracy", "speed", "inspect", "report"], required=True, 
                        help="Mode evaluasi (accuracy/speed), inspect (cek dataset), report (ringkasan)")
    args = parser.parse_args()
    
    if args.mode == "inspect":
        inspect_dataset()
    elif args.mode == "accuracy":
        run_accuracy_mode()
        print_reports()
    elif args.mode == "speed":
        run_speed_mode()
        print_reports()
    elif args.mode == "report":
        print_reports()
