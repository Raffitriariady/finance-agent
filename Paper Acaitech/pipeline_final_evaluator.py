# -*- coding: utf-8 -*-
"""
pipeline_final_evaluator.py
═══════════════════════════════════════════════════════════════════════════════
SISTEM EVALUASI FINAL TERSTANDARISASI & PINNED-OUTPUT (WORK ORDER 9 AGUSTUS 2026)
═══════════════════════════════════════════════════════════════════════════════
Memenuhi seluruh prinsip validitas metodologis:
- P1. Pinned Outputs (Stage 1 di-generate 1x, disimpan, dan dipakai bersama oleh Single-Stage & Two-Stage)
- P2. Fungsi ekstraksi kanonik tunggal (extract_fields) untuk semua jalur
- P3. Ground truth & normalisasi bersama
- P4. Provenance lengkap (model tag, digest, prompt, seed, timestamp)
- P5. Laporan terstruktur lengkap sesuai Section 5 Work Order
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import json
import time
import argparse
from datetime import datetime

from datasets import load_dataset
from tqdm import tqdm

from eval_config import (
    VLM_MODELS, TEXT_MODELS, HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    ACCURACY_SAMPLE_SIZE, RESULTS_DIR
)
from eval_metrics import compute_prf1, normalize_value
from eval_pipeline import extract_with_vlm, structure_with_llm, map_cord_ground_truth

# Direktori output pinned
PINNED_DIR = os.path.join(RESULTS_DIR, "pinned_stage1")
FINAL_RESULTS_DIR = os.path.join(RESULTS_DIR, "final_data")

# ── PROMPT STANDAR KANONIK (PHASE 1) ─────────────────────────────────────────
PROMPTS = {
    "json_strict": (
        "Extract the receipt from the image into a structured JSON. "
        "Your output should contain ONLY correct JSON!"
    ),
    "descriptive": (
        "Extract all the text and information from this receipt image accurately. "
        "Pay special attention to the names of the items purchased, the quantities, "
        "the individual prices, the merchant name, the date, and the total/grand total amount."
    )
}

def get_vlm_canonical_prompt(vlm_model_name: str) -> str:
    """
    Standardisasi:
    - VLM FT & VLM Base: WAJIB prompt JSON ketat yang sama (RQ1 syarat validitas).
    - VLM Generic: Prompt deskriptif raw text (karena generic zero-shot OCR).
    """
    from eval_pipeline import _get_vlm_type
    vlm_type = _get_vlm_type(vlm_model_name)
    if vlm_type in ("finetuned", "base_ablation"):
        return PROMPTS["json_strict"]
    return PROMPTS["descriptive"]


# ── FUNGSI KANONIK EKSTRAKSI FIELD (P2) ───────────────────────────────────────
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
    """Mencari jumlah item menu dari key 'menu', 'items', 'item', atau 'menu_items_count'."""
    if isinstance(obj, dict):
        # 1. Cek jika model Stage 2 langsung memberikan menu_items_count
        if "menu_items_count" in obj and obj["menu_items_count"] not in (0, "0", None, ""):
            try:
                return int(obj["menu_items_count"])
            except Exception:
                pass
        # 2. Cek key daftar menu/items
        for key in ["menu", "items", "item"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, list):
                    return len(val)
                elif isinstance(val, dict):
                    return 1
        # 3. Cek total_items eksplisit
        if "total_items" in obj and str(obj["total_items"]).isdigit():
            return int(obj["total_items"])
        # 4. Rekursif
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_menu_count_recursive(v)
                if res > 0: return res
    return 0

def extract_fields(raw_text: str) -> dict:
    """
    Fungsi kanonik tunggal (P2):
    Mengekstrak total_price dan menu_items_count dari teks output model (Stage 1 maupun Stage 2).
    """
    if not raw_text or not isinstance(raw_text, str):
        return {"total_price": "", "menu_items_count": "0"}
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != -1:
            j = json.loads(raw_text[start:end])
            tp = find_total_price_recursive(j)
            mc = find_menu_count_recursive(j)
            return {"total_price": str(tp).strip(), "menu_items_count": str(mc)}
    except Exception:
        pass
    return {"total_price": "", "menu_items_count": "0"}


# ── PHASE 0: PROMPT AUDIT REPORT ─────────────────────────────────────────────
def generate_prompt_audit_json():
    audit = {}
    for v in VLM_MODELS:
        name = v["name"]
        v_type = v.get("type", "generic")
        canonical_p = get_vlm_canonical_prompt(name)
        audit[name] = {
            "type": v_type,
            "two_stage_canonical_prompt": canonical_p,
            "single_stage_canonical_prompt": canonical_p,
            "identical": True,
            "prompt_type": "json_strict" if v_type in ("finetuned", "base_ablation") else "descriptive"
        }
    
    os.makedirs(FINAL_RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(FINAL_RESULTS_DIR, "5_1_prompt_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"✅ [PHASE 0] Prompt Audit tersimpan di: {out_path}")
    return audit


# ── PHASE 2: DETERMINISM PROBE ───────────────────────────────────────────────
def run_determinism_probe(num_images=10, runs_per_image=5):
    """
    Menguji stabilitas determinisme VLM pada 10 gambar tetap x 5 run (temp=0.0).
    """
    print("\n" + "=" * 75)
    print(f"🔬 [PHASE 2] Menjalankan Determinism Probe ({num_images} gambar × {runs_per_image} repetisi)...")
    print("=" * 75)
    
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    ds = ds.select(range(min(len(ds), num_images)))
    
    probe_results = {}
    
    for v in VLM_MODELS:
        v_name = v["name"]
        print(f"\n▶ Testing VLM: {v_name}")
        
        json_valid_count = 0
        total_runs = num_images * runs_per_image
        field_stable_images = 0
        example_divergences = []
        
        for idx, item in enumerate(tqdm(ds, desc=f"Probe {v_name[:20]}")):
            img = item['image']
            image_runs = []
            
            for r in range(runs_per_image):
                try:
                    res = extract_with_vlm(img, v_name, temperature=0.0)
                    raw_out = res.get('response', '')
                except Exception as e:
                    raw_out = f"ERROR: {e}"
                
                is_json = False
                try:
                    s = raw_out.find('{')
                    e = raw_out.rfind('}') + 1
                    if s != -1 and e != -1:
                        json.loads(raw_out[s:e])
                        is_json = True
                except Exception:
                    is_json = False
                
                if is_json:
                    json_valid_count += 1
                
                fields = extract_fields(raw_out)
                image_runs.append({
                    "rep": r,
                    "is_json": is_json,
                    "fields": fields,
                    "raw_preview": raw_out[:150]
                })
            
            # Cek apakah 5 run menghasilkan field yang identik
            first_fields = image_runs[0]["fields"]
            stable = all(ir["fields"] == first_fields for ir in image_runs)
            if stable:
                field_stable_images += 1
            else:
                # Simpan contoh divergensi
                if len(example_divergences) < 3:
                    example_divergences.append({
                        "image_id": idx,
                        "runs": image_runs
                    })
                    
        probe_results[v_name] = {
            "runs_per_image": runs_per_image,
            "images": num_images,
            "total_runs": total_runs,
            "json_format_rate": f"{json_valid_count}/{total_runs} ({(json_valid_count/total_runs)*100:.1f}%)",
            "field_stability_rate": f"{field_stable_images}/{num_images} ({(field_stable_images/num_images)*100:.1f}%)",
            "example_divergences": example_divergences
        }
        
    out_path = os.path.join(FINAL_RESULTS_DIR, "5_2_determinism_probe.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(probe_results, f, indent=2)
    print(f"\n✅ [PHASE 2] Hasil Determinism Probe tersimpan di: {out_path}")
    return probe_results


# ── PHASE 3: PINNED STAGE-1 GENERATION ───────────────────────────────────────
def generate_pinned_stage1():
    """
    P1: Menjalankan Stage 1 VLM SEKALI untuk 100 gambar, menyimpan raw output ke disk.
    """
    os.makedirs(PINNED_DIR, exist_ok=True)
    print("\n" + "=" * 75)
    print(f"📌 [PHASE 3.1] Generating & Pinning Stage 1 Outputs ({ACCURACY_SAMPLE_SIZE} gambar)...")
    print("=" * 75)
    
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    ds = ds.select(range(min(len(ds), ACCURACY_SAMPLE_SIZE)))
    
    for v in VLM_MODELS:
        v_name = v["name"]
        safe_name = v_name.replace("/", "_").replace(":", "_")
        out_file = os.path.join(PINNED_DIR, f"stage1_outputs_{safe_name}.jsonl")
        
        # Cek data yang sudah selesai (resumable)
        completed = set()
        if os.path.exists(out_file):
            with open(out_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        completed.add(r["image_idx"])
                        
        print(f"\n▶ Pinning Stage 1: {v_name} (Sudah ada: {len(completed)}/{len(ds)})")
        
        with open(out_file, "a", encoding="utf-8") as f_out:
            for idx, item in enumerate(tqdm(ds, desc=f"Pinning {safe_name[:20]}")):
                if idx in completed:
                    continue
                
                img = item['image']
                gt_mapped = map_cord_ground_truth(item['ground_truth'])
                prompt_used = get_vlm_canonical_prompt(v_name)
                
                t0 = time.time()
                try:
                    res = extract_with_vlm(img, v_name, temperature=0.0)
                    raw_out = res.get('response', '')
                    err = None
                except Exception as e:
                    raw_out = ""
                    err = str(e)
                dur = round(time.time() - t0, 3)
                
                record = {
                    "image_idx": idx,
                    "vlm_model": v_name,
                    "vlm_type": v.get("type", "generic"),
                    "prompt_used": prompt_used,
                    "ground_truth": gt_mapped,
                    "raw_vlm_output": raw_out,
                    "duration_s": dur,
                    "timestamp": datetime.utcnow().isoformat(),
                    "error": err
                }
                f_out.write(json.dumps(record) + "\n")
                f_out.flush()
                
    print(f"✅ [PHASE 3.1] Semua Stage 1 output berhasil di-pin di: {PINNED_DIR}")


# ── PHASE 3: EVALUATION FROM PINNED STAGE 1 ──────────────────────────────────
def evaluate_pinned_pipelines():
    """
    Mengevaluasi Single-Stage dan Two-Stage HANYA dari file Pinned Stage 1 yang sama.
    """
    print("\n" + "=" * 75)
    print("🚀 [PHASE 3.2] Mengevaluasi Single-Stage & Two-Stage dari Pinned Outputs...")
    print("=" * 75)
    
    os.makedirs(FINAL_RESULTS_DIR, exist_ok=True)
    
    # ── 1. EVALUASI SINGLE-STAGE DARI PINNED OUTPUT ──────────────────────────
    single_stage_results = []
    
    for v in VLM_MODELS:
        v_name = v["name"]
        safe_name = v_name.replace("/", "_").replace(":", "_")
        pinned_file = os.path.join(PINNED_DIR, f"stage1_outputs_{safe_name}.jsonl")
        
        if not os.path.exists(pinned_file):
            print(f"⚠️ File pinned {pinned_file} belum ada! Jalankan pinning dulu.")
            continue
            
        records = []
        with open(pinned_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
                    
        total_price_eval = []
        menu_count_eval = []
        all_eval = []
        durations = []
        
        for r in records:
            if r.get("error"):
                continue
            gt = r["ground_truth"]
            # Gunakan fungsi kanonik extract_fields pada raw_vlm_output
            pred = extract_fields(r["raw_vlm_output"])
            
            total_price_eval.append({"field": "total_price", "predicted": pred["total_price"], "ground_truth": gt["total_price"]})
            menu_count_eval.append({"field": "menu_items_count", "predicted": pred["menu_items_count"], "ground_truth": gt["menu_items_count"]})
            all_eval.append({"field": "total_price", "predicted": pred["total_price"], "ground_truth": gt["total_price"]})
            all_eval.append({"field": "menu_items_count", "predicted": pred["menu_items_count"], "ground_truth": gt["menu_items_count"]})
            if "duration_s" in r:
                durations.append(r["duration_s"])
                
        prf_all = compute_prf1(all_eval)
        prf_tp  = compute_prf1(total_price_eval)
        prf_mc  = compute_prf1(menu_count_eval)
        avg_lat = sum(durations) / len(durations) if durations else 0.0
        
        single_stage_results.append({
            "vlm": v_name,
            "category": v.get("type", "generic"),
            "overall_F1": prf_all["f1"],
            "precision": prf_all["precision"],
            "recall": prf_all["recall"],
            "total_price_F1": prf_tp["f1"],
            "items_count_F1": prf_mc["f1"],
            "avg_latency_s": round(avg_lat, 2),
            "stage1_output_file": pinned_file
        })
        
    out_ss = os.path.join(FINAL_RESULTS_DIR, "5_3_pinned_single_stage.json")
    with open(out_ss, "w", encoding="utf-8") as f:
        json.dump(single_stage_results, f, indent=2)
    print(f"✅ [PHASE 3.2] Pinned Single-Stage tersimpan di: {out_ss}")
    
    # ── 2. EVALUASI TWO-STAGE DARI PINNED OUTPUT YANG SAMA ───────────────────
    two_stage_results = []
    p_id = 1
    
    two_stage_progress_file = os.path.join(RESULTS_DIR, "pinned_twostage_progress.jsonl")
    completed_ts = set()
    if os.path.exists(two_stage_progress_file):
        with open(two_stage_progress_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    completed_ts.add((r["image_idx"], r["vlm_model"], r["text_model"]))
                    
    for v in VLM_MODELS:
        v_name = v["name"]
        safe_name = v_name.replace("/", "_").replace(":", "_")
        pinned_file = os.path.join(PINNED_DIR, f"stage1_outputs_{safe_name}.jsonl")
        
        if not os.path.exists(pinned_file):
            continue
            
        stage1_records = []
        with open(pinned_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    stage1_records.append(json.loads(line))
                    
        for text_model in TEXT_MODELS:
            pipeline_name = f"P{p_id}"
            print(f"\n▶ Running Two-Stage {pipeline_name}: {v_name[:20]} + {text_model}")
            
            with open(two_stage_progress_file, "a", encoding="utf-8") as f_ts_out:
                for r in tqdm(stage1_records, desc=f"{pipeline_name} ({text_model})"):
                    idx = r["image_idx"]
                    if (idx, v_name, text_model) in completed_ts:
                        continue
                    
                    raw_vlm_text = r["raw_vlm_output"]
                    gt = r["ground_truth"]
                    
                    t0 = time.time()
                    try:
                        llm_res = structure_with_llm(raw_vlm_text, text_model, temperature=0.0)
                        raw_llm_out = llm_res.get('response', '')
                        err = None
                    except Exception as e:
                        raw_llm_out = ""
                        err = str(e)
                    llm_dur = round(time.time() - t0, 3)
                    
                    # Gunakan fungsi kanonik extract_fields pada output LLM
                    pred_fields = extract_fields(raw_llm_out)
                    
                    record_ts = {
                        "pipeline_id": pipeline_name,
                        "image_idx": idx,
                        "vlm_model": v_name,
                        "text_model": text_model,
                        "ground_truth": gt,
                        "predicted": pred_fields,
                        "raw_llm_output": raw_llm_out,
                        "stage1_duration_s": r.get("duration_s", 0),
                        "stage2_duration_s": llm_dur,
                        "total_duration_s": round(r.get("duration_s", 0) + llm_dur, 3),
                        "error": err
                    }
                    f_ts_out.write(json.dumps(record_ts) + "\n")
                    f_ts_out.flush()
                    completed_ts.add((idx, v_name, text_model))
            p_id += 1
            
    # Hitung metrik agregat 9 pipeline
    ts_all_data = {}
    with open(two_stage_progress_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                pid = row["pipeline_id"]
                if pid not in ts_all_data:
                    ts_all_data[pid] = {
                        "vlm": row["vlm_model"],
                        "text_model": row["text_model"],
                        "total_price": [],
                        "menu_count": [],
                        "all": [],
                        "durations": []
                    }
                gt = row["ground_truth"]
                pred = row["predicted"]
                
                ts_all_data[pid]["total_price"].append({"field": "total_price", "predicted": pred["total_price"], "ground_truth": gt["total_price"]})
                ts_all_data[pid]["menu_count"].append({"field": "menu_items_count", "predicted": pred["menu_items_count"], "ground_truth": gt["menu_items_count"]})
                ts_all_data[pid]["all"].append({"field": "total_price", "predicted": pred["total_price"], "ground_truth": gt["total_price"]})
                ts_all_data[pid]["all"].append({"field": "menu_items_count", "predicted": pred["menu_items_count"], "ground_truth": gt["menu_items_count"]})
                if "total_duration_s" in row:
                    ts_all_data[pid]["durations"].append(row["total_duration_s"])
                    
    for pid, d in sorted(ts_all_data.items()):
        prf_all = compute_prf1(d["all"])
        prf_tp  = compute_prf1(d["total_price"])
        prf_mc  = compute_prf1(d["menu_count"])
        avg_lat = sum(d["durations"]) / len(d["durations"]) if d["durations"] else 0.0
        
        two_stage_results.append({
            "pipeline": pid,
            "vlm": d["vlm"],
            "text_llm": d["text_model"],
            "overall_F1": prf_all["f1"],
            "precision": prf_all["precision"],
            "recall": prf_all["recall"],
            "total_price_F1": prf_tp["f1"],
            "items_count_F1": prf_mc["f1"],
            "total_latency_s": round(avg_lat, 2)
        })
        
    out_ts = os.path.join(FINAL_RESULTS_DIR, "5_4_pinned_two_stage.json")
    with open(out_ts, "w", encoding="utf-8") as f:
        json.dump(two_stage_results, f, indent=2)
    print(f"✅ [PHASE 3.2] Pinned Two-Stage tersimpan di: {out_ts}")
    
    # ── 3. HITUNG WITHIN-RUN STAGE 2 DELTA (INTI BUKTI RQ3) ───────────────────
    delta_results = []
    # Index single stage by vlm
    ss_map = {item["vlm"]: item for item in single_stage_results}
    
    for v in VLM_MODELS:
        v_name = v["name"]
        ss_item = ss_map.get(v_name, {})
        ss_f1 = ss_item.get("overall_F1", 0.0)
        
        # Cari 3 pipeline dari VLM ini
        ts_vlm = [t for t in two_stage_results if t["vlm"] == v_name]
        f1_qwen = next((t["overall_F1"] for t in ts_vlm if "qwen2.5:14b" in t["text_llm"]), 0.0)
        f1_gemma = next((t["overall_F1"] for t in ts_vlm if "gemma4:e4b" in t["text_llm"]), 0.0)
        f1_llama = next((t["overall_F1"] for t in ts_vlm if "llama3.1:8b" in t["text_llm"]), 0.0)
        
        best_ts_f1 = max(f1_qwen, f1_gemma, f1_llama)
        delta_best = round(best_ts_f1 - ss_f1, 4)
        
        delta_results.append({
            "vlm": v_name,
            "single_stage_F1": ss_f1,
            "two_stage_F1_Qwen14B": f1_qwen,
            "two_stage_F1_Gemma4": f1_gemma,
            "two_stage_F1_Llama8B": f1_llama,
            "best_two_stage_F1": best_ts_f1,
            "delta_best": delta_best
        })
        
    out_delta = os.path.join(FINAL_RESULTS_DIR, "5_5_within_run_stage2_delta.json")
    with open(out_delta, "w", encoding="utf-8") as f:
        json.dump(delta_results, f, indent=2)
    print(f"✅ [PHASE 3.2] Within-Run Stage 2 Delta tersimpan di: {out_delta}")
    
    # Cetak ringkasan cantik
    print_final_summary_report(single_stage_results, two_stage_results, delta_results)


def print_final_summary_report(ss_results, ts_results, delta_results):
    print("\n" + "=" * 95)
    print("📊 5.3 PINNED SINGLE-STAGE EVALUATION (Baseline Murni)")
    print("=" * 95)
    print(f"{'VLM Model':<45} | {'Category':<15} | {'Overall F1':<10} | {'Total F1':<10} | {'Count F1':<10} | {'Latency':<8}")
    print("-" * 95)
    for r in ss_results:
        print(f"{r['vlm'][:45]:<45} | {r['category']:<15} | {r['overall_F1']:<10.4f} | {r['total_price_F1']:<10.4f} | {r['items_count_F1']:<10.4f} | {r['avg_latency_s']:<6.2f}s")
        
    print("\n" + "=" * 95)
    print("📊 5.4 PINNED TWO-STAGE EVALUATION (9 Pipeline dari Stage 1 yang Identik)")
    print("=" * 95)
    print(f"{'Pipeline':<10} | {'VLM Model':<35} | {'Text LLM':<15} | {'Overall F1':<10} | {'Total F1':<10} | {'Count F1':<10} | {'Latency':<8}")
    print("-" * 95)
    for r in ts_results:
        print(f"{r['pipeline']:<10} | {r['vlm'][:35]:<35} | {r['text_llm']:<15} | {r['overall_F1']:<10.4f} | {r['total_price_F1']:<10.4f} | {r['items_count_F1']:<10.4f} | {r['total_latency_s']:<6.2f}s")

    print("\n" + "=" * 95)
    print("🎯 5.5 WITHIN-RUN STAGE 2 DELTA (Inti Bukti Metodologis RQ3)")
    print("=" * 95)
    print(f"{'VLM Model':<40} | {'Single-Stage':<12} | {'+ Qwen14B':<12} | {'+ Gemma4':<12} | {'+ Llama8B':<12} | {'Delta Best':<10}")
    print("-" * 95)
    for r in delta_results:
        print(f"{r['vlm'][:40]:<40} | {r['single_stage_F1']:<12.4f} | {r['two_stage_F1_Qwen14B']:<12.4f} | {r['two_stage_F1_Gemma4']:<12.4f} | {r['two_stage_F1_Llama8B']:<12.4f} | {r['delta_best']:+10.4f}")
    print("=" * 95 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluator Terstandarisasi Pinned-Output ICAITech")
    parser.add_argument("--phase0", action="store_true", help="Audit prompt dan buat 5.1")
    parser.add_argument("--probe", action="store_true", help="Jalankan Phase 2 Determinism Probe")
    parser.add_argument("--pin-stage1", action="store_true", help="Jalankan Phase 3.1 Pinned Stage 1 Generation")
    parser.add_argument("--eval-pinned", action="store_true", help="Jalankan Phase 3.2 Evaluasi Single & Two Stage")
    parser.add_argument("--all", action="store_true", help="Jalankan seluruh pipeline berurutan")
    args = parser.parse_args()
    
    if args.phase0:
        generate_prompt_audit_json()
    elif args.probe:
        run_determinism_probe()
    elif args.pin_stage1:
        generate_pinned_stage1()
    elif args.eval_pinned:
        evaluate_pinned_pipelines()
    elif args.all:
        generate_prompt_audit_json()
        run_determinism_probe()
        generate_pinned_stage1()
        evaluate_pinned_pipelines()
    else:
        # Default: jalankan audit prompt & cetak petunjuk
        generate_prompt_audit_json()
        print("\n💡 Jalankan dengan argumen:")
        print("   --probe        : Menjalankan Determinism Probe (Phase 2)")
        print("   --pin-stage1   : Menjalankan Pinning Stage 1 Outputs (Phase 3.1)")
        print("   --eval-pinned  : Menjalankan Evaluasi Single & Two-Stage dari Pinned (Phase 3.2)")
        print("   --all          : Menjalankan seluruh tahapan otomatis")
