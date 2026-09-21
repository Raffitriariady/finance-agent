# -*- coding: utf-8 -*-
"""
lab_run_stage2_item_names.py
════════════════════════════════════════════════════════════════════════════════
Eksperimen Revisi ICAITech: Evaluasi Two-Stage dengan Nama Item (item_names)
Menjawab Reviewer 1, 2, dan 3:
1. Mengevaluasi konten teks barang (item names), bukan sekadar jumlah item.
2. Mengekstrak:
   - "total_price"      : Total transaksi finansial
   - "item_names"       : Daftar nama/deskripsi item yang dibeli (array of strings)
   - "menu_items_count" : Jumlah baris menu yang dibeli
3. Menghitung Precision, Recall, F1 untuk total_price, item_names, menu_items_count,
   serta 95% Bootstrap Confidence Interval untuk 9 pipeline.
════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import time
import re
import numpy as np
from tqdm import tqdm
import ollama
from datasets import load_dataset

from eval_config import (
    TEXT_MODELS, HF_DATASET_NAME, HF_DATASET_SPLIT, HF_CACHE_DIR,
    ACCURACY_SAMPLE_SIZE, RESULTS_DIR
)

# ── Konfigurasi File ─────────────────────────────────────────────────────────
PINNED_DIR = os.path.join(RESULTS_DIR, "pinned_stage1")
FINAL_DIR = os.path.join(RESULTS_DIR, "final_data")
RAW_PROGRESS_FILE = os.path.join(RESULTS_DIR, "pinned_twostage_item_names_progress.jsonl")
SUMMARY_TABLE_FILE = os.path.join(FINAL_DIR, "table2_twostage_item_names.json")

# ── 9 Pipeline Resmi ─────────────────────────────────────────────────────────
PIPELINES = [
    {
        "id": "P1", "vlm_category": "generic", "text_model": "qwen2.5:14b",
        "pinned_file": "stage1_outputs_qwen2.5vl.jsonl"
    },
    {
        "id": "P2", "vlm_category": "generic", "text_model": "gemma4:e4b",
        "pinned_file": "stage1_outputs_qwen2.5vl.jsonl"
    },
    {
        "id": "P3", "vlm_category": "generic", "text_model": "llama3.1:8b",
        "pinned_file": "stage1_outputs_qwen2.5vl.jsonl"
    },
    {
        "id": "P4", "vlm_category": "finetuned", "text_model": "qwen2.5:14b",
        "pinned_file": "stage1_outputs_hf.co_ratlinghitman_qwen3vl-4b-receipt-extraction-gguf.jsonl"
    },
    {
        "id": "P5", "vlm_category": "finetuned", "text_model": "gemma4:e4b",
        "pinned_file": "stage1_outputs_hf.co_ratlinghitman_qwen3vl-4b-receipt-extraction-gguf.jsonl"
    },
    {
        "id": "P6", "vlm_category": "finetuned", "text_model": "llama3.1:8b",
        "pinned_file": "stage1_outputs_hf.co_ratlinghitman_qwen3vl-4b-receipt-extraction-gguf.jsonl"
    },
    {
        "id": "P7", "vlm_category": "base_ablation", "text_model": "qwen2.5:14b",
        "pinned_file": "stage1_outputs_hf.co_Qwen_Qwen3-VL-4B-Instruct-GGUF_Q4_K_M.jsonl"
    },
    {
        "id": "P8", "vlm_category": "base_ablation", "text_model": "gemma4:e4b",
        "pinned_file": "stage1_outputs_hf.co_Qwen_Qwen3-VL-4B-Instruct-GGUF_Q4_K_M.jsonl"
    },
    {
        "id": "P9", "vlm_category": "base_ablation", "text_model": "llama3.1:8b",
        "pinned_file": "stage1_outputs_hf.co_Qwen_Qwen3-VL-4B-Instruct-GGUF_Q4_K_M.jsonl"
    },
]

STAGE2_PROMPT_TEMPLATE = (
    "You are an assistant that parses receipt data into strict JSON.\n"
    "Given the raw text extracted from a receipt below, parse it into JSON with these exact keys:\n"
    '- "total_price": number or string, the grand total amount paid.\n'
    '- "menu_items_count": integer, the number of distinct items/menus bought.\n'
    '- "item_names": list of strings, the exact names or descriptions of all items purchased.\n'
    "If a field is not found, set it to null or empty list [].\n"
    "Return ONLY valid raw JSON without markdown code blocks, explanations, or extra text.\n\n"
    "Raw Receipt Text:\n{raw_text}"
)

# ── Normalisasi & Matching Teks ──────────────────────────────────────────────
def normalize_str(s: str) -> str:
    if s is None:
        return ""
    s = str(s).lower().strip()
    return re.sub(r"[^a-z0-9]", "", s)

def evaluate_item_names(pred_names: list, gt_names: list):
    """
    Menghitung TP, FP, FN untuk daftar nama barang.
    Menggunakan exact matching setelah normalisasi alfanumerik.
    """
    if not isinstance(pred_names, list):
        pred_names = [str(pred_names)] if pred_names else []
    if not isinstance(gt_names, list):
        gt_names = [str(gt_names)] if gt_names else []

    norm_preds = [normalize_str(p) for p in pred_names if normalize_str(p)]
    norm_gts = [normalize_str(g) for g in gt_names if normalize_str(g)]

    if not norm_gts and not norm_preds:
        return 0, 0, 0
    if not norm_gts:
        return 0, len(norm_preds), 0
    if not norm_preds:
        return 0, 0, len(norm_gts)

    tp = 0
    matched_gt = [False] * len(norm_gts)

    for p in norm_preds:
        match_found = False
        for i, g in enumerate(norm_gts):
            if not matched_gt[i] and (p == g or (len(p) >= 4 and len(g) >= 4 and (p in g or g in p))):
                matched_gt[i] = True
                tp += 1
                match_found = True
                break
        # Jika tidak cocok, dianggap FP

    fp = len(norm_preds) - tp
    fn = len(norm_gts) - tp

    return tp, fp, fn

def parse_stage2_json(raw_text: str) -> dict:
    default_res = {"total_price": "", "menu_items_count": "0", "item_names": []}
    if not raw_text or not isinstance(raw_text, str):
        return default_res

    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start != -1 and end != -1:
            obj = json.loads(raw_text[start:end])
            tp = str(obj.get("total_price") or "").strip()
            mc = str(obj.get("menu_items_count") or "0").strip()
            items = obj.get("item_names") or []
            if isinstance(items, str):
                items = [items]
            elif not isinstance(items, list):
                items = []
            return {"total_price": tp, "menu_items_count": mc, "item_names": items}
    except Exception:
        pass
    return default_res

def extract_full_cord_ground_truth(ds_item) -> dict:
    gt = ds_item.get("ground_truth", {})
    if isinstance(gt, str):
        try:
            gt = json.loads(gt).get("gt_parse", {})
        except Exception:
            gt = {}
    elif isinstance(gt, dict) and "gt_parse" in gt:
        gt = gt["gt_parse"]

    total_price = ""
    if "total" in gt and isinstance(gt["total"], dict):
        total_price = str(gt["total"].get("total_price") or "").strip()

    menu_list = gt.get("menu", [])
    if isinstance(menu_list, dict):
        menu_list = [menu_list]
    elif not isinstance(menu_list, list):
        menu_list = []

    menu_count = len(menu_list)
    item_names = []
    for m in menu_list:
        if isinstance(m, dict) and "nm" in m:
            nm = m["nm"]
            if isinstance(nm, list):
                nm = " ".join(str(x) for x in nm)
            item_names.append(str(nm).strip())

    return {
        "total_price": total_price,
        "menu_items_count": str(menu_count),
        "item_names": item_names
    }

# ── Main Runner ──────────────────────────────────────────────────────────────
def main():
    print("=" * 85)
    print("🚀 [ICAITECH REVISION] Two-Stage Evaluation with Item Names (9 Pipelines)")
    print("=" * 85)
    print("Target Field : total_price, item_names (konten teks), menu_items_count")
    print(f"Sample Size  : {ACCURACY_SAMPLE_SIZE} gambar resi CORD-v2")
    print(f"Raw Output   : {RAW_PROGRESS_FILE}")
    print(f"Final Table  : {SUMMARY_TABLE_FILE}")
    print("=" * 85)

    os.makedirs(FINAL_DIR, exist_ok=True)

    # 1. Load CORD-v2 Test Ground Truth
    print("\n📂 Memuat CORD-v2 ground truth lengkap (termasuk daftar nama item)...")
    ds = load_dataset(HF_DATASET_NAME, split=HF_DATASET_SPLIT, cache_dir=HF_CACHE_DIR)
    total_imgs = min(len(ds), ACCURACY_SAMPLE_SIZE)
    ds = ds.select(range(total_imgs))

    ground_truth_map = {idx: extract_full_cord_ground_truth(ds[idx]) for idx in range(total_imgs)}

    # 2. Checkpoint Progress
    completed_keys = set()
    raw_records = []
    if os.path.exists(RAW_PROGRESS_FILE):
        with open(RAW_PROGRESS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    raw_records.append(r)
                    completed_keys.add((r["pipeline_id"], r["image_idx"]))
        print(f"ℹ️ Ditemukan checkpoint: {len(completed_keys)} run telah selesai sebelumnya.")

    # 3. Eksekusi 9 Pipeline
    with open(RAW_PROGRESS_FILE, "a", encoding="utf-8") as f_out:
        for pipe in PIPELINES:
            pid = pipe["id"]
            cat = pipe["vlm_category"]
            text_model = pipe["text_model"]
            pinned_file_path = os.path.join(PINNED_DIR, pipe["pinned_file"])

            if not os.path.exists(pinned_file_path):
                print(f"⚠️ File Stage 1 {pinned_file_path} belum ada! Lewati {pid}.")
                continue

            # Load Pinned Stage 1
            stage1_outputs = {}
            with open(pinned_file_path, "r", encoding="utf-8") as f_in:
                for line in f_in:
                    if line.strip():
                        r = json.loads(line)
                        stage1_outputs[r["image_idx"]] = r.get("raw_vlm_output", "")

            print(f"\n▶ Menjalankan Pipeline {pid} [{cat.upper()}] + [{text_model}]...")

            for img_idx in tqdm(range(total_imgs), desc=f"Stage 2 {pid}"):
                if (pid, img_idx) in completed_keys:
                    continue

                raw_stage1_text = stage1_outputs.get(img_idx, "")
                prompt = STAGE2_PROMPT_TEMPLATE.format(raw_text=raw_stage1_text)
                gt = ground_truth_map[img_idx]

                t_start = time.time()
                try:
                    resp = ollama.generate(
                        model=text_model,
                        prompt=prompt,
                        options={"temperature": 0.0, "num_predict": 512, "num_ctx": 4096}
                    )
                    raw_llm_out = resp.get("response", "")
                    err = None
                except Exception as e:
                    raw_llm_out = ""
                    err = str(e)
                t_end = time.time()

                pred = parse_stage2_json(raw_llm_out)

                record = {
                    "pipeline_id": pid,
                    "image_idx": img_idx,
                    "vlm_category": cat,
                    "text_model": text_model,
                    "ground_truth": gt,
                    "predicted": pred,
                    "raw_llm_output": raw_llm_out,
                    "stage2_duration_s": round(t_end - t_start, 3),
                    "error": err
                }

                f_out.write(json.dumps(record) + "\n")
                f_out.flush()
                raw_records.append(record)
                completed_keys.add((pid, img_idx))

    # 4. Evaluasi Metrik & Bootstrap CI
    print("\n📊 Menghitung Precision, Recall, F1 untuk Total, Items Count, Nama Item, dan 95% Bootstrap CI...")
    records_by_pipe = {}
    for r in raw_records:
        records_by_pipe.setdefault(r["pipeline_id"], []).append(r)

    final_table2 = []

    def calc_pipe_metrics(samples):
        # 1. Total Price
        tp_price = fp_price = fn_price = 0
        # 2. Menu Items Count
        tp_count = fp_count = fn_count = 0
        # 3. Item Names (Lexical Content)
        tp_names = fp_names = fn_names = 0

        for r in samples:
            p = r["predicted"]
            g = r["ground_truth"]

            # Total Price
            pv_t = normalize_str(p.get("total_price"))
            gv_t = normalize_str(g.get("total_price"))
            if gv_t != "":
                if pv_t == "": fn_price += 1
                elif pv_t == gv_t: tp_price += 1
                else: fp_price += 1

            # Menu Items Count
            pv_c = normalize_str(p.get("menu_items_count"))
            gv_c = normalize_str(g.get("menu_items_count"))
            if gv_c != "":
                if pv_c == "": fn_count += 1
                elif pv_c == gv_c: tp_count += 1
                else: fp_count += 1

            # Item Names
            tp_n, fp_n, fn_n = evaluate_item_names(p.get("item_names", []), g.get("item_names", []))
            tp_names += tp_n
            fp_names += fp_n
            fn_names += fn_n

        f1_price = (2 * tp_price / (2 * tp_price + fp_price + fn_price)) if (2 * tp_price + fp_price + fn_price) > 0 else 0.0
        f1_count = (2 * tp_count / (2 * tp_count + fp_count + fn_count)) if (2 * tp_count + fp_count + fn_count) > 0 else 0.0
        f1_names = (2 * tp_names / (2 * tp_names + fp_names + fn_names)) if (2 * tp_names + fp_names + fn_names) > 0 else 0.0

        # Overall F1 sebagai rata-rata entitas finansial + konten nama barang
        overall_f1 = (f1_price + f1_names) / 2.0

        return overall_f1, f1_price, f1_names, f1_count

    for pipe in PIPELINES:
        pid = pipe["id"]
        samples = records_by_pipe.get(pid, [])
        if len(samples) < total_imgs:
            continue

        base_overall, base_tp, base_names, base_mc = calc_pipe_metrics(samples)

        # Bootstrap 95% CI (1000 iterasi)
        np.random.seed(42)
        n = len(samples)
        boot_f1s = []
        for _ in range(1000):
            idx = np.random.choice(n, n, replace=True)
            boot_sub = [samples[i] for i in idx]
            b_ov, _, _, _ = calc_pipe_metrics(boot_sub)
            boot_f1s.append(b_ov)
        ci_low, ci_high = np.percentile(boot_f1s, [2.5, 97.5])

        final_table2.append({
            "pipeline_id": pid,
            "vlm_category": pipe["vlm_category"],
            "text_model": pipe["text_model"],
            "overall_f1": round(base_overall, 4),
            "ci95": [round(ci_low, 4), round(ci_high, 4)],
            "total_price_f1": round(base_tp, 4),
            "item_names_f1": round(base_names, 4),
            "menu_items_count_f1": round(base_mc, 4)
        })

    with open(SUMMARY_TABLE_FILE, "w", encoding="utf-8") as f:
        json.dump(final_table2, f, indent=2)

    # 5. Tampilkan Tabel Resmi di Terminal
    print("\n" + "=" * 95)
    print("🎯 REKAPITULASI TABEL II RESMI: DENGAN KONTEN NAMA BARANG (ITEM NAMES)")
    print("=" * 95)
    print(f"{'PID':<4} | {'VLM Category':<13} | {'Stage 2 LLM':<14} | {'Overall F1':<10} | {'95% CI':<20} | {'Total F1':<8} | {'Item Names F1':<13} | {'Count F1':<8}")
    print("─" * 105)
    for r in final_table2:
        ci_str = f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
        print(f"{r['pipeline_id']:<4} | {r['vlm_category']:<13} | {r['text_model']:<14} | {r['overall_f1']:<10.4f} | {ci_str:<20} | {r['total_price_f1']:<8.4f} | {r['item_names_f1']:<13.4f} | {r['menu_items_count_f1']:<8.4f}")

    print("\n✅ Hasil resmi tersimpan di:")
    print(f"   1. {RAW_PROGRESS_FILE}")
    print(f"   2. {SUMMARY_TABLE_FILE}\n")

if __name__ == "__main__":
    main()
