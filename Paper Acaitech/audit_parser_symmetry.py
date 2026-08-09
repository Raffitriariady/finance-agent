"""
audit_parser_symmetry.py
═══════════════════════════════════════════════════════════════════════════
AUDIT PENUH: Apakah parser single-stage dan two-stage benar-benar setara?

Tes yang dilakukan:
1. Ground Truth Identik?  → Pakai map_cord_ground_truth yang sama
2. Normalisasi Identik?   → Pakai normalize_value / compute_prf1 yang sama
3. Parser Simetris?       → Bandingkan: parser dua-stage (flat JSON dari LLM)
                            vs. parser single-stage (recursive dari VLM output)
                            Applied ke DATASET YANG SAMA

Hasil audit akan menunjukkan seberapa besar asimetri parser mempengaruhi angka.
"""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_metrics import compute_prf1, normalize_value


# ── PARSER 1: Cara two-stage memakai hasil LLM (flat key lookup) ─────────
def parse_twostage_output(predicted_dict):
    """Replika map_model_output() dari eval_pipeline.py (two-stage)."""
    return {
        "total_price": str(predicted_dict.get("total_price") or ""),
        "menu_items_count": str(predicted_dict.get("menu_items_count") or "0"),
    }


# ── PARSER 2: Cara single-stage memakai raw VLM output (recursive) ───────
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
        for key in ["menu", "items", "item"]:
            if key in obj:
                val = obj[key]
                if isinstance(val, list): return len(val)
                elif isinstance(val, dict): return 1
        if "total_items" in obj and str(obj["total_items"]).isdigit():
            return int(obj["total_items"])
        for k, v in obj.items():
            if isinstance(v, dict):
                res = find_menu_count_recursive(v)
                if res > 0: return res
    return 0

def parse_singlestage_output(raw_text):
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != -1:
            j = json.loads(raw_text[start:end])
            tp = find_total_price_recursive(j)
            mc = find_menu_count_recursive(j)
            return {'total_price': str(tp).strip(), 'menu_items_count': str(mc)}
    except:
        pass
    return {'total_price': '', 'menu_items_count': '0'}


# ── TEST 1: Cek kesamaan Ground Truth dari dua sumber data ───────────────
print("=" * 70)
print("TEST 1: Simetri Ground Truth (accuracy_progress vs vlm_only_progress)")
print("=" * 70)

gt_twostage = {}
with open('../eval_results/accuracy_progress.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if row.get('vlm_model') == 'hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf':
            key = row['image_idx']
            gt_twostage[key] = row['ground_truth']

gt_singlestage = {}
with open('../eval_results/vlm_only_accuracy_progress.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if row.get('vlm_model') == 'hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf':
            key = row['image_idx']
            gt_singlestage[key] = row['ground_truth']

mismatches_gt = 0
for idx in sorted(gt_twostage.keys()):
    if idx in gt_singlestage:
        gt_ts = gt_twostage[idx]
        gt_ss = gt_singlestage[idx]
        if gt_ts != gt_ss:
            mismatches_gt += 1
            print(f"  ⚠️ GT mismatch at image {idx}:")
            print(f"     Two-Stage GT:    {gt_ts}")
            print(f"     Single-Stage GT: {gt_ss}")

if mismatches_gt == 0:
    print(f"  ✅ Ground Truth IDENTIK untuk semua {len(gt_twostage)} gambar yang dibandingkan.")
else:
    print(f"  ❌ Ditemukan {mismatches_gt} perbedaan Ground Truth!")


# ── TEST 2: Cek normalisasi string pada beberapa kasus nyata ─────────────
print("\n" + "=" * 70)
print("TEST 2: Konsistensi normalize_value() pada kasus ambigu")
print("=" * 70)
test_cases = [
    ("91000",   "91000",  "Integer identik"),
    ("91,000",  "91000",  "Comma separator vs plain"),
    ("91.000",  "91000",  "Dot separator (IDR style) vs plain"),
    ("Rp 91000","91000",  "Currency prefix Rp — HARUSNYA GAGAL (currency beda)"),
    ("RM 91000","91000",  "Currency prefix RM — HARUSNYA GAGAL"),
    ("60,000",  "60.000", "Comma vs Dot separator (keduanya IDR style)"),
    ("60000",   "60.000", "Plain vs Dot separator"),
]
for pred, gt, desc in test_cases:
    norm_pred = normalize_value(pred)
    norm_gt   = normalize_value(gt)
    match = "✅ MATCH" if norm_pred == norm_gt else "❌ NO MATCH"
    print(f"  {match} | pred='{pred}'({norm_pred}) vs gt='{gt}'({norm_gt}) | {desc}")


# ── TEST 3: Parser Asymmetry — Terapkan kedua parser ke raw_vlm_output ───
print("\n" + "=" * 70)
print("TEST 3: Asimetri Parser — Apply recursive parser ke raw_vlm_output VLM FT")
print("        (dari accuracy_progress.jsonl — data yang dipakai two-stage)")
print("=" * 70)

vlm_ft_rows = []
with open('../eval_results/accuracy_progress.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if (row.get('vlm_model') == 'hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf'
                and 'predicted' in row and 'ground_truth' in row
                and 'raw_vlm_output' in row):
            vlm_ft_rows.append(row)

# Compute via two-stage parser (flat lookup from LLM output saved in 'predicted')
ts_results = []
for row in vlm_ft_rows:
    pred_ts = parse_twostage_output(row['predicted'])  # flat JSON dari LLM
    gt = row['ground_truth']
    for field in ['total_price', 'menu_items_count']:
        ts_results.append({'field': field, 'predicted': pred_ts[field], 'ground_truth': gt[field]})

# Compute via single-stage parser (recursive from raw_vlm_output — VLM output, BEFORE LLM)
ss_results = []
for row in vlm_ft_rows:
    pred_ss = parse_singlestage_output(row['raw_vlm_output'])  # dari output VLM langsung
    gt = row['ground_truth']
    for field in ['total_price', 'menu_items_count']:
        ss_results.append({'field': field, 'predicted': pred_ss[field], 'ground_truth': gt[field]})

ts_prf1 = compute_prf1(ts_results)
ss_prf1 = compute_prf1(ss_results)

print(f"\n  Sumber Data yang Digunakan: accuracy_progress.jsonl (N={len(vlm_ft_rows)} gambar, VLM FT + T1..T3)")
print(f"\n  ┌─ Metode A (Two-Stage): Flat JSON dari OUTPUT LLM Stage 2 (pakai 'predicted' key)")
print(f"  │   → Overall F1 = {ts_prf1['f1']:.4f} | P = {ts_prf1['precision']:.4f} | R = {ts_prf1['recall']:.4f}")
print(f"  │")
print(f"  └─ Metode B (Single-Stage): Recursive parser dari RAW OUTPUT VLM (sebelum LLM)")
print(f"      → Overall F1 = {ss_prf1['f1']:.4f} | P = {ss_prf1['precision']:.4f} | R = {ss_prf1['recall']:.4f}")

delta_f1 = ss_prf1['f1'] - ts_prf1['f1']
print(f"\n  ΔF1 (Single-Stage parser vs Two-Stage parser pada data yang SAMA): {delta_f1:+.4f}")

if abs(delta_f1) < 0.02:
    print(f"  ✅ Asimetri parser MINIMAL (<2pp). Angka single-stage dapat dianggap valid & setara.")
elif abs(delta_f1) < 0.05:
    print(f"  ⚠️ Asimetri parser MODERAT (<5pp). Perlu dicatat sebagai limitasi dalam paper.")
else:
    print(f"  ❌ Asimetri parser SIGNIFIKAN (>5pp)! Angka single-stage TIDAK SETARA dengan two-stage.")


# ── TEST 4: Cek kasus spesifik perbedaan prediksi antara dua parser ──────
print("\n" + "=" * 70)
print("TEST 4: Contoh Kasus Perbedaan Parser (LLM output vs VLM raw output)")
print("=" * 70)
diff_count = 0
for row in vlm_ft_rows[:50]:  # cek 50 pertama
    pred_ts = parse_twostage_output(row['predicted'])
    pred_ss = parse_singlestage_output(row['raw_vlm_output'])
    gt = row['ground_truth']
    for field in ['total_price', 'menu_items_count']:
        if normalize_value(pred_ts[field]) != normalize_value(pred_ss[field]):
            diff_count += 1
            if diff_count <= 5:  # print max 5 kasus
                match_ts = normalize_value(pred_ts[field]) == normalize_value(gt[field])
                match_ss = normalize_value(pred_ss[field]) == normalize_value(gt[field])
                print(f"\n  idx={row['image_idx']} field={field}")
                print(f"  GT:            '{gt[field]}' → norm: '{normalize_value(gt[field])}'")
                print(f"  Two-Stage LLM: '{pred_ts[field]}' → norm: '{normalize_value(pred_ts[field])}' {'✅' if match_ts else '❌'}")
                print(f"  Single-Stage:  '{pred_ss[field]}' → norm: '{normalize_value(pred_ss[field])}' {'✅' if match_ss else '❌'}")

if diff_count == 0:
    print("  ✅ Tidak ditemukan perbedaan prediksi antara dua parser pada 50 sampel pertama.")
else:
    print(f"\n  Total perbedaan dalam 50 sampel: {diff_count} kasus")
