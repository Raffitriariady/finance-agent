"""
Utilitas untuk mengukur:
1. Metrik kecepatan: TPS, TTFT, VRAM usage
2. Metrik akurasi: Precision, Recall, F1 per field ekstraksi resi

Tidak perlu diubah kecuali kamu ingin menambah metrik lain.
"""

import time
import subprocess
import re


# ═══════════════════════════════════════════════════════════
# BAGIAN 1 — METRIK KECEPATAN
# ═══════════════════════════════════════════════════════════

def get_vram_usage_mb():
    """
    Ambil penggunaan VRAM saat ini (MB) lewat nvidia-smi.
    Return None kalau nvidia-smi tidak tersedia (mis. sedang di laptop tanpa GPU NVIDIA aktif).
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        return int(result.stdout.strip().split("\n")[0])
    except Exception:
        return None


def measure_ollama_call(call_fn, *args, **kwargs):
    """
    Bungkus pemanggilan model Ollama untuk mengukur TTFT, TPS, dan VRAM.

    call_fn harus berupa fungsi yang mengembalikan dict respons Ollama
    (yang mengandung field 'eval_count' dan 'eval_duration' dari API Ollama),
    BUKAN cuma teks hasil parsing.

    Contoh call_fn: lambda: ollama.generate(model="qwen2.5-vl", prompt=..., images=[...])
    """
    vram_before = get_vram_usage_mb()

    t_start = time.time()
    response = call_fn(*args, **kwargs)
    t_end = time.time()

    vram_after = get_vram_usage_mb()

    total_duration_s = t_end - t_start

    # Ollama API mengembalikan eval_count (jumlah token output)
    # dan eval_duration (waktu generate, dalam nanodetik) jika stream=False
    eval_count = response.get("eval_count", None)
    eval_duration_ns = response.get("eval_duration", None)
    prompt_eval_duration_ns = response.get("prompt_eval_duration", None)  # ~mendekati TTFT

    tps = None
    if eval_count and eval_duration_ns:
        tps = eval_count / (eval_duration_ns / 1e9)

    ttft_s = None
    if prompt_eval_duration_ns:
        ttft_s = prompt_eval_duration_ns / 1e9

    return {
        "total_duration_s": round(total_duration_s, 3),
        "ttft_s": round(ttft_s, 3) if ttft_s else None,
        "tps": round(tps, 2) if tps else None,
        "output_tokens": eval_count,
        "vram_before_mb": vram_before,
        "vram_after_mb": vram_after,
        "vram_delta_mb": (vram_after - vram_before) if (vram_before and vram_after) else None,
        "raw_response": response,
    }


# ═══════════════════════════════════════════════════════════
# BAGIAN 2 — METRIK AKURASI (Precision / Recall / F1)
# ═══════════════════════════════════════════════════════════

def normalize_value(value):
    """Normalisasi teks sebelum dibandingkan (lowercase, strip spasi, hapus simbol umum)."""
    if value is None:
        return ""
    value = str(value).lower().strip()
    value = re.sub(r"[.,\-\s]+", "", value)  # hapus titik, koma, strip, spasi
    return value


def evaluate_field(predicted, ground_truth):
    """
    Bandingkan satu field hasil ekstraksi dengan ground truth.
    Return True (exact match setelah normalisasi) atau False.

    Untuk field numerik (mis. total_amount), sebaiknya dibandingkan sebagai angka,
    bukan string persis — sudah ditangani oleh normalize_value di atas.
    """
    return normalize_value(predicted) == normalize_value(ground_truth)


def compute_prf1(results):
    """
    Hitung Precision, Recall, F1 dari list hasil evaluasi per gambar per field.

    results: list of dict, tiap dict punya key:
        - field: nama field (mis. 'total_amount')
        - predicted: nilai hasil ekstraksi model (bisa None kalau model gagal ekstrak)
        - ground_truth: nilai asli dari anotasi manual

    Definisi untuk task ekstraksi (bukan klasifikasi biner):
        - True Positive  : predicted match ground_truth (keduanya ada isinya & sama)
        - False Positive : predicted ada isinya, tapi salah / ground_truth kosong
        - False Negative : predicted kosong/None, padahal ground_truth ada isinya
    """
    tp = fp = fn = 0

    for r in results:
        pred, gt = r["predicted"], r["ground_truth"]
        pred_norm, gt_norm = normalize_value(pred), normalize_value(gt)

        if gt_norm == "":
            continue  # tidak ada ground truth untuk field ini, skip

        if pred_norm == "":
            fn += 1
        elif pred_norm == gt_norm:
            tp += 1
        else:
            fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }
