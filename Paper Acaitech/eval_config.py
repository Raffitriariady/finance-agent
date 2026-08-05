# -*- coding: utf-8 -*-
"""
eval_config.py
══════════════════════════════════════════════════════
Konfigurasi terpusat untuk semua script evaluasi pipeline resi.
Update v4 (5 Agustus 2026): Ablation study ditambahkan.
  - VLM ketiga: qwen3-vl:4b-base (base model SEBELUM fine-tuning)
  - Total: 3 VLM × 3 LLM = 9 kombinasi pipeline.
  - Kuantisasi: GGUF (via Ollama) — bukan NF4.
══════════════════════════════════════════════════════
"""

# ── Model Vision (Tahap 1: Baca Gambar Resi) ────────────────
VLM_MODELS = [
    {"name": "qwen2.5vl",                                                    "type": "generic"},       # V1: Qwen2.5-VL 7B — zero-shot generic
    {"name": "hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf",      "type": "finetuned"},     # V2: Qwen3-VL 4B — fine-tuned CORD-v2
    {"name": "hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M",               "type": "base_ablation"}, # V3: Qwen3-VL 4B BASE (ablation — sama arsitektur dengan V2, belum fine-tuned)
]

# ── Model Teks (Tahap 2: Strukturisasi & Kategorisasi) ──────
# 3 keluarga model berbeda untuk diversitas analisis
TEXT_MODELS = [
    "qwen2.5:14b",   # T1: Qwen family (Alibaba) — paling pintar
    "gemma4:e4b",              # T2: Gemma family (Google) — ringan & cepat
    "llama3.1:8b",            # T3: Llama family (Meta) — variasi ketiga
]

# ── Hasil: 3 × 3 = 9 pipeline configurations ────────────────
# V1×T1, V1×T2, V1×T3 (generic), V2×T1..T3 (finetuned), V3×T1..T3 (base ablation)
# Checkpointing otomatis SKIP pipeline yang sudah selesai — aman dijalankan ulang.

# ── Dataset (HuggingFace) ────────────────────────────────────
HF_DATASET_NAME = "naver-clova-ix/cord-v2"
HF_DATASET_SPLIT = "test"             # pakai split test untuk evaluasi
HF_CACHE_DIR = "./hf_cache"           # simpan lokal agar tidak download ulang

# ── Sampling ─────────────────────────────────────────────────
ACCURACY_SAMPLE_SIZE = 100            # --mode accuracy: jumlah gambar dievaluasi
SPEED_SAMPLE_SIZE    = 20             # --mode speed: jumlah gambar subset kecepatan
SPEED_REPETITIONS    = 3             # --mode speed: repetisi per (gambar × kombinasi)
SPEED_RANDOM_SEED    = 42             # seed untuk konsistensi sampling speed

# ── Output ───────────────────────────────────────────────────
RESULTS_DIR          = "eval_results"
ACCURACY_PROGRESS_FILE = f"{RESULTS_DIR}/accuracy_progress.jsonl"
SPEED_PROGRESS_FILE    = f"{RESULTS_DIR}/speed_progress.jsonl"

# ── Ollama ───────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"

# ── Field yang diukur akurasinya (setelah mapping dari CORD-v2) ──
# Catatan: CORD-v2 annotation schema tidak mencakup merchant identity sebagai structured field.
# total_price → field native dari gt_parse.total.total_price
# menu_items_count → derived metric: len(gt_parse.menu) — bukan field native CORD-v2
FIELDS_TO_EVALUATE = ["total_price", "menu_items_count"]
