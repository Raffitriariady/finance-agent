# -*- coding: utf-8 -*-
"""
eval_config.py
══════════════════════════════════════════════════════
Konfigurasi terpusat untuk semua script evaluasi pipeline resi.
Update v3 (2 Agustus 2026): HuggingFace dataset, 2 VLM × 3 LLM = 6 kombinasi.
Kuantisasi: GGUF (via Ollama) — bukan NF4.
══════════════════════════════════════════════════════
"""

# ── Model Vision (Tahap 1: Baca Gambar Resi) ────────────────
VLM_MODELS = [
    {"name": "qwen2.5vl:7b",                    "type": "generic"},    # V1: zero-shot generic
    {"name": "qwen3vl-4b-receipt-extraction",    "type": "finetuned"}, # V2: fine-tuned CORD-v2
]

# ── Model Teks (Tahap 2: Strukturisasi & Kategorisasi) ──────
# 3 keluarga model berbeda untuk diversitas analisis
TEXT_MODELS = [
    "qwen2.5:14b-instruct",   # T1: Qwen family (Alibaba) — paling pintar
    "gemma3:4b",              # T2: Gemma family (Google) — ringan & cepat
    "llama3.1:8b",            # T3: Llama family (Meta) — variasi ketiga
]

# ── Hasil: 2 × 3 = 6 pipeline configurations ────────────────
# Contoh ID: "qwen2.5vl7b_qwen2.5-14b", "qwen3vl-cord_gemma3-4b", dst.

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
# Lihat eval_pipeline.py → map_cord_ground_truth() untuk detail mapping
FIELDS_TO_EVALUATE = ["total_price", "menu_items_count"]
# Catatan: "merchant_name" dan "date" di CORD-v2 sering kosong/tidak ada di semua sampel,
# sehingga field utama yang andal di-evaluate adalah total_price dan menu item count.
# Bisa di-extend setelah inspeksi awal struktur dataset.
