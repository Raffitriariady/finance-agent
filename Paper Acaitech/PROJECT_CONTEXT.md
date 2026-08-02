# PROJECT CONTEXT — LLM Receipt Pipeline Evaluation

> File ini untuk membantu AI coding agent (Antigravity/Codex) memahami konteks project sebelum membantu development lebih lanjut. Baca seluruh file ini dulu sebelum membuat perubahan kode.

---

## 🎯 Tujuan Project (Dua Lapisan)

Project ini punya **dua tujuan yang berjalan bersamaan**, dan keduanya penting untuk dipahami agar tidak salah prioritas:

1. **Lapisan produk:** Bot Telegram untuk pencatatan keuangan otomatis — user kirim foto resi, bot mengekstrak data (nama merchant, tanggal, nominal, kategori) dan mencatatnya.
2. **Lapisan penelitian (prioritas saat ini):** Paper akademik untuk submission ke **ICAITech 2026** (conference AI, deadline **12 Agustus 2026**), yang menganalisis performa & akurasi pipeline 2-model LLM (vision + text) yang dipakai bot ini pada commodity hardware.

**PENTING:** Untuk kebutuhan paper, fokus development **BUKAN** membuat bot production-ready yang sempurna — fokusnya adalah membuat **pipeline eksperimen yang bisa diukur secara andal dan berulang**. Ketidaksempurnaan bot (UX, response time end-to-end, crash handling) tidak relevan untuk paper selama pipeline inti (pemanggilan model) bisa diisolasi dan diukur dengan bersih.

---

## 🧩 Arsitektur Pipeline

```
Foto resi (input)
      │
      ▼
┌─────────────────────┐
│ Model 1: Qwen2.5-VL │  ← membaca gambar, ekstrak teks/data mentah
│ (via Ollama)        │
└─────────────────────┘
      │
      ▼
┌─────────────────────────────┐
│ Model 2: Qwen2.5-Instruct   │  ← kategorisasi & strukturisasi data
│ ATAU model alternatif       │     (SEDANG DIBANDINGKAN — lihat di bawah)
│ (via Ollama)                │
└─────────────────────────────┘
      │
      ▼
Data terstruktur (JSON): merchant_name, date, total_amount, category
```

Kedua model dijalankan **lokal via Ollama**, bukan API cloud. Ini penting untuk narasi paper (commodity hardware, tanpa biaya sewa API pihak ketiga).

---

## 🔬 Variabel Penelitian yang Sedang Diuji

- **Independen (yang dibandingkan):** Model 2 (tahap kategorisasi) — kandidat: `qwen2.5:instruct` vs alternatif lain (lihat `eval_config.py` untuk daftar terkini)
- **Tetap/konstan:** Model 1 (`qwen2.5-vl`) — tidak diganti-ganti, jadi baseline tahap ekstraksi gambar
- **Metrik kecepatan:** TPS (tokens/detik), TTFT (time to first token), VRAM usage delta
- **Metrik akurasi:** Precision, Recall, F1-score per field ekstraksi, dibanding ground truth manual

---

## 📁 Struktur File Evaluasi (Sudah Dibuat, Terpisah dari Kode Bot)

```
project-root/
├── (kode bot Telegram yang sudah ada — JANGAN diubah untuk keperluan eval)
├── eval_config.py                    # konfigurasi model, path, field yang dievaluasi
├── eval_metrics.py                   # fungsi ukur TPS/TTFT/VRAM + hitung P/R/F1
├── run_evaluation.py                 # script utama — jalankan ini untuk eksperimen
└── eval_data/
    ├── images/                       # 🔧 PERLU DIISI: 30-50 foto resi
    └── ground_truth.json             # 🔧 PERLU DIISI: anotasi manual per foto
```

**Prinsip desain penting:** `run_evaluation.py` **sengaja tidak menyentuh kode Telegram sama sekali** (tidak ada webhook, polling, session handling). Ini murni memanggil model langsung dari folder gambar sebagai script batch — supaya bug/instability di sisi bot Telegram tidak mengganggu proses pengumpulan data eksperimen.

---

## ✅ Yang Sudah Selesai

- [x] Bot Telegram fungsional (fitur pencatatan + baca resi) — ada trial-error tapi cukup jalan
- [x] Kerangka script evaluasi (`eval_config.py`, `eval_metrics.py`, `run_evaluation.py`) dibuat
- [x] Fungsi pengukuran TPS/TTFT/VRAM (`measure_ollama_call`) sudah siap pakai
- [x] Fungsi hitung Precision/Recall/F1 (`compute_prf1`) sudah siap pakai

## 🔧 Yang Masih Perlu Dikerjakan (Prioritas Berurutan)

1. **[PRIORITAS 1] Isi 3 fungsi `TODO` di `run_evaluation.py`:**
   - `extract_receipt_raw()` — copy logika pemanggilan Qwen2.5-VL dari kode bot yang sudah ada (jangan tulis ulang prompt dari nol)
   - `categorize_receipt()` — copy logika pemanggilan model tahap 2 dari kode bot
   - `parse_json_from_response()` — sesuaikan kalau format output model ada teks tambahan sebelum/sesudah JSON

2. **[PRIORITAS 2] Siapkan dataset evaluasi:**
   - Kumpulkan 30-50 foto resi nyata (variasi: minimarket, restoran, tulisan tangan vs cetak, kualitas foto beragam)
   - Isi `eval_data/ground_truth.json` secara manual — field wajib: `merchant_name`, `date`, `total_amount`, `category` (sesuai `FIELDS_TO_EVALUATE` di config)

3. **[PRIORITAS 3] Finalisasi daftar model 2 yang dibandingkan:**
   - Update `TEXT_MODELS` di `eval_config.py` dengan nama tag Ollama yang benar (`ollama list` untuk cek nama persis)

4. **Jalankan `python run_evaluation.py`** dan cek output di `eval_results/`

5. **Analisis hasil** — buat visualisasi sederhana (bar chart TPS vs F1 per model) untuk bagian Results paper

---

## ⚠️ Batasan & Hal yang Perlu Diperhatikan Coding Agent

- **Jangan refactor kode bot Telegram** untuk kebutuhan evaluasi — biarkan terpisah. Kalau perlu reuse logika, **copy fungsinya**, jangan import langsung dari modul bot (supaya evaluasi tidak ikut rusak kalau ada perubahan di sisi bot).
- **Ollama harus sudah running** (`ollama serve` atau service aktif) sebelum `run_evaluation.py` dijalankan.
- **Environment saat ini ada dua:** laptop pribadi (GTX 1650 Ti, 4GB VRAM — cuma untuk testing skrip dengan model kecil) dan Lab RIS (RTX 4070 Ti, 32GB VRAM — untuk eksperimen final yang datanya dipakai di paper). Pastikan hasil final diambil dari Lab RIS, bukan laptop pribadi.
- **Deadline ketat:** submission paper 12 Agustus 2026. Prioritaskan fungsi yang membuat eksperimen JALAN dan menghasilkan data, bukan optimasi kode atau fitur tambahan bot.
- **Kalau ekstraksi model gagal/salah** — itu BUKAN bug yang harus selalu diperbaiki. Kegagalan ekstraksi adalah bagian dari data penelitian (masuk hitungan False Negative/False Positive di F1). Jangan menghabiskan waktu "memperbaiki" akurasi model kecuali ada bug jelas di kode parsing.

---

## 📚 Konteks Akademik Singkat (Kalau Perlu Bantu Bagian Penulisan)

Paper berjudul kerja: *"Performance and Accuracy Analysis of Quantized Vision-Language and Language Models for Automated Receipt-Based Expense Recording on Commodity Hardware"* — untuk ICAITech 2026, ditulis dalam Bahasa Inggris. Research gap: belum ada studi yang mengevaluasi pipeline multi-model (vision + text) secara gabungan dari sisi kecepatan DAN akurasi, pada commodity hardware, untuk task document understanding (ekstraksi resi) yang riil dipakai.
