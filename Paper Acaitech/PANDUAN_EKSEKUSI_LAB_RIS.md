# 📋 PANDUAN LENGKAP EKSEKUSI REVISI DI PC LAB RIS (JALAN 1)
### Paper: "Performance and Accuracy Analysis of Quantized VLM-LLM Pipelines for Automated Receipt Extraction on Commodity Hardware"

Panduan ini disusun untuk menjalankan pengujian revisi di PC Lab RIS (NVIDIA GeForce RTX 4070 Ti 12GB). Melalui **Jalan 1**, kita mengevaluasi tidak hanya total harga dan jumlah baris, tetapi juga **konten teks nama barang (`item_names`)** agar selaras dengan ground truth CORD-v2 dan menjawab tuntas kritik Reviewer 1, 2, dan 3.

Total estimasi waktu eksekusi jika menjalankan seluruhnya adalah **sekitar 1 jam 10 menit**.

---

## 🎯 3 Eksperimen yang Dijalankan di Lab RIS

1. **Eksperimen 1: Uji Single-Stage Qwen2.5-VL 7B dengan Prompt JSON Ketat (Menjawab Reviewer 2)**
   * **Tujuan:** Memperoleh akurasi riil model Generic 7B saat diberi instruksi JSON yang sama persis dengan model FT.
   * **Durasi:** ~5–8 menit (100 gambar).
   * **Script:** `Paper Acaitech/lab_eval_generic_vlm_json.py`

2. **Eksperimen 2: Re-run Speed & VRAM Benchmark 9 Pipeline (Menjawab Reviewer 1, 2, & 3)**
   * **Tujuan:** Mengukur VRAM Peak riil via `nvidia-smi`, memisahkan Cold-Start vs Warm-Start, dan VRAM Flush untuk menghapus artefak P9 0.01 detik.
   * **Durasi:** ~15–20 menit (20 gambar $\times$ 3 repetisi per pipeline).
   * **Script:** `Paper Acaitech/lab_rerun_speed_vram_benchmark.py`

3. **Eksperimen 3: Two-Stage Evaluation dengan NAMA ITEM / `item_names` (Menjawab Reviewer 1 & 3)**
   * **Tujuan:** LLM Stage 2 mengekstrak `total_price`, `menu_items_count`, dan **seluruh daftar nama barang (`item_names`)**. Dievaluasi langsung terhadap `gt_parse.menu[*].nm` CORD-v2.
   * **Durasi:** ~40–50 menit (9 pipeline $\times$ 100 gambar — hanya memproses teks Stage 1 yang sudah ada).
   * **Script:** `Paper Acaitech/lab_run_stage2_item_names.py`

---

## 🛠️ LANGKAH 1: Persiapan di PC Lab RIS

### 1.1 Sinkronisasi Kode ke PC Lab
Buka terminal di folder project di PC Lab:
```bash
git pull origin main
```
*(Atau copy folder `Paper Acaitech` dan `eval_results` via flashdisk/OneDrive).*

### 1.2 Masuk Folder & Aktifkan Python Environment Lab
```bash
cd C:\Users\raffi\OneDrive\Dokumen\GitHub\finance-agent
# Aktifkan virtual environment yang biasa dipakai:
.\venv\Scripts\activate
```

### 1.3 Pastikan Ollama Berjalan
```bash
ollama list
```
Pastikan 6 model terdaftar:
* `qwen2.5vl`
* `hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf`
* `hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M`
* `qwen2.5:14b`
* `gemma4:e4b`
* `llama3.1:8b`

---

## 🚀 LANGKAH 2: Menjalankan Eksperimen via Master Runner

Cukup jalankan satu perintah ini di terminal PC Lab:
```bash
python "Paper Acaitech/run_all_lab_revisions.py"
```

Akan muncul menu:
```
================================================================================
      🏛️  ICAITECH MAJOR REVISION — LAB RIS MASTER RUNNER
================================================================================
 Workstation Target: NVIDIA RTX 4070 Ti (12GB VRAM), Ollama Runtime
================================================================================

📋 PILIHAN EKSPERIMEN:
  1. Jalankan Evaluasi Qwen2.5-VL 7B (Strict JSON Prompt)     [~5-8 menit]
  2. Jalankan Re-run Speed & VRAM Benchmark (9 Pipeline)       [~15-20 menit]
  3. Jalankan Evaluasi Two-Stage dengan NAMA ITEM (9 Pipeline) [~40-50 menit]
  4. Jalankan SEMUA Eksperimen Sekaligus (1, 2, dan 3)        [~1 jam 10 menit]
  5. Cek Ulang Status Sistem (GPU & Ollama)
  6. Keluar

Masukkan nomor pilihan [1-6]: 
```

### Rekomendasi Pilihan:
* **Ketik `4` lalu ENTER untuk menjalankan semuanya otomatis secara berurutan.**
* Atau kamu bisa menjalankan satu per satu (misal nomor `1` dulu, lalu `2`, lalu `3`).
* *Fitur Aman:* Setiap skrip memiliki **checkpointing otomatis** — jika laptop/PC sleep atau terputus, kamu tinggal jalankan lagi dan proses akan otomatis melanjutkan dari sampel terakhir.

---

## 📁 LANGKAH 3: Berkas Output yang Dihasilkan

Setelah selesai, kamu akan mendapatkan file data baru:
1. `eval_results/pinned_stage1/stage1_outputs_qwen2.5vl_strict_json.jsonl`
2. `eval_results/final_data/qwen2.5vl_strict_json_metrics.json`
3. `eval_results/speed_benchmark_vram_rerun.jsonl`
4. `eval_results/final_data/table3_speed_vram_rerun.json`
5. `eval_results/pinned_twostage_item_names_progress.jsonl`
6. `eval_results/final_data/table2_twostage_item_names.json` (memuat F1 nama barang per pipeline!)

---

## 💾 LANGKAH 4: Simpan Data & Commit

Setelah selesai di lab:
```bash
git add eval_results/
git commit -m "feat: complete all lab experiments including item names evaluation"
git push origin main
```

Selesai! Data tersebut akan langsung kita gunakan untuk memperbarui Tabel I, II, dan III pada naskah paper final.
