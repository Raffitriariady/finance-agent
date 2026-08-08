# 📋 Panduan Eksekusi: Single-Stage VLM Baseline (Untuk Validasi Murni RQ3)

File script baru [`run_vlm_only_evaluation.py`](file:///c:/Users/raffi/OneDrive/Dokumen/GitHub/finance-agent/Paper%20Acaitech/run_vlm_only_evaluation.py) telah berhasil dibuat!

---

## 🎯 Mengapa Kita Butuh Evaluasi Ini?
Diskusi kamu dengan AI sebelumnya **100% benar dan sangat tajam secara akademis**:
1. **Masalah Sebelumnya:** Membandingkan Two-Stage kita (`total_price` F1 = 0.9840) dengan angka model card (`field_f1 = 0.8737`) adalah *apples-to-oranges* (metrik & cakupan field berbeda).
2. **Solusi:** Dengan menjalankan script ini, kita menguji VLM secara **langsung (Single-Stage)** di 100 gambar CORD-v2 yang **SAMA PERSIS**, dengan parser dan metrik Precision/Recall/F1 yang **SAMA PERSIS**.
3. **Hasil:** Kita akan mendapatkan pembanding murni:
   * **VLM FT Single-Stage vs Two-Stage P5 (VLM FT + Gemma4 E4B)**
   * **VLM Base Single-Stage vs Two-Stage P8 (VLM Base + Gemma4 E4B)**
   * **VLM Generic Single-Stage vs Two-Stage P2**

---

## 🚀 Cara Menjalankannya di PC Lab

Di PC Lab (tempat GPU RTX 4070 Ti / Ollama menyala):

1. **Pull perubahan terbaru dari GitHub:**
   ```powershell
   git pull origin main
   ```

2. **Jalankan script evaluasi VLM-only:**
   ```powershell
   python "Paper Acaitech\run_vlm_only_evaluation.py"
   ```
   *(Estimasi waktu: ~5-10 menit untuk 3 VLM × 100 gambar karena hanya 1 tahap tanpa overhead LLM).*

3. **Cek / Print Ulang Hasil (kapanpun tanpa run ulang):**
   ```powershell
   python "Paper Acaitech\run_vlm_only_evaluation.py" --report-only
   ```

4. **Kirim hasil kembali ke laptop:**
   ```powershell
   git add eval_results/vlm_only_accuracy_progress.jsonl
   git commit -m "Add single-stage VLM baseline results for RQ3"
   git push origin main
   ```

---

## 📊 Apa yang Akan Kita Dapatkan?
Setelah kamu jalankan, script akan langsung mencetak tabel perbandingan seperti ini di terminal:

```text
Model VLM (Single-Stage)                      | Overall F1 | Total F1   | Count F1   | Avg Latency
-----------------------------------------------------------------------------------------------
hf.co/ratlinghitman/qwen3vl-4b-receipt-ext... | 0.8xxx     | 0.8xxx     | 0.8xxx     | 1.12s
hf.co/Qwen/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M   | 0.7xxx     | 0.7xxx     | 0.7xxx     | 1.05s
qwen2.5vl                                     | 0.6xxx     | 0.6xxx     | 0.6xxx     | 1.85s
```

Begitu data ini kamu push dan pull ke laptop ini, kita tinggal masukkan angka-angka asli ini ke Section IV & V.D di paper untuk mengunci RQ3 menjadi **tak terbantahkan**! 🚀
