# PROMPT UNTUK AGENTIC CODING — Update Script Evaluasi Pipeline Resi

> Copy-paste seluruh isi file ini sebagai instruksi ke Antigravity/Codex.

---

## KONTEKS

Saya sedang mengerjakan paper riset (deadline 12 Agustus 2026) yang mengevaluasi **6 kombinasi pipeline VLM+LLM** untuk ekstraksi data resi. Saya sudah punya kerangka script (`eval_config.py`, `eval_metrics.py`, `run_evaluation.py`) dari iterasi sebelumnya, tapi perlu di-update signifikan untuk:

1. Load dataset dari **HuggingFace** (bukan folder gambar lokal lagi)
2. Mendukung **6 kombinasi pipeline** (2 VLM × 3 LLM), bukan 1-2 model saja
3. **Resumable/checkpoint** — karena eksperimen dijalankan remote (SSH/TeamViewer ke PC lab), koneksi bisa putus di tengah jalan. Kalau script berhenti, saat dijalankan ulang harus lanjut dari yang belum selesai, BUKAN mulai dari nol.
4. Dua mode evaluasi terpisah: **accuracy pass** (akurasi ekstraksi) dan **speed pass** (kecepatan inferensi) — karena kebutuhan sampling datanya beda (dijelaskan di bawah)

---

## 1. DATASET

Gunakan HuggingFace `datasets` library:

```python
from datasets import load_dataset
ds = load_dataset("naver-clova-ix/cord-v2")
```

**PENTING — lakukan ini SEBELUM menulis logika parsing:**
Jalankan dan print struktur 1-2 sample dari `ds["test"]` untuk melihat field yang tersedia (biasanya ada kolom `image` dan `ground_truth`, di mana `ground_truth` berisi string JSON dengan struktur nested seperti `gt_parse` yang memuat item menu, subtotal, total, dll — tapi **verifikasi dulu struktur aslinya**, jangan asumsi field name tanpa cek langsung). Gunakan split `ds["test"]` untuk evaluasi (jangan train/validation).

Field yang perlu diekstrak dan dibandingkan ke ground truth (sesuaikan nama field sebenarnya setelah inspeksi struktur data):
- Nama merchant/toko (kalau tersedia di schema CORD)
- Total harga (`total.total_price` atau setara)
- Tanggal (kalau tersedia)
- Item-item menu (nama & harga per item, kalau ingin granular)

Simpan hasil load dataset ke cache lokal supaya tidak perlu download ulang setiap kali script dijalankan.

---

## 2. KONFIGURASI 6 PIPELINE

Update `eval_config.py` agar mendukung struktur berikut:

```python
VLM_MODELS = [
    {"name": "qwen2.5-vl:7b", "type": "generic"},       # zero-shot generic
    {"name": "qwen3-vl-cord:4b", "type": "finetuned"},  # sudah di-fine-tune di CORD-v2 oleh pihak lain
]

TEXT_MODELS = [
    "qwen2.5:14b-instruct",
    "gemma3:4b",
    "llama3.1:8b",
]

# Hasil: 2 x 3 = 6 kombinasi pipeline, masing-masing diberi ID unik
# contoh ID: "qwen2.5-vl_qwen2.5-instruct", "qwen3-vl-cord_gemma3", dst.
```

Semua model diakses via **Ollama** (jalan lokal), sesuai environment yang sudah di-setup di Lab RIS. Kalau nama tag Ollama untuk Qwen3-VL fine-tuned versi CORD berbeda dari contoh di atas, sesuaikan dengan nama sebenarnya (cek `ollama list`).

---

## 3. DUA MODE EVALUASI (PENTING — JANGAN DIGABUNG)

### Mode A — `--mode accuracy`
- Jalankan **1 kali per gambar** untuk **SEMUA 100 sampel** test set, untuk **setiap 6 kombinasi** (total 600 pipeline run)
- **WAJIB pakai `temperature=0`** (atau parameter deterministic setara) di setiap pemanggilan model — supaya hasil reproducible, karena ini untuk mengukur akurasi, bukan variasi output
- Simpan hasil ekstraksi tiap gambar + hitung Precision/Recall/F1 per field per kombinasi (reuse logika `compute_prf1` dari `eval_metrics.py` yang sudah ada)

### Mode B — `--mode speed`
- Jalankan pada **subset 15-20 gambar saja** (bisa random sample dari test set, fix seed supaya konsisten)
- Ulangi **3 kali (repetisi)** per gambar per kombinasi — untuk dapat rata-rata TPS/TTFT/VRAM yang stabil
- Temperature boleh default (tidak perlu 0, karena ini fokus ukur kecepatan bukan akurasi)
- Reuse fungsi `measure_ollama_call` dari `eval_metrics.py` yang sudah ada untuk ambil TPS/TTFT/VRAM

Script dijalankan seperti ini dari terminal:
```bash
python run_evaluation.py --mode accuracy
python run_evaluation.py --mode speed
```

---

## 4. CHECKPOINTING / RESUMABLE (WAJIB)

Karena koneksi remote ke PC lab bisa putus:

- Setiap selesai memproses 1 (gambar × kombinasi), **langsung append hasilnya ke file CSV/JSONL** — jangan simpan semua di memori dan tulis di akhir program
- Sebelum memproses sebuah (gambar × kombinasi), **cek dulu apakah kombinasi itu sudah pernah selesai diproses** (baca file output yang sudah ada) — kalau sudah ada, **skip**, lanjut ke berikutnya
- Kalau script dijalankan ulang setelah terhenti di tengah jalan, otomatis lanjut dari yang belum selesai tanpa perlu diatur manual

Contoh pendekatan sederhana: gunakan file `eval_results/accuracy_progress.jsonl` dan `eval_results/speed_progress.jsonl` — setiap baris adalah 1 record hasil, sebelum proses cek apakah kombinasi `(image_id, vlm, text_model)` sudah ada di file tersebut.

---

## 5. FILE YANG PERLU DIUPDATE

- `eval_config.py` — ganti struktur config sesuai 6 kombinasi di atas, ganti path dataset lokal jadi loader HuggingFace
- `eval_metrics.py` — logika TPS/TTFT/VRAM dan compute_prf1 **kemungkinan besar tetap reusable**, cek dulu apakah masih kompatibel sebelum menulis ulang
- `run_evaluation.py` — perlu restrukturisasi signifikan: loop 6 kombinasi, dua mode (accuracy/speed), checkpointing, load dataset dari HuggingFace bukan folder lokal
- Fungsi pemanggilan VLM dan LLM yang sudah ada dari bot Telegram (`extract_receipt_raw`, `categorize_receipt`) — **reuse logikanya**, tinggal disesuaikan agar bisa menerima parameter nama model secara dinamis (karena sekarang ada 2 VLM dan 3 LLM yang harus bisa dipanggil bergantian, bukan hardcoded 1 model)

---

## 6. KRITERIA SUKSES (CARA VERIFIKASI)

- [ ] `python run_evaluation.py --mode accuracy` bisa dijalankan, memproses beberapa gambar dulu (misal batasi ke 5 gambar dulu untuk testing), lalu berhasil dihentikan paksa (Ctrl+C) dan dijalankan ulang — hasilnya melanjutkan, bukan mengulang dari gambar pertama
- [ ] Output akhir `--mode accuracy` menghasilkan tabel ringkasan Precision/Recall/F1 per 6 kombinasi
- [ ] Output akhir `--mode speed` menghasilkan tabel ringkasan rata-rata TPS/TTFT/VRAM per 6 kombinasi
- [ ] Print struktur dataset CORD-v2 ke terminal di awal eksekusi (sebagai sanity check field yang dipakai benar)

---

## CATATAN TAMBAHAN

- **Jangan jalankan full 100 sampel × 6 kombinasi dulu.** Sebelum full run, uji dengan 5 gambar × 6 kombinasi dulu untuk memastikan semua kombinasi jalan tanpa error (terutama cek apakah format output tiap text LLM konsisten bisa di-parse jadi JSON — model berbeda kadang beda gaya output).
- Waktu sangat terbatas (deadline 12 Agustus) — prioritaskan script yang **jalan dan menghasilkan data**, bukan kode yang paling elegan/optimal.
