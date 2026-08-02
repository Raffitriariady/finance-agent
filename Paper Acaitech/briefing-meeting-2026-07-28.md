# 📋 Briefing Meeting Dosen Penelitian
**Tanggal:** Senin, 28 Juli 2026, Pukul 19:00 WIB  
**Mahasiswa:** Raffi — Teknik Informatika, Fasilkom Unsri, Semester 6  
**Target Submission:** ICAITech 2026 — Deadline **12 Agustus 2026**

---

## 1. Topik Riset

### Judul Kerja
> **"Performance and Accuracy Analysis of Quantized Vision-Language and Language Models for Automated Receipt-Based Expense Recording on Commodity Hardware"**

### Ringkasan Satu Paragraf
Penelitian ini mengevaluasi pipeline 2-tahap berbasis LLM (Vision-Language Model + Text Language Model) untuk otomasi pencatatan keuangan dari foto resi pada commodity hardware. Pipeline ini sudah diimplementasikan sebagai bot Telegram fungsional yang berjalan sepenuhnya lokal via Ollama tanpa API cloud. Kami mengukur trade-off antara kecepatan inferensi (TPS, TTFT, VRAM) dan akurasi ekstraksi (Precision, Recall, F1-score) menggunakan dataset benchmark publik CORD-v2, serta membandingkan performa generic VLM vs fine-tuned VLM dan beberapa kandidat model teks.

---

## 2. Latar Belakang & Research Gap

- **Konteks:** LLM open-source terkuantisasi (4-bit) sudah memungkinkan inferensi di GPU konsumer, namun belum banyak studi yang mengevaluasi pipeline **multi-model** (vision + text) secara gabungan dari sisi kecepatan DAN akurasi pada commodity hardware.
- **Relevansi praktis:** Data keuangan bersifat sensitif → inferensi lokal (tanpa kirim ke cloud) memberikan keunggulan privasi dan eliminasi biaya API.
- **Gap:** Studi serupa (Husom et al., 2025) mengevaluasi multi-model Ollama pada edge device, tetapi bukan untuk task document understanding (ekstraksi resi) dan tidak membandingkan generic vs fine-tuned VLM.

---

## 3. Temuan Baru (Sejak Pertemuan Terakhir)

### 3.1 Dataset CORD-v2
| Aspek | Detail |
|---|---|
| Nama | CORD-v2 (Consolidated Receipt Dataset) |
| Pembuat | NAVER CLOVA AI |
| Sumber | https://huggingface.co/datasets/naver-clova-ix/cord-v2 |
| Bahasa | **Indonesia** 🇮🇩 — dari toko & restoran Indonesia |
| Ukuran | ~11.000 gambar resi (train/validation/test split) |
| Anotasi | Multi-level semantic labels (menu items, harga, qty, subtotal, pajak, total) |
| Lisensi | CC-BY-4.0 (bebas digunakan untuk riset & publikasi) |
| Status | Benchmark standar industri — dipakai oleh model Donut (NAVER) |

**Keunggulan:** Dataset publik dan reproducible — jauh lebih kredibel secara akademis dibandingkan dataset buatan sendiri (30-50 foto). Peneliti lain bisa mereproduksi eksperimen kami.

### 3.2 Model Fine-tuned untuk Ekstraksi Resi
| Aspek | Detail |
|---|---|
| Nama | qwen3vl-4b-receipt-extraction-gguf |
| Pembuat | ratlinghitman (HuggingFace) |
| Sumber | https://huggingface.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf |
| Base Model | Qwen3-VL-4B (Alibaba Cloud) |
| Fine-tuned pada | **Dataset CORD-v2** |
| Format | GGUF — langsung kompatibel dengan Ollama |
| Parameter | 4B |

**Signifikansi:** Memungkinkan perbandingan **generic VLM (zero-shot)** vs **fine-tuned VLM (task-specific)** — dimensi riset yang memperkuat kontribusi paper secara signifikan.

---

## 4. Research Questions

| # | Research Question |
|---|---|
| **RQ1** | Seberapa besar peningkatan akurasi (F1-score) model VLM yang di-fine-tune pada domain resi dibandingkan generic VLM zero-shot, pada commodity hardware? |
| **RQ2** | Apa trade-off kecepatan (TPS, TTFT) vs akurasi pada pipeline 2-tahap (VLM + LLM) dibandingkan VLM single-stage, untuk berbagai ukuran model? |
| **RQ3** | Berapa kombinasi model minimum yang memenuhi threshold akurasi ≥ 85% F1 dan latensi < 10 detik per resi untuk deployment praktis? |

---

## 5. Desain Eksperimen

### 5.1 Arsitektur Pipeline

```
Foto Resi (CORD-v2 test set)
       │
       ▼
┌──────────────────────────────┐
│ Tahap 1: Vision-Language Model│  ← Membaca gambar → output teks/JSON mentah
│ (DIBANDINGKAN: 2 kandidat)   │
└──────────────────────────────┘
       │
       ▼
┌──────────────────────────────┐
│ Tahap 2: Text Language Model  │  ← Kategorisasi & strukturisasi data
│ (DIBANDINGKAN: 4 kandidat)   │
└──────────────────────────────┘
       │
       ▼
Data terstruktur (JSON): merchant, date, items, total, category
       │
       ▼
Evaluasi vs Ground Truth CORD-v2 → Precision / Recall / F1
```

### 5.2 Model yang Dibandingkan

#### Tahap 1 — Vision-Language Model (Variabel Utama)

| ID | Model | Tipe | Parameter | Deskripsi |
|----|-------|------|-----------|-----------|
| V1 | `qwen2.5vl:3b` | Generic VLM | 3B | Baseline — model generik tanpa training resi |
| V2 | `qwen3vl-4b-receipt-extraction` | Fine-tuned VLM | 4B | Di-training pada CORD-v2 — spesifik resi Indonesia |

#### Tahap 2 — Text Language Model (Kategorisasi)

| ID | Model | Keluarga | Parameter |
|----|-------|----------|-----------|
| T1 | `qwen2.5:7b-instruct` | Qwen (Alibaba) | 7B |
| T2 | `qwen3.5:9b` | Qwen Reasoning | 9B |
| T3 | `gemma3:4b` | Google DeepMind | 4B |
| T4 | `phi4-mini` | Microsoft | ~3.8B |

**Total kombinasi:** 2 × 4 = **8 konfigurasi pipeline** yang dievaluasi.

### 5.3 Metrik Evaluasi

| Kategori | Metrik | Keterangan |
|----------|--------|------------|
| **Kecepatan** | TPS (tokens/detik) | Kecepatan generasi output |
| | TTFT (time to first token) | Latensi respons awal |
| | VRAM usage delta | Konsumsi memori GPU |
| | Total latency | Waktu end-to-end per resi |
| **Akurasi** | Precision | Ketepatan field yang diekstrak |
| | Recall | Kelengkapan field yang diekstrak |
| | F1-score | Harmonik mean P & R |

**Field yang dievaluasi:** merchant_name, date, total_amount, line items (nama + harga)

### 5.4 Hardware & Environment

| Komponen | Spesifikasi |
|----------|------------|
| CPU | Intel Core i9-12900K (Gen 12) |
| GPU | **NVIDIA RTX 4070 Ti** (12 GB VRAM) |
| RAM | 32 GB |
| OS | Windows |
| Runtime | **Ollama** (inferensi lokal, model terkuantisasi GGUF/Q4) |
| Lokasi | Lab RIS, Fasilkom Unsri (akses remote) |

---

## 6. Kontribusi yang Diharapkan

1. **Trade-off analysis:** Kurva speed vs accuracy untuk pipeline multi-model VLM+LLM pada GPU konsumer — data empiris yang belum ada di literatur.
2. **Generic vs Fine-tuned VLM:** Perbandingan langsung performa dan kecepatan model generik vs domain-specific pada commodity hardware.
3. **Practical deployment guideline:** Rekomendasi kombinasi model minimum yang layak untuk deployment riil (threshold F1 ≥ 85%, latensi < 10 detik).

---

## 7. Referensi Utama (6 Paper)

| # | Paper | Venue | Fungsi dalam Paper Kami |
|---|-------|-------|------------------------|
| 1 | QLoRA (Dettmers et al., 2023) | NeurIPS | Justifikasi kuantisasi NF4 pada model lokal |
| 2 | vLLM/PagedAttention (Kwon et al., 2023) | SOSP | Definisi formal TPS & manajemen memori inferensi |
| 3 | PowerInfer (Song et al., 2023) | SOSP | Konteks inferensi di GPU commodity/konsumer |
| 4 | HELM (Liang et al., 2023) | TMLR | Justifikasi evaluasi gabungan speed + kualitas |
| 5 | Survey on LLM Evaluation (Chang et al., 2023) | ACM TIST | Peta besar metode evaluasi LLM |
| 6 | Sustainable LLM Inference for Edge AI (Husom et al., 2025) | ACM ToIoT | **Blueprint metodologi paling dekat** |

**Rujukan model (bukan teori):**
- Qwen2.5-VL Technical Report (Bai et al., arXiv:2502.13923, Alibaba Qwen Team, 2025)

---

## 8. Timeline Kerja

| Minggu | Periode | Kegiatan |
|--------|---------|----------|
| **1** ✅ | 21–27 Jul | Formalisasi rencana, draft Abstract/Introduction, identifikasi dataset & model |
| **2** 🔄 | **28 Jul–3 Agu** | Download CORD-v2, mapping ground truth, import model GGUF ke Ollama, jalankan eksperimen di Lab RIS |
| **3** | 4–12 Agu | Analisis hasil, visualisasi (bar chart TPS vs F1), tulis paper lengkap (IEEE template), revisi, **submit** |

---

## 9. Yang Perlu Dikonfirmasi di Meeting Ini

1. ✅ **Persetujuan topik:** Apakah arah riset ini (pipeline multi-model VLM+LLM untuk ekstraksi resi pada commodity hardware) disetujui?
2. 📋 **Feedback desain eksperimen:** Apakah 8 konfigurasi pipeline (2 VLM × 4 LLM) sudah cukup, atau perlu ditambah/dikurangi?
3. 📊 **Dataset CORD-v2:** Apakah menggunakan dataset publik (bukan buatan sendiri) dapat diterima untuk paper ini?
4. 🤝 **Overlap dengan tim:** Apakah ada anggota tim lain yang juga submit ke ICAITech dengan topik serupa yang perlu dihindari?
5. 📝 **Bahasa paper:** Dikonfirmasi Bahasa Inggris (IEEE technical sponsor)?

---

## 10. Status Terkini

### Sudah Selesai ✅
- Bot Telegram fungsional (fitur pencatatan + baca resi via LLM)
- Draft Abstract & Introduction (Bahasa Inggris)
- Kerangka script evaluasi (eval_config.py, eval_metrics.py, run_evaluation.py)
- Identifikasi dataset CORD-v2 + model fine-tuned
- 6 referensi peer-reviewed + 1 rujukan model

### Sedang Dikerjakan 🔄
- Download & mapping CORD-v2 ke format evaluasi
- Import model GGUF ke Ollama
- Finalisasi daftar model yang dibandingkan

### Belum Dimulai ⬜
- Eksperimen pengukuran di Lab RIS
- Penulisan paper lengkap (Methodology → Results → Discussion → Conclusion)
- Submit ke ICAITech

---

*Dokumen ini disiapkan untuk meeting dengan dosen penelitian, Senin 28 Juli 2026.*
