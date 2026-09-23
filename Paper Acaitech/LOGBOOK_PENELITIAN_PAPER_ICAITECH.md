# 📖 LOGBOOK PENELITIAN PAPER ICAITECH 2026 & RISET DISTRIBUTED LLM
**Peneliti:** Raffi Triariady  
**Jurusan:** Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya  
**Konteks Akademik:** Tugas Akhir (Skripsi) & Publikasi Konferensi Internasional IEEE ICAITECH 2026  
**Tanggal Dibuat:** 23 September 2026  
**Versi:** 2.0 (Pembaruan Pasca Revisi Reviewer ICAITECH & Integrasi Riset Distributed RAGAS)  

---

## 🎯 PANDUAN CEPAT UNTUK AI AGENT (BACA INI DULU!)

Jika Anda adalah AI Agent baru yang melanjutkan sesi dengan Raffi, berikut adalah **peta konteks menyeluruh**:

1. **Raffi mengerjakan dua misi riset yang saling terhubung:**
   * **Misi Utama (Tugas Akhir / Paper):** Paper ilmiah untuk **ICAITECH 2026** (IEEE technical co-sponsored conference) berjudul perbandingan evaluasi model **VLM single-stage vs Two-stage (VLM + LLM)** untuk ekstraksi dokumen resi keuangan pada batasan hardware *consumer edge* (VRAM 12GB).
   * **Misi Dosen (Riset Lab RIS):** Benchmark performa inferensi **LLM Terdistribusi** multi-PC di Lab RIS (menggunakan **llama.cpp RPC** dan **vLLM Ray**), yang kini diperluas dengan pengujian **RAGAS Faithfulness & Deteksi Halusinasi** menggunakan dataset **StratRAG**.

2. **Peta Repositori:**
   * **`finance-agent/`**: Repositori bot keuangan personal (Telegram Bot + ReAct Agent + SQLite).
   * **`finance-agent/Paper Acaitech/`**: **PUSAT DOKUMEN PAPER ICAITECH**. Di sinilah draf paper final (`PAPER_ICAITECH_REVISED_DRAFT.md`), tanggapan reviewer (`AUTHOR_RESPONSE_LETTER.md`), script evaluasi CORD-v2, dan gambar grafik berada.
   * **`llm-distributed-benchmark/`**: **PUSAT BENCHMARK DISTRIBUSI LAB**. Di sinilah script inferensi multi-node (`benchmark/`), monitoring VRAM worker, dan modul evaluasi RAGAS (`benchmark/run_ragas_inference_benchmark.py` & `ragas_eval/`) berada.
   * **`Test_LLM/`**: Workspace lokal sederhana untuk tugas demo chatbot kampus (jangan gunakan untuk riset berat).

3. **Status Paper Terkini (Per 21–23 September 2026):**
   * Review dari ICAITECH 2026 telah diterima dengan **10 poin revisi mayor/minor**.
   * Seluruh eksperimen perbaikan telah selesai dijalankan di Lab RIS (penambahan field `item_names`, audit Llama 3.1, benchmark ulang latensi dengan VRAM flush, fair-prompt generic VLM).
   * Dokumen `AUTHOR_RESPONSE_LETTER.md` dan `PAPER_ICAITECH_REVISED_DRAFT.md` telah selesai disusun rapi dan siap difinalisasi.

---

## 🏛️ BAGIAN 1: PAPER ICAITECH 2026 (MISI TUGAS AKHIR)

### 1.1 Identitas & Profil Konferensi
* **Target Konferensi:** The 2nd International Conference on Artificial Intelligence and Technological Solutions (ICAITECH 2026).
* **Afiliasi:** Diselenggarakan oleh Fasilkom Universitas Sriwijaya, disponsori teknis oleh IEEE Indonesia Section (terindeks IEEE Xplore / Scopus).
* **Kebijakan Akademik Unsri:** Publikasi conference paper tingkat internasional menggugurkan kewajiban ujian sidang skripsi formal (skripsi tetap disusun berbasis paper).

### 1.2 Topik & Kontribusi Ilmiah Paper
* **Judul Inti:** *Comparative Evaluation of Native Vision-Language Models and Two-Stage VLM-LLM Pipelines for Structured Financial Document Information Extraction on Resource-Constrained Edge Hardware*.
* **Dataset Benchmark:** CORD-v2 (Consolidated Receipt Dataset for Post-OCR Parsing) — 100 test images.
* **Pertanyaan Penelitian:**
  1. Apakah model VLM *end-to-end* yang di-*fine-tune* mengungguli arsitektur *two-stage* (OCR/Vision transcriber + LLM text parser)?
  2. Bagaimana trade-off akurasi vs latensi/VRAM pada batas hardware konsumer (12GB VRAM)?
  3. Apakah model text-only (LLM) mengalami degradasi saat menguraikan teks OCR mentah?

### 1.3 Arsitektur Model yang Diuji
1. **Single-Stage (Native VLM):**
   * **Qwen3-VL 4B Fine-Tuned** (CORD-v2 checkpoint resmi) — Akurasi terbaik (F1 ~0.87-0.90).
   * **Qwen3-VL 4B Base** (Untuned baseline).
   * **Qwen2.5-VL 7B Generic** (Zero-shot visual prompt & Strict JSON prompt).
2. **Two-Stage Pipelines (P1 s/d P9):**
   * **Stage 1 (Vision/OCR):** Qwen2.5-VL 7B mentranskripsikan teks visual resi.
   * **Stage 2 (Text Extractor):**
     * Qwen2.5 Family: 32B (P1), 14B (P2), 7B (P5).
     * Llama 3.1 Family: 70B (P4), 8B (P6).
     * DeepSeek / Gemma / Qwen alternative (P3, P7, P8, P9).

---

## ⚖️ BAGIAN 2: 10 POIN REVISI REVIEWER & HASIL PERBAIKAN FINAL

Berdasarkan `AUTHOR_RESPONSE_LETTER.md` (September 2026), berikut 10 isu krusial yang berhasil diselesaikan:

| No | Isu Reviewer | Masalah yang Dikritik | Solusi & Temuan Empiris yang Dimasukkan ke Paper |
|---|---|---|---|
| **1** | **Cakupan Evaluasi Terbatas (Reviewer 1 & 3)** | Awalnya hanya menguji 2 field (`total_price` & `menu_items_count`), dianggap kurang mewakili kapabilitas resi. | Evaluasi diperluas ke **3 field komplementer**: `total_price`, `item_names` (nama menu matched against CORD-v2 ground truth), dan `menu_items_count`. Pipeline P5 meraih F1 `total_price` 98.94% dan `item_names` 91.45%. |
| **2** | **Karakterisasi Latensi & VRAM (Reviewer 1)** | Analisis latensi belum membedakan *cold-start* (swap model) vs *warm-start*, ada anomali P9 (0.01s). | Dilakukan **re-run benchmark latensi dengan VRAM Flush eksplisit** (`ollama stop`). Anomali P9 terbukti akibat *warm residency* dari P8 dan kini terkoreksi (TTFT 0.13s). Terpetakan 2 tier: Tier Swap (>12GB VRAM, 11-13s) vs Tier Co-resident (≤12GB VRAM, 1.9-3.1s). |
| **3** | **Formulasi Metrik F1 (Reviewer 1)** | Penjelasan matematis kalkulasi F1-score kurang detail. | Ditambahkan formulasi matematika presisi di Bagian III.E untuk TP, FP, FN, algoritma normalisasi string $\text{norm}(A_i)$, dan set-overlap F1 untuk entitas `item_names`. |
| **4** | **Ketidakadilan Prompt Generic VLM (Reviewer 2)** | Generic VLM diberi prompt deskriptif prosa, sementara VLM lain diberi prompt strict JSON (F1=0.00 dianggap bias). | Dijalankan eksperimen **Fair-Prompt Generic VLM**: Qwen2.5-VL 7B diberi prompt strict JSON identik, meraih **F1 = 0.8920** [95% CI: 0.8588, 0.9252], setara dengan Qwen3-VL Base 4B. Membuktikan bahwa gap performa berasal dari fine-tuning CORD-v2, bukan ukuran model. |
| **5** | **Rehabilitasi Llama 3.1 (Reviewer 2)** | Klaim bahwa Llama 3.1 rapuh (*fragile parser*) dipertanyakan reviewer. | Dilakukan **audit menyeluruh terhadap 300 output Llama 3.1**: Terbukti 99.3% sintaks JSON valid. Penurunan nilai lama terjadi karena Llama 3.1 bersikap *semantically conservative* mengisi `null` pada `menu_items_count` (karena teks resi tidak menulis label jumlah item). Pada field `item_names`, **Llama 3.1 (P6) meraih F1 = 0.9350 (peringkat 2 terbaik secara keseluruhan)**. |
| **6** | **Perbandingan Arsitektur OCR+LLM vs Native VLM** | Kurang pembahasan komparatif teoritis antara paradigma OCR tradisional vs VLM. | Ditambahkan Bagian II.D yang membedah keunggulan & kelemahan structural spatial alignment pada native VLM vs modularitas pipeline two-stage. |
| **7** | **Protokol Reproduksibilitas (Reviewer 1)** | Detail hardware, decoding parameter, dan prompt verbatim belum lengkap. | Dibuat Tabel V di Bagian III.F berisi spesifikasi hardware lengkap, versi runtime Ollama GGUF, `temperature = 0.0`, `num_ctx = 4096`, dan template prompt verbatim Stage 1 & Stage 2. |
| **8** | **Perluasan Literatur & Referensi** | Referensi perlu diperbarui dengan paper terkini (VLM & Document AI). | Daftar pustaka diperluas menjadi **25 referensi peer-reviewed terverifikasi**, termasuk sitasi Donut, LayoutLMv3, Qwen-VL, dan CORD benchmark. |
| **9** | **Kepatuhan Format & Labeling** | Konsistensi penamaan tabel, nomor persamaan, dan format IEEE. | Seluruh penomoran tabel (Table I, II, III, IV, V) dan label metrik telah disinkronkan secara konsisten di seluruh teks. |
| **10**| **Kepatuhan Double-Blind Review** | Reviewer meminta pembersihan identitas penulis pada naskah revisi. | Seluruh nama universitas, lokasi lab, dan kredit personal telah dianonimkan (*blinded*) sesuai standar IEEE. |

---

## 🔬 BAGIAN 3: PENELITIAN DISTRIBUSI LAB & RAGAS FAITHFULNESS (MISI DOSEN)

### 3.1 Konteks Eksperimen PC Lab RIS
* **Infrastruktur Lab:** Cluster 4 PC di Lab RIS Fasilkom Unsri:
  * **PC4 (192.168.250.5):** Head Node (penyimpan model GGUF & koordinator).
  * **PC2 (192.168.250.3):** Worker aktif (PC tempat Raffi bekerja saat benchmark).
  * **PC3 (192.168.250.4):** Worker aktif.
  * **PC1 (192.168.250.2):** Worker cadangan.
* **Backend:**
  * **llama.cpp RPC:** Distribusi lapisan bobot model GGUF (Qwen3.5 9B, 27B, 35B-A3B MoE, hingga 122B) melintasi GPU PC1–PC4 via port 50052.
  * **vLLM (Ray Cluster):** Tensor Parallel (TP) dan Pipeline Parallel (PP) pada port 8000.

### 3.2 Tugas Baru dari Dosen: RAGAS Faithfulness & StratRAG
Dosen meminta pengujian apakah model LLM yang di-benchmark mengalami **halusinasi** saat diberi konteks dokumen, menggunakan metodologi **RAGAS** (*Retrieval Augmented Generation Assessment*).

#### Klarifikasi Penting Terkait Chatbot Finance:
* Chatbot finance milik Raffi (`finance-agent`) menggunakan arsitektur **ReAct Agent** (interaksi dinamis dengan database SQLite via tool calling), **bukan RAG klasik**.
* **Solusi Akademis:** Untuk pengujian RAGAS Faithfulness yang valid secara metodologis, eksperimen dipusatkan pada dataset standar penalaran multi-hop: **StratRAG** (`Aryanp088/StratRAG`).

#### Script Terpadu yang Telah Dibangun (`llm-distributed-benchmark`):
File utama: **`benchmark/run_ragas_inference_benchmark.py`**
Script ini mengukur **dua aspek sekaligus dalam satu run**:
1. **Performa Hardware Inferensi:**
   * `TTFT (s)`: Time to First Token.
   * `TPOT (ms)`: Time Per Output Token.
   * `TPS`: Throughput (tokens/s).
   * `Latency (s)`: Waktu total request.
   * `RAM & VRAM`: Penggunaan VRAM head node dan VRAM worker nodes (via `vram_monitor.ps1`).
2. **Kualitas Faithfulness & Deteksi Halusinasi:**
   * Memecah output model menjadi klaim atomik (*Statement Decomposition*).
   * Memverifikasi apakah klaim didukung oleh dokumen konteks (*Context Verification*).
   * Menghasilkan `Faithfulness Score` ($0.0 - 1.0$) dan persentase halusinasi.
   * Mendukung opsi judge: `heuristic` (100% offline rule-based) dan `gemini` (Gemini Flash API).

---

## 📅 TIMELINE PERJALANAN RISET (CHRONOLOGICAL LOG)

* **21 Juli 2026:** Pivot arah Tugas Akhir dari topik KEPS (Keyphrase Extraction) ke topik Otomasi Ekstraksi Resi Keuangan (berbasis project bot Telegram Raffi) untuk target submit ICAITECH 2026.
* **28 Juli – 3 Agustus 2026:** Penyusunan script evaluasi CORD-v2 di Lab RIS, penemuan trade-off VRAM swapping 12GB.
* **12 Agustus 2026:** Pengiriman naskah awal (*Initial Submission*) paper ke portal ICAITECH 2026.
* **25 – 27 Agustus 2026:** Eksperimen distribusi multi-node di PC Lab menggunakan llama.cpp RPC untuk model Qwen3.5 (9B, 27B, 35B MoE, 122B offload).
* **15 September 2026:** Penerimaan notifikasi review ICAITECH 2026 dengan 10 catatan perbaikan.
* **18 – 21 September 2026:** Eksekusi perbaikan lab intensif:
  * Menjalankan `lab_run_stage2_item_names.py` (ekspansi ke 3 field).
  * Menjalankan `lab_rerun_speed_vram_benchmark.py` (pembersihan VRAM swap).
  * Menjalankan `lab_eval_generic_vlm_json.py` (fair prompt Qwen2.5-VL).
  * Menyelesaikan `AUTHOR_RESPONSE_LETTER.md` dan `PAPER_ICAITECH_REVISED_DRAFT.md`.
* **23 September 2026:** 
  * Pembahasan bersama dosen terkait integrasi evaluasi RAGAS Faithfulness.
  * Pembangunan framework terpadu `run_ragas_inference_benchmark.py` dan paket `ragas_eval/` di `llm-distributed-benchmark`.
  * Integrasi pre-flight server health check dan pengujian cross-LAN PC2–PC4.

---

## 💡 CHEAT SHEET UNTUK AI AGENT BERIKUTNYA

| Jika User Meminta... | Folder Kerja yang Harus Dipakai | File Acuan Utama |
|---|---|---|
| Melanjutkan penulisan/revisi paper ICAITECH | `finance-agent/Paper Acaitech/` | `PAPER_ICAITECH_REVISED_DRAFT.md` & `AUTHOR_RESPONSE_LETTER.md` |
| Memeriksa angka eksperimen CORD-v2 | `finance-agent/Paper Acaitech/` | `HASIL_RESMI_EVALUASI_PINNED_OUTPUT.md` |
| Menjalankan/mengedit benchmark distribusi lab | `llm-distributed-benchmark/` | `benchmark/run_llamacpp_benchmark.py` & `setup/SETUP_GUIDE_LLAMACPP_RPC.md` |
| Menjalankan evaluasi RAGAS & Halusinasi | `llm-distributed-benchmark/` | `benchmark/run_ragas_inference_benchmark.py` & `PANDUAN_BENCHMARK_RAGAS_INFERENCE.md` |
| Menjalankan/mengedit bot Telegram finance | `finance-agent/` | `agent/agent.py`, `agent/tools.py`, `bot.py` |

> **Catatan Integritas Data:** Jangan pernah mengubah angka-angka empiris yang telah tertulis di `AUTHOR_RESPONSE_LETTER.md` dan `PAPER_ICAITECH_REVISED_DRAFT.md` kecuali ada arahan eksplisit dari Raffi berdasarkan hasil run baru di PC Lab.
