# 📓 Logbook Tugas Akhir & Konteks Riset — Raffi
**Jurusan:** Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya
**Semester:** 6
**Tanggal dibuat:** 2 Juli 2026
**Terakhir diperbarui:** 3 Agustus 2026 — Script evaluasi v3 aktif di Lab RIS (6 kombinasi pipeline), integrasi CORD-v2 HuggingFace + 3x warmup, dan penemuan anomali efisiensi Gemma 12B (3.12s/it vs 15.46s/it).

---

## 🚨 RINGKASAN PERUBAHAN TERBESAR (Baca Ini Dulu)

Tugas Akhir (Misi B) **berpindah arah total**: dari rencana "3-model benchmark + keyphrase extraction (dataset KEPS)" menjadi **paper untuk submit ke ICAITech 2026**, isinya diformalkan dari **project pribadi Raffi yang sudah berjalan** — bot Telegram pencatatan keuangan otomatis dengan deteksi gambar resi via LLM. Rencana lama tidak dibuang total — sebagian besar literatur (5 dari 9 paper) tetap dipakai, hanya direframe ke konteks baru.

---

## 📌 Catatan Penggunaan (untuk AI Agent / Asisten Manapun)

1. **Topik TA saat ini:** analisis performa pipeline multi-model LLM (vision + text) terkuantisasi untuk otomasi pencatatan keuangan berbasis ekstraksi data resi — BUKAN lagi keyphrase extraction/KEPS.
2. Referensi utama tetap harus peer-reviewed resmi — kecuali kutipan untuk **model yang dipakai** (mis. Qwen2.5-VL Technical Report) yang boleh berupa technical report/arXiv karena itu rujukan model, bukan klaim teori.
3. Paper ditulis **dalam Bahasa Inggris** (ICAITech disponsori teknis IEEE, prosiding internasional).
4. Misi A (penelitian dosen — sistem terdistribusi Lab RIS) tetap berjalan terpisah, tapi kini prioritas waktu Raffi condong ke paper ICAITech karena deadline dekat.

---

## 🎯 Kebijakan Akademik Penting (Hasil Tanya Kaprodi)

- Publish ke **conference** (ICAITech) **tidak menggugurkan kewajiban menulis skripsi**
- Tapi **menggugurkan kewajiban sidang** — skripsi tetap ditulis (bisa mengikuti isi paper), tanpa perlu presentasi sidang formal
- Ini keuntungan besar: satu paper conference bisa jadi dasar skripsi + publikasi sekaligus

---

## 🎯 Pembagian Misi (Diperbarui)

### 👥 Misi A — Penelitian Dosen (Proyek Tim)
| Aspek | Detail |
|---|---|
| Topik | Implementasi & Optimasi Inferensi LLM pada Lingkungan Terdistribusi Berbasis Commodity Hardware untuk Efisiensi Agen AI |
| Status akses Lab RIS | **Sudah bisa dipakai** — tapi hanya via remote (TeamViewer atau OpenSSH custom dari admin lab), tidak akses fisik langsung |
| Spesifikasi HPC Lab RIS | Intel i9 Gen 12, **NVIDIA RTX 4070 Ti**, RAM 32GB |
| Environment | Windows (OS host) → Docker (berisi PyTorch, WSL, JAX, HuggingFace, Ultralytics) |
| Library tambahan yang diperlukan | vLLM, Ray[serve], bitsandbytes, accelerate, peft, trl, langchain, chromadb, sentence-transformers, locust, ragas, nvitop — diinstall di dalam container via `docker exec` |
| Progress | Sudah mulai instalasi library tambahan; GPU passthrough perlu diverifikasi via `nvidia-smi` di dalam container |

### 👤 Misi B — Tugas Akhir (Raffi) — **DESAIN BARU**

| Aspek | Detail Baru |
|---|---|
| Bentuk TA | Paper conference (ICAITech) yang jadi dasar skripsi tanpa sidang |
| Target konferensi | **ICAITech 2026** (2nd International Conference on Artificial Intelligence and Technological Solutions), diselenggarakan Fasilkom Unsri, disponsori teknis IEEE |
| Tanggal penting | Submission: **12 Agustus 2026**; Notifikasi: 15 Sep 2026; Camera-ready: 5 Nov 2026; Conference: 17–18 Nov 2026, The Excelton Hotel Palembang (hybrid) |
| Konteks acceptance rate | Edisi 2025: 129 submission → 67 diterima (~52%) — cukup selektif tapi realistis |
| Konten paper | **Project bot Telegram** milik Raffi: pencatatan keuangan otomatis + deteksi gambar resi via LLM |
| Alasan pivot dari rencana lama | Sistem sudah berjalan (bukan mulai dari nol), deadline sangat ketat (~3 minggu dari 21 Juli), akses Lab RIS baru remote hari itu — riskan bangun 3-model benchmark dari nol dalam waktu segitu |
| Arahan dosen penelitian | Meminta Raffi + tim penelitian ikut submit ke ICAITech, isi boleh dari project yang sudah dibuat |

---

## 🤖 Detail Project Bot Telegram (Konten Paper)

| Komponen | Detail |
|---|---|
| Fungsi utama | Pencatatan keuangan otomatis via Telegram, termasuk deteksi & ekstraksi data dari foto resi |
| Model 1 (vision) | **Qwen2.5-VL** — ekstraksi gambar resi ke teks/data terstruktur |
| Model 2 (text, masih dipilih) | Dibandingkan antara **Qwen2.5-Instruct** vs varian Qwen lain (Qwen3.5:9b disebutkan) — untuk tahap kategorisasi/pemrosesan lanjutan |
| Server model | **Ollama** (model lokal, bukan API cloud) |
| Status sebelum pivot | Sudah jalan, tapi masih dalam tahap "coba-coba" pemilihan model tahap 2 — belum diformalkan jadi metodologi penelitian |

**Rencana formalisasi jadi metodologi penelitian:**
- Model 1 (tetap): Qwen2.5-VL untuk ekstraksi resi
- Model 2 (dibandingkan secara sistematis): Qwen2.5-Instruct vs kandidat lain
- Metrik kecepatan: TPS, TTFT, VRAM usage (diukur di RTX 4070 Ti Lab RIS)
- Metrik akurasi: Precision/Recall/F1 per field (nominal, tanggal, nama merchant, kategori) vs ground truth manual
- Dataset evaluasi: dibuat sendiri — 30–50 foto resi nyata + anotasi manual

---

## 🎯 Draft Judul Baru

> **"Performance and Accuracy Analysis of Quantized Vision-Language and Language Models for Automated Receipt-Based Expense Recording on Commodity Hardware"**

*(Judul lama soal keyphrase extraction & KEPS sudah tidak dipakai)*

---

## 📚 Status Referensi — Mana yang Tetap Dipakai, Mana yang Di-drop

### Tetap dipakai (5 dari 9 paper lama, direframe ke konteks bot resi)
| Paper | Fungsi Baru |
|---|---|
| QLoRA (Dettmers et al., NeurIPS 2023) | Justifikasi kuantisasi NF4 pada model yang dipakai di Ollama |
| vLLM/PagedAttention (Kwon et al., SOSP 2023) | Definisi formal TPS & manajemen memori inferensi |
| PowerInfer (Song et al., SOSP 2023) | Konteks "inferensi di GPU commodity/konsumer" |
| HELM (Liang et al., TMLR 2023) | Justifikasi evaluasi gabungan speed + kualitas |
| A Survey on Evaluation of LLMs (Chang et al., ACM TIST 2023) | Peta besar metode evaluasi LLM |
| Sustainable LLM Inference for Edge AI (Husom et al., ACM ToIoT 2025) | **Blueprint metodologi paling dekat** — multi-model Ollama + speed & akurasi sekaligus |

### Kemungkinan di-drop / kurang relevan lagi
- Splitwise (ISCA 2024) — lebih relevan Misi A (sistem terdistribusi multi-mesin)
- Prometheus (ICLR 2024) — kurang relevan karena metrik kualitas sekarang pakai Precision/Recall/F1, bukan LLM-as-judge

### Referensi baru (rujukan model, BUKAN referensi teori peer-reviewed)
| Referensi | Status | Fungsi |
|---|---|---|
| Qwen2.5-VL Technical Report (Bai et al., arXiv:2502.13923, Alibaba Qwen Team, Feb 2025) | Technical report/preprint | Rujukan wajib untuk mendeskripsikan model vision yang dipakai — bukan klaim teori, jadi tetap boleh dikutip meski belum peer-reviewed |

> 📝 **Catatan dataset KEPS (IndoNLU):** tidak lagi dipakai untuk desain baru ini, karena task berubah dari keyphrase extraction ke ekstraksi data resi.

---

## 📝 Draft Abstract & Introduction (Sudah Disusun — Siap Dibawa ke Meeting 27 Juli)

**Abstract (±230 kata, Bahasa Inggris)** — sudah didraft, menjelaskan: sistem pencatatan keuangan otomatis via Telegram bot dengan pipeline 2-tahap (vision-language model untuk ekstraksi resi + text model untuk kategorisasi), dievaluasi dari sisi efisiensi inferensi (TPS/TTFT/VRAM) dan kualitas ekstraksi (Precision/Recall/F1), pada commodity hardware via Ollama.

**Introduction** — sudah didraft lengkap (5 paragraf): (1) latar belakang kemunculan LLM open-source, (2) masalah otomasi pencatatan keuangan & ketergantungan API cloud, (3) tinjauan pustaka singkat (QLoRA, vLLM, PowerInfer, HELM, Chang et al., Husom et al.), (4) research gap (belum ada yang evaluasi pipeline multi-model vision+text pada commodity hardware untuk document understanding riil), (5) kontribusi paper (system design + trade-off analysis + insight praktis).

*(Draft lengkap tersimpan di riwayat percakapan 26 Juli 2026 — perlu di-copy ke dokumen terpisah sebelum meeting)*

---

## 📅 Agenda Mendesak

| Tanggal | Agenda |
|---|---|
| **Senin, 27 Juli 2026** | Meeting dengan dosen penelitian + teman-teman tim, membahas apakah topik yang diajukan sudah cukup bagus. Perlu bawa: draft Abstract & Introduction, referensi + 5W+1H (seperti yang sudah dilakukan Raffi sebelumnya) |
| **12 Agustus 2026** | **Deadline submission paper ICAITech** |
| 15 September 2026 | Notifikasi penerimaan ICAITech |
| 5 November 2026 | Camera-ready ICAITech |
| 17–18 November 2026 | Konferensi ICAITech berlangsung |

---

## 🚀 Timeline Kerja 3 Minggu (21 Juli – 12 Agustus 2026)

| Minggu | Kegiatan |
|---|---|
| Minggu 1 (21–27 Jul) | Formalisasi rencana, siapkan draft Abstract/Introduction untuk meeting 27 Juli, kumpulkan/anotasi dataset foto resi |
| Minggu 2 (28 Jul–3 Agu) | Jalankan eksperimen sistematis di Lab RIS: ukur TPS/TTFT/VRAM tiap model, ukur Precision/Recall/F1 ekstraksi |
| Minggu 3 (4–12 Agu) | Analisis hasil, tulis paper lengkap mengikuti template ICAITech, revisi bersama dosen, submit sebelum 12 Agustus |

---

## 🗂️ Log Aktivitas (Ringkasan Kronologis Terbaru — Sesi 22–28 Juli 2026)

19. **Update akses & hardware Lab RIS** (21 Jul) — akses remote (TeamViewer/SSH custom) sudah bisa, spek HPC: i9 Gen 12, RTX 4070 Ti, RAM 32GB
20. **Panduan instalasi library tambahan** di dalam Docker container Lab RIS dibuat (vLLM, Ray, bitsandbytes, dkk.)
21. **Info paper ICAITech muncul** — dosen penelitian minta Raffi + tim submit paper, deadline 12 Agustus 2026, isi boleh dari project yang sudah ada
22. **Verifikasi ICAITech** — dikonfirmasi ini "2nd International Conference on Artificial Intelligence and Technological Solutions", diselenggarakan Fasilkom Unsri, IEEE technical sponsor
23. **Klarifikasi kebijakan akademik** — publish conference tidak menggugurkan skripsi, tapi menggugurkan sidang
24. **Keputusan pivot topik TA** — dari rencana keyphrase extraction (KEPS) ke project bot Telegram (deteksi resi + pencatatan keuangan), dengan pertimbangan matang (implementasi sudah ada, deadline ketat, literatur lama tetap sebagian relevan)
25. **Verifikasi model yang dipakai bot** — Qwen2.5-VL (vision) + Qwen2.5-Instruct/varian lain (text, masih dipilih) via Ollama
26. **Draft Abstract & Introduction disusun** dalam Bahasa Inggris untuk dibawa ke meeting 27 Juli, lengkap dengan reframing 5 dari 9 referensi lama + catatan status Qwen2.5-VL sebagai rujukan model (bukan referensi teori)
27. **Identifikasi dataset CORD-v2** (28 Jul) — ditemukan dataset benchmark publik berisi ~11.000 resi Indonesia (NAVER CLOVA AI, CC-BY-4.0) di HuggingFace
28. **Identifikasi model fine-tuned** (28 Jul) — ditemukan `qwen3vl-4b-receipt-extraction-gguf` (Qwen3-VL 4B yang sudah di-training pada CORD-v2, format GGUF, kompatibel Ollama)
29. **Briefing meeting disiapkan** (28 Jul) — dokumen `briefing-meeting-2026-07-28.md` dibuat dengan 3 RQ, desain eksperimen, timeline
30. **🎉 TOPIK RISET DISETUJUI DOSEN** (28 Jul malam) — dosen penelitian menyetujui arah riset.
31. **Koreksi Kuantisasi & Draft Page 1 Paper** (31 Jul) — meluruskan bahwa inferensi lokal Ollama/vLLM menggunakan kuantisasi **GGUF / AWQ 4-bit** (bukan NF4 yang khusus QLoRA). Draft halaman 1 (Abstract, Keywords, Intro, 17 Referensi) selesai dibuat.
32. **Ekspansi Scope Model (6 Kombinasi Pipeline)** (31 Jul) — meningkatkan variasi model menjadi 2 VLM × 3 LLM (Qwen2.5 14B, Gemma4 12B, Llama3.1 8B) untuk mencakup 3 keluarga AI berbeda (Alibaba, Google, Meta).
33. **Refactoring Script Evaluasi v3 & HuggingFace CORD-v2** (2 Agu) — `eval_config.py`, `eval_pipeline.py`, dan `run_evaluation.py` diperbarui. Mendukung pemuatan dataset langsung dari HuggingFace, pemisahan mode `--accuracy` (100 sample) dan `--speed` (20 sample x 3 rep), serta fitur *checkpointing/resumable*.
34. **Inspeksi Dataset CORD-v2 & Penyesuaian Field** (2 Agu) — terkonfirmasi bahwa CORD-v2 meng-anonymize header/merchant untuk privasi. Field evaluasi difokuskan pada `total_price` dan `menu_items_count` (sesuai standar benchmark CORD-v2 di paper Donut/NAVER).
35. **🔥 Penemuan Anomali Efisiensi Gemma 12B di GPU RTX 4070 Ti (3 Agu)** — Saat running `--mode accuracy` di PC Lab, ditemukan perbedaan latensi signifikan per iterasi resi:
    - `Qwen2.5-VL 7B` + `Qwen2.5:14b`: **~15.46s / resi** (overhead VRAM swapping)
    - `Qwen2.5-VL 7B` + `Llama3.1:8b`: **~13.30s / resi**
    - `Qwen2.5-VL 7B` + `Gemma4:12b`: **⚡ 3.12s / resi (Hampir 5x lebih cepat!)**
    - *Insight Paper*: Ukuran KV-Cache Gemma yang kecil & efisiensi attention (GQA) mencegah VRAM swapping berat pada GPU 12GB. Menjadi calon temuan *Pareto-optimal* utama untuk paper.
36. **Automated 3x Warmup Implemented** (3 Agu) — menambahkan 3x warmup otomatis di `--mode speed` sebelum pencatatan metrik kecepatan untuk mencegah *outlier CUDA cold-start*.
37. **🎉 Hasil Evaluasi Akurasi 4 Pipeline Pertama Selesai** (3 Agu) — evaluasi 100 sample CORD-v2 menghasilkan temuan impresif.
38. **💡 Jawaban Ilmiah untuk RQ2 (Zero-Shot 7B vs Fine-Tuned 4B)** (3 Agu) — Terbukti bahwa *Model Scaling* (7B Zero-Shot) melampaui *Domain Fine-Tuning* pada model lebih kecil (4B).
39. **🏆 PEMENANG MUTLAK PIPELINE (3 Agu)** — Seluruh evaluasi Mode Akurasi (100 resi) & Mode Kecepatan (20 resi × 3 rep) 6 pipeline selesai 100%. Pipeline **`Qwen3-VL 4B (Fine-Tuned)` + `Gemma 4B`** berhasil menjadi **Best Recommended Pipeline**:
    - **F1-Score Tertinggi:** **0.9256 (92.56%)** | Precision: 0.8615 | Recall: 1.0000
    - **Latensi Tercepat:** **2.46 detik / resi** (Vision TTFT: 0.13 detik)
    - *Insight*: Kombinasi VLM 4B FT + Gemma 4B muat 100% di 12GB VRAM GPU tanpa overhead VRAM swapping.
40. **📊 Ringkasan Latensi Lengkap 6 Pipeline (RTX 4070 Ti)**:
    - `Qwen3-VL 4B` + `Gemma 4B`: **2.46s** (TTFT Vision: 0.13s)
    - `Qwen2.5-VL 7B` + `Gemma 4B`: **3.83s** (TTFT Vision: 0.23s)
    - `Qwen3-VL 4B` + `Llama3.1 8B`: **4.88s** (TTFT Vision: 2.28s)
    - `Qwen3-VL 4B` + `Qwen2.5 14B`: **12.77s** (TTFT Vision: 0.49s)
    - `Qwen2.5-VL 7B` + `Llama3.1 8B`: **13.90s** (TTFT Vision: 0.85s)
    - `Qwen2.5-VL 7B` + `Qwen2.5 14B`: **15.21s** (TTFT Vision: 0.83s)

---

## 📦 File yang Sudah Dibuat

| File | Deskripsi |
|---|---|
| `rencana_skripsi.docx` | Rencana skripsi versi paling awal (sudah usang total) |
| `chatbot_llm.py` | Chatbot Python Gradio + Ollama (laptop pribadi) |
| `paper-review-llm-evaluation-2026-07-02.md` | Review 6 paper arXiv awal (historis) |
| `Logbook_Gemini.md` | Logbook dari sesi kerja dengan Gemini (6 Jul) |
| `logbook-skripsi-raffi-2026-07-06.md` | Logbook tersinkronisasi versi 6 Juli |
| `briefing_dospem1.docx` | Materi briefing bimbingan dospem 1 |
| `logbook-skripsi-raffi-2026-07-21.md` | Logbook versi 21 Juli (rencana 3-model KEPS — kini sudah pivot) |
| `logbook-skripsi-raffi-2026-07-26.md` | File ini — logbook terbaru pasca-pivot ke paper ICAITech |
| `briefing-meeting-2026-07-28.md` | Dokumen briefing meeting dosen 28 Juli (topik disetujui) |
| `draft-page1-icaitech.md` | Draft Halaman Pertama Paper (Abstract, Intro, 17 Referensi) |
| `PROMPT_UPDATE_EVAL_SCRIPT.md` | Dokumen spesifikasi refactoring script evaluasi v3 |
| `eval_config.py` | Konfigurasi evaluasi 6 pipeline VLM+LLM |
| `eval_pipeline.py` | Fungsi bersih VLM & LLM untuk evaluasi CORD-v2 |
| `run_evaluation.py` | Script utama evaluasi (accuracy, speed, warmup, checkpointing) |

---

## ✅ Checklist Status Terkini (3 Agustus 2026)

### Sudah selesai
- [x] Akses Lab RIS (remote) aktif, spesifikasi hardware diketahui (RTX 4070 Ti, 32GB RAM)
- [x] Keputusan pivot topik TA ke project bot Telegram + paper ICAITech
- [x] Verifikasi identitas & tanggal penting ICAITech 2026
- [x] Draft Halaman Pertama Paper (`draft-page1-icaitech.md`) selesai
- [x] Topik riset DISETUJUI dosen penelitian (28 Jul malam)
- [x] Dataset difiksasi: CORD-v2 (HuggingFace `naver-clova-ix/cord-v2`)
- [x] Bahasa paper dikonfirmasi: Bahasa Inggris, format IEEE
- [x] Konfigurasi pipeline diperluas: **2 VLM × 3 LLM = 6 kombinasi**
- [x] Integrasi dataset HuggingFace CORD-v2 + mapping `total_price` & `menu_items_count`
- [x] Script evaluasi v3 selesai dengan fitur *checkpointing* & *automated 3x warmup*
- [x] **Eksperimen Mode Accuracy (100 gambar) & Mode Speed di Lab RIS SELESAI 100%**
- [x] **Analisis statistik P/R/F1 dan Latensi/TTFT 6 pipeline berhasil didapatkan**

### Prioritas berikutnya (Minggu 3: 3–6 Agu)
- [ ] Penulisan draft isi paper lengkap (Section II Related Work s/d Section V Results & Discussion)
- [ ] Visualisasi grafik & tabel perbandingan resmi IEEE format
- [ ] Revisi bersama dosen
- [ ] Submit ke ICAITech sebelum 12 Agustus 2026

### Belum dimulai (Minggu 3: 4–12 Agu)
- [ ] Analisis hasil + visualisasi (tabel/chart perbandingan)
- [ ] Penulisan paper lengkap (Methodology–Results–Discussion–Conclusion) format IEEE
- [ ] Revisi bersama dosen
- [ ] Submit ke ICAITech sebelum 12 Agustus 2026

---

## ⚠️ Hal yang Perlu Dikonfirmasi/Disampaikan

1. ~~**Ke dosen penelitian:** konfirmasi arah topik~~ → ✅ **DISETUJUI** (28 Jul malam)
2. ~~**Bahasa paper:**~~ → ✅ **Bahasa Inggris, format IEEE** (dikonfirmasi)
3. **Internal tim:** pastikan tidak ada overlap topik dengan anggota tim lain
4. **Ke diri sendiri:** fokus eksekusi — download dataset, setup model, jalankan eksperimen, TULIS PAPER

---

## 💡 Catatan Teknis Penting

> **Lab RIS hanya bisa diakses remote** (TeamViewer/OpenSSH custom admin) — tidak ada akses fisik. Pastikan koneksi stabil saat menjalankan eksperimen yang butuh waktu lama.

> **Qwen2.5-VL Technical Report** boleh dikutip meski statusnya masih arXiv/preprint — karena ini rujukan MODEL yang dipakai, bukan klaim teori ilmiah. Beda perlakuan dengan referensi teori yang wajib peer-reviewed.

> **Dataset KEPS & task keyphrase extraction sudah tidak dipakai** — jangan bingung kalau muncul lagi di riwayat percakapan lama, itu rencana yang sudah di-pivot.

> **Splitwise & Prometheus** (2 dari 9 paper lama) kemungkinan di-drop dari referensi karena kurang relevan dengan desain baru — bisa direvisit kalau perlu tambahan referensi.

---

*Logbook ini merangkum seluruh riwayat sesi kerja sejak 2 Juli 2026, dengan pivot besar per 26 Juli 2026.*
*Update 28 Juli: topik disetujui dosen, CORD-v2 difiksasi, konfigurasi disederhanakan.*
*Perbarui setiap ada progress eksperimen.*
