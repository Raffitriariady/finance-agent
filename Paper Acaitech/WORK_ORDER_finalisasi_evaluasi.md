# WORK ORDER — Finalisasi Evaluasi Paper ICAITech
### Konteks lengkap untuk agentic coding tool + skema data yang harus dikembalikan

**Untuk:** agentic coding assistant (yang punya akses ke repo `finance-agent` / `Paper Acaitech`)
**Tujuan akhir:** menghasilkan satu set data evaluasi yang **valid secara metodologis** (bebas confound lintas-run) sehingga paper ICAITech bisa dirakit final tanpa klaim yang bisa dibantah reviewer.
**Deadline paper:** 12 Agustus 2026.

---

## 1. RINGKASAN SITUASI

Paper mengevaluasi pipeline ekstraksi resi dua-tahap: **Stage 1 (VLM)** → **Stage 2 (text LLM)**, di RTX 4070 Ti 12GB, model via Ollama (GGUF).

- **3 VLM (Stage 1):** Qwen2.5-VL 7B (generic), Qwen3-VL 4B fine-tuned CORD-v2 (`ratlinghitman/qwen3vl-4b`), Qwen3-VL 4B base (untuned).
- **3 text LLM (Stage 2):** Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B → 9 pipeline (P1–P9).
- **Dataset:** CORD-v2 test split, N=100 (akurasi), N=20 (speed, 3× ulang, 3× warmup).
- **Metrik:** Precision/Recall/F1 pada 2 field: `total_price` dan `menu_items_count` (= `len(gt_parse.menu)`), exact-match setelah `normalize_value()`.
- **3 RQ:** RQ1 = efek fine-tuning (ablation FT vs base); RQ2 = trade-off akurasi/latensi di 12GB VRAM; RQ3 = nilai arsitektur two-stage vs single-stage.

## 2. MASALAH INTI YANG DITEMUKAN (dari audit 9 Agustus)

1. **Non-determinisme format output VLM FT.** Pada gambar, model, dan `temperature=0.0` yang sama, VLM FT menghasilkan format berbeda antar-*run*: plain text naratif di satu run, JSON CORD-v2 lengkap di run lain (Test 4 audit). Akibatnya nilai absolut F1 bergantung run.

2. **Perbandingan single-stage vs two-stage saat ini tidak sah (cross-run confound).** Angka single-stage (mis. FT F1=0.9737) berasal dari run di mana VLM keluarkan JSON; angka two-stage (P5 F1=0.9256) dari run di mana VLM FT keluarkan plain text. **Membandingkan keduanya = apples-to-oranges.** Ini berlaku untuk SEMUA perbandingan angka-absolut lintas-run, termasuk `total_price` 0.9840 vs 0.9785 (jangan dipakai).

3. **Asimetri parser.** Single-stage memakai "recursive parser" pada `raw_vlm_output`; two-stage memakai "flat parser" pada output Stage-2. Ekstraksi field harus disatukan (lihat §3).

4. **Ancaman reproduktibilitas.** Karena (1), seluruh Table I mencerminkan satu run tertentu. Harus diungkap + idealnya dilaporkan variansnya.

## 3. PRINSIP VALIDITAS (aturan main — WAJIB dipatuhi semua eksperimen)

- **P1. Satu sumber Stage-1 (pinned outputs).** Untuk membandingkan single-stage vs two-stage, output Stage 1 harus **identik** untuk kedua jalur. Caranya: generate output VLM SEKALI per (VLM, gambar), simpan ke disk, lalu single-stage DAN two-stage sama-sama membaca dari file tersimpan itu. Tidak boleh generate Stage 1 dua kali terpisah.
- **P2. Satu fungsi ekstraksi field.** Definisikan SATU fungsi kanonik `extract_fields(x)` yang mencoba parse JSON CORD-v2 dan mengambil `total_price` + `menu_items_count`; jika gagal parse → field kosong. Fungsi ini dipakai **sama persis** untuk (a) `raw_vlm_output` (single-stage) dan (b) output Stage-2 (two-stage). Tidak boleh ada parser yang lebih longgar/ketat di salah satu jalur.
- **P3. Metrik & ground truth bersama.** `map_cord_ground_truth()`, `normalize_value()`, `compute_prf1()` dipakai identik di semua jalur. (Audit Test 1 & 2 sudah mengonfirmasi ini — pertahankan.)
- **P4. Provenance.** Simpan untuk setiap run: timestamp, seed, Ollama model digest/tag tiap model, dan prompt string yang dipakai. Reproduktibilitas harus terdokumentasi.
- **P5. Lapor apa adanya.** Kembalikan SEMUA angka termasuk yang tidak menguntungkan hipotesis. Tandai eksplisit setiap perbandingan yang lintas-run (dan karenanya tidak sah). Jangan menyorot satu field sambil menyembunyikan field lain.

## 4. TASK BERURUTAN

### PHASE 0 — Audit prompt (prioritas #1, cepat)
**Hipotesis yang diuji:** VLM FT keluarkan plain text di run two-stage karena script two-stage mengirim prompt deskriptif (bukan prompt JSON) ke VLM FT, sementara script single-stage mengirim prompt JSON. Draft III.C menyatakan VLM FT & base HARUS memakai prompt JSON ketat (`"Extract the receipt... ONLY correct JSON!"`), hanya VLM generic yang pakai prompt deskriptif.

**Kerjakan:**
- Ekstrak string prompt persis yang dikirim ke MASING-MASING VLM di `run_evaluation.py` (two-stage) dan `run_vlm_only_evaluation.py` (single-stage).
- Bandingkan per VLM.

**Acceptance criteria / output:** tabel `prompt_audit` (skema di §5.1). Nyatakan tegas: untuk VLM FT & base, apakah prompt di kedua script identik? Jika TIDAK → ini kemungkinan besar root cause; lanjut Phase 1 untuk menyamakan.

### PHASE 1 — Standardisasi prompt
**Aturan:**
- **VLM FT & VLM base WAJIB memakai prompt JSON ketat yang sama** di semua evaluasi (syarat validitas RQ1: FT vs base hanya boleh beda di training, bukan prompt).
- **VLM generic** boleh tetap memakai prompt deskriptif (ini VLM berbeda; validitas RQ3 dijamin oleh pinning P1, bukan oleh keseragaman prompt). Tapi dokumentasikan promptnya eksplisit.
- Catat prompt final tiap VLM untuk ditulis di metodologi paper.

### PHASE 2 — Determinism probe (mengukur ketidakstabilan → jadi temuan paper)
**Kerjakan:** untuk tiap dari 3 VLM, pilih 10 gambar tetap. Jalankan VLM 5× per gambar (prompt final Phase 1, temp=0.0). Untuk tiap output catat: (a) klasifikasi format = `valid_json` atau `non_json/prose`; (b) apakah field hasil `extract_fields` (total_price, items_count) sama di 5 run.

**Output:** `determinism_probe` (§5.2) — per VLM: json_format_rate (mis. FT = 42/50), field_stability_rate, beberapa contoh output yang berbeda antar-run.
**Guna di paper:** menjadi temuan "VLM FT tidak stabil format outputnya meski temp=0.0" + dasar limitasi reproduktibilitas.

### PHASE 3 — Pinned-output evaluation (perbaikan utama, sumber semua tabel paper)
**Kerjakan:**
1. Untuk tiap VLM, generate Stage-1 SEKALI per gambar (100 gambar), simpan `raw_vlm_output` ke `stage1_outputs_{vlm}.jsonl` (keyed by image_id) + provenance (P4).
2. **Single-stage:** untuk tiap VLM, jalankan `extract_fields` pada `raw_vlm_output` tersimpan → compute P/R/F1/total_price/items_count.
3. **Two-stage:** untuk tiap VLM, feed `raw_vlm_output` tersimpan yang SAMA ke tiap dari 3 Stage-2 LLM → `extract_fields` pada output Stage-2 → compute metrik. Hasil = 9 pipeline (P1–P9), semua dari Stage-1 output yang identik dengan jalur single-stage.

**Acceptance criteria:** single-stage dan two-stage untuk VLM yang sama HARUS terbukti memakai `raw_vlm_output` yang sama (log hash/id-nya). Output: `pinned_single_stage` (§5.3) + `pinned_two_stage` (§5.4) + `within_run_stage2_delta` (§5.5).

### PHASE 4 — Variance / reproduktibilitas
**Kerjakan:** ulangi Phase 3 (generate Stage-1 baru tiap kali) K=3 kali. Laporkan mean ± std untuk overall F1 dan total_price F1 pada minimal: single-stage FT, single-stage base, P2, P5, P8.
- Jika waktu sangat mepet: minimum K=3 untuk single-stage FT + P5 saja.
**Output:** `variance` (§5.6).

### PHASE 5 — Latency (konfirmasi)
Pastikan angka Table II (Vision TTFT, Vision/Text TPS, Total Latency) masih konsisten dengan setup pinned. Jika pinning mengubah pola timing, regenerate; kalau tidak, pertahankan angka lama. Output: `latency` (§5.7).

## 5. SKEMA DATA YANG HARUS DIKEMBALIKAN

Kembalikan sebagai file JSON/CSV terpisah (atau satu markdown berisi tabel-tabel ini). Nama field mengikuti di bawah.

### 5.1 `prompt_audit`
```json
{ "<vlm_name>": { "two_stage_prompt": "...", "single_stage_prompt": "...", "identical": true/false } }
```
Untuk 3 VLM. Sertakan kesimpulan root-cause satu kalimat.

### 5.2 `determinism_probe`
```json
{ "<vlm_name>": { "runs_per_image": 5, "images": 10,
  "json_format_rate": "X/50", "field_stability_rate": "Y/10",
  "example_divergences": [ {"image_id": "...", "run_a_format": "prose", "run_b_format": "json", "run_a_fields": {...}, "run_b_fields": {...}} ] } }
```

### 5.3 `pinned_single_stage` (per VLM, dari 1 run pinned yang jadi acuan tabel utama)
| vlm | category | overall_F1 | precision | recall | total_price_F1 | items_count_F1 | avg_latency_s | stage1_output_file |
Baris: Qwen2.5-VL 7B (generic), Qwen3-VL 4B base, Qwen3-VL 4B FT.

### 5.4 `pinned_two_stage` (9 pipeline, dari Stage-1 pinned yang SAMA dengan 5.3)
| pipeline | vlm | text_llm | overall_F1 | precision | recall | total_price_F1 | items_count_F1 | total_latency_s |
Baris: P1–P9.

### 5.5 `within_run_stage2_delta` (inti bukti RQ3 — VALID karena Stage-1 identik)
Untuk tiap VLM, dari Stage-1 output yang sama:
| vlm | single_stage_F1 | two_stage_F1 (Qwen2.5 14B) | two_stage_F1 (Gemma4 E4B) | two_stage_F1 (Llama3.1 8B) | delta_best |
Ini menggantikan perbandingan lintas-run yang lama. Inilah angka yang dipakai untuk klaim RQ3.

### 5.6 `variance`
```json
{ "<config>": { "overall_F1_mean": ..., "overall_F1_std": ..., "total_price_F1_mean": ..., "total_price_F1_std": ..., "K": 3 } }
```
Config minimal: single_FT, single_base, P2, P5, P8.

### 5.7 `latency`
Table II seperti sekarang (per pipeline: Vision TTFT, Vision TPS, Text TPS, Total Latency), dikonfirmasi/diregenerate.

### 5.8 `provenance`
Per model: Ollama tag + digest; per run: timestamp, seed; prompt final per VLM.

## 6. KEPUTUSAN YANG MASIH TERBUKA (untuk Raffi, bukan untuk tool)

- **Strategi prompt generic VLM:** deskriptif (rekomendasi, karena itu cara realistis memakai VLM generic) vs JSON ketat seragam. Default: deskriptif, didokumentasikan. → tidak memblokir tool; tool pakai default kecuali Raffi ubah.
- **Berapa besar K untuk variance** jika waktu mepet (default K=3; minimum single_FT + P5).

## 7. APA YANG CLAUDE LAKUKAN DENGAN TIAP DATA (supaya tool paham tujuannya)

| Data dikembalikan | Dipakai untuk bagian paper |
|---|---|
| `prompt_audit` + `provenance` | Metodologi III.C (deskripsi prompt) + akurasi klaim reproduktibilitas |
| `determinism_probe` | Temuan baru + sub-bab Limitations (non-determinisme output VLM) |
| `pinned_single_stage` | Table III (baseline single-stage) — angka valid |
| `pinned_two_stage` | Table I (regenerasi, valid & konsisten dgn single-stage) — RQ1 & RQ2 |
| `within_run_stage2_delta` | **Inti RQ3** (V.C) — perbandingan Stage 2 yang sah |
| `variance` | Sub-bab Limitations + memperkuat kredibilitas (mean ± std) |
| `latency` | Table II (RQ2) |

## 8. RINGKASAN CERITA RQ3 YANG AKAN DITULIS (agar tool tahu arah akhir)

Setelah data valid masuk, klaim RQ3 di paper akan berbunyi (garis besar):
1. **VLM generic mutlak butuh Stage 2** (single-stage ~0 → two-stage tinggi) — bukti dalam-metodologi.
2. **Output VLM FT tidak stabil format** (dari `determinism_probe`) — Stage 2 berfungsi sebagai lapisan normalisasi yang menjamin output terstruktur apa pun format mentah VLM.
3. **Perbandingan Stage 2 yang sah** dari `within_run_stage2_delta` (Stage-1 identik) — menunjukkan kontribusi Stage 2 tanpa confound.
4. **Kesimpulan:** nilai Stage 2 = keandalan/robustness (menjamin output terstruktur & konsisten), bukan sekadar akurasi puncak. Semua klaim head-to-head angka-absolut lintas-run DIBUANG.
