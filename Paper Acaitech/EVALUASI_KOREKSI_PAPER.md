# EVALUASI & KOREKSI DRAFT PAPER — Konteks untuk Agentic Coding

> Dibuat: 4 Agustus 2026 | Deadline submission ICAITech: 12 Agustus 2026
> File ini berisi hasil review terhadap `draft-paper-icaitech.md` dan `logbook-skripsi-raffi-2026-08-03.md`.
> Semua temuan di bawah sudah diverifikasi langsung ke sumber (HuggingFace dataset card, model card, dokumentasi resmi) — bukan asumsi.

---

## 🔴 PRIORITAS 1 — KOREKSI WAJIB SEBELUM SUBMIT

### 1.1 Nama model text LLM: `Gemma4:e4b` (BUKAN "Gemma 4B" atau "Gemma 12B")

**Status: sudah dikonfirmasi user.** Model yang benar-benar dipakai adalah `gemma4:e4b`.

**Fakta teknis penting yang WAJIB masuk ke paper:**
- "E4B" bukan model dense biasa berukuran 4B. Ini model dengan arsitektur **MatFormer / Effective Parameters**.
- **Raw parameter count sebenarnya 8B**, tapi berkat arsitektur elastic inference (PLE — Per-Layer Embedding caching, parameter skipping), model ini bisa berjalan dengan **memory footprint setara model ~4B**.
- Penamaan resmi Google: prefix "E" = "Effective parameters", BUKAN total parameter aktual.

**Tindakan:**
- [ ] Ganti semua penyebutan "Gemma 4B" / "Gemma 12B" di draft paper menjadi **"Gemma4 E4B"** atau tulis lengkap: *"Gemma4 E4B (8B raw parameters, ~4B effective parameters via MatFormer elastic architecture)"*
- [ ] Cek `ollama show gemma4:e4b` di Lab RIS untuk konfirmasi base model persis (Gemma 3n E4B rilis 2025, atau Gemma 4 E4B versi lebih baru) — supaya sitasi technical report-nya tepat generasinya
- [ ] **Implikasi ke temuan VRAM swapping:** karena raw parameter Gemma4:e4b sebenarnya 8B (bukan 4B), ini bisa memperkuat penjelasan tekanan VRAM di pipeline yang melibatkan model ini — sebutkan ini di Discussion

---

### 1.2 Kebijakan Referensi — JANGAN diisi otomatis oleh agentic coding

**Keputusan user: referensi TIDAK BOLEH ditambah/diganti sendiri oleh agentic coding.**

**Alasan:** LLM/coding agent dikenal sering menghasilkan referensi yang terdengar meyakinkan tapi salah (judul/penulis/venue/tahun tidak cocok, atau papernya tidak pernah ada — dikenal sebagai *citation hallucination*). Untuk paper yang akan di-submit resmi ke conference, ini risiko serius jika lolos tanpa verifikasi.

**Aturan untuk agentic coding ke depannya:**
- [ ] **JANGAN** menambah, mengganti, atau "memperbaiki" entri di daftar pustaka secara mandiri
- [ ] Kalau menemukan bagian paper yang butuh sitasi tambahan, **tandai dengan `[CITATION NEEDED: <penjelasan singkat apa yang perlu disitasi>]`** di teks — biarkan user/Claude yang mencarikan referensi validnya
- [ ] Daftar referensi yang SUDAH diverifikasi (aman dipakai) ada di bagian bawah file ini (§3)

---

## 🟡 PRIORITAS 2 — PERLU DIVERIFIKASI DENGAN EKSPERIMEN TAMBAHAN

### 2.1 Klaim "VRAM swapping" — verifikasi mekanisme persisnya

Klaim ini adalah temuan utama paper, tapi sebelum ditulis sebagai fakta, verifikasi dulu **mekanisme teknis persisnya** — ada 2 kemungkinan berbeda:

| Kemungkinan | Cara cek | Kalimat klaim yang sesuai |
|---|---|---|
| **(A) VRAM overflow ke RAM sistem** (paging level rendah) | `nvidia-smi -l 1` — apakah VRAM usage mentok 100% terus-menerus | *"...exceeds available VRAM, forcing memory paging to system RAM"* |
| **(B) Ollama unload-reload model** (model residency swap, bukan swapping literal) | `ollama ps` sebelum & sesudah tiap stage — apakah daftar model aktif berubah; cek log server Ollama untuk baris "loading/unloading model" | *"...forces sequential reload of the VLM and LLM stages due to Ollama's single-model VRAM residency policy"* |

**Tindakan:**
- [ ] Jalankan diagnostik di atas untuk minimal 1 pipeline lambat (P3 atau P6) vs 1 pipeline cepat (P1)
- [ ] Update kalimat klaim di Discussion sesuai mekanisme yang terbukti benar — **jangan generalisasi sebagai "VRAM swapping" kalau ternyata mekanismenya (B)**

---

### 2.2 Recall = 1.0000 di hampir semua konfigurasi — perlu penjelasan eksplisit

**Penyebab (sudah dikonfirmasi dari desain `eval_metrics.py`):** False Negative hanya dihitung kalau field HASIL EKSTRAKSI kosong total. Karena model teks jarang membiarkan field kosong (selalu "berusaha menjawab", benar atau salah), FN mendekati nol → Recall otomatis tinggi terlepas dari kebenaran jawaban.

**Implikasi:** Di desain metrik ini, **Precision yang benar-benar membedakan kualitas** (menghukum jawaban salah), sedangkan Recall secara praktis hanya mengukur "apakah field terisi atau tidak".

**Tindakan:**
- [ ] Tambahkan 1-2 kalimat di bagian **Evaluation Metrics** (Section III) yang menjelaskan definisi operasional Recall ini secara eksplisit — supaya tidak terlihat seperti bug/kesalahan metrik saat dibaca reviewer

---

## TAMBAHAN — Base VLM sebagai Ablation Baseline (Prioritas 2, item baru)

### Konteks

Untuk membuktikan bahwa fine-tuning benar berpengaruh (bukan cuma efek beda arsitektur/ukuran model), tambahkan **base model asli `Qwen/Qwen3-VL-4B-Instruct`** (BELUM di-fine-tune) sebagai VLM ketiga. Ini menciptakan ablation yang bersih: base vs fine-tuned pada model dasar yang PERSIS SAMA, sehingga selisih hasilnya bisa diklaim murni sebagai efek fine-tuning.

### Update konfigurasi

Update `eval_config.py`:

```python
VLM_MODELS = [
    {"name": "qwen2.5-vl:7b", "type": "generic"},
    {"name": "qwen3-vl-cord:4b", "type": "finetuned"},
    {"name": "qwen3-vl:4b-base", "type": "base_ablation"},  # BARU — base model belum di-training
]
```

Total kombinasi sekarang: **3 VLM × 3 LLM = 9 pipeline** (bertambah dari 6).

### Cara dapat model base-nya

Base model: `Qwen/Qwen3-VL-4B-Instruct` — cek dulu apakah sudah tersedia langsung di Ollama library (`ollama pull qwen3-vl:4b` atau nama tag serupa). Kalau belum ada di Ollama, download GGUF base-nya dari HuggingFace (cari repo resmi Qwen atau community GGUF build dari `Qwen/Qwen3-VL-4B-Instruct`, BUKAN dari repo `ratlinghitman` yang sudah fine-tuned), lalu import manual ke Ollama pakai Modelfile.

**PENTING:** pastikan base model ini pakai **kuantisasi yang setara** (Q4_K_M) dengan versi fine-tuned-nya — supaya perbandingan base vs fine-tuned murni soal training, bukan tercampur beda level kuantisasi.

### Update fungsi pipeline_label()

Update di `eval_metrics.py` atau `generate_paper_outputs.py`, fungsi `pipeline_label()` supaya bisa membedakan 3 jenis VLM:

```python
def pipeline_label(vlm_type, text_model):
    vlm_names = {
        "generic": "VLM-generic (Qwen2.5-VL)",
        "finetuned": "VLM-finetuned (Qwen3-VL-CORD)",
        "base_ablation": "VLM-base (Qwen3-VL, no FT)",
    }
    vlm_short = vlm_names.get(vlm_type, vlm_type)
    text_short = text_model.split(":")[0].replace("-instruct", "")
    return f"{vlm_short} + {text_short}"
```

### Strategi eksperimen (hemat waktu — jangan re-run semua 9 dari nol)

6 kombinasi lama (VLM generic + VLM fine-tuned, masing-masing × 3 LLM) **TIDAK PERLU diulang** — hasilnya sudah ada dan valid. **Cukup jalankan 3 kombinasi baru saja** (VLM base × 3 LLM):

```bash
python run_evaluation.py --mode accuracy --vlm-filter qwen3-vl:4b-base
python run_evaluation.py --mode speed --vlm-filter qwen3-vl:4b-base
```

(Tambahkan argumen `--vlm-filter` di script kalau belum ada, supaya bisa jalankan sebagian kombinasi saja tanpa mengulang semuanya — cek dulu apakah checkpointing yang sudah dibuat otomatis skip yang sudah selesai; kalau iya, tinggal jalankan ulang mode accuracy/speed penuh saja, dia akan otomatis lanjut ke 3 kombinasi baru ini tanpa mengulang 6 yang lama.)

### Analisis tambahan untuk paper (Section IV/V)

Setelah data 3 kombinasi baru masuk, hitung **delta langsung**: `field_f1(finetuned) - field_f1(base_ablation)` pada LLM yang sama — ini angka yang bisa diklaim eksplisit sebagai *"the isolated effect of fine-tuning on CORD-v2, controlling for model architecture and size"*. Tambahkan 1 baris/kalimat di Results yang menyebutkan angka delta ini secara eksplisit — ini yang akan paling meyakinkan reviewer.

### Update Table I & II

Tabel sekarang jadi 9 baris (bukan 6). Kelompokkan secara visual per VLM (3 baris VLM-generic, 3 baris VLM-finetuned, 3 baris VLM-base) supaya perbandingan base-vs-finetuned mudah dibaca sekilas oleh reviewer.

## 🟢 PRIORITAS 3 — TEMUAN DATASET (Perlu Revisi Kalimat, Bukan Eksperimen Ulang)

Ditemukan setelah mengecek langsung struktur dataset di HuggingFace (`naver-clova-ix/cord-v2`) dan model card fine-tuned (`ratlinghitman/qwen3vl-4b-receipt-extraction-gguf`):

### 3.1 Struktur asli ground truth CORD-v2

```json
{
  "gt_parse": {
    "menu": [{"nm": "...", "cnt": "...", "price": "..."}],
    "sub_total": {"subtotal_price": "...", "tax_price": "...", "discount_price": "...", "service_price": "..."},
    "total": {"total_price": "...", "cashprice": "...", "changeprice": "..."}
  },
  "meta": {"version": "2.0.0", "split": "...", "image_id": ..., "image_size": {...}}
}
```

**Field yang TERSEDIA secara native:** `menu` (array item), `sub_total.*`, `total.*` (termasuk `total_price` — ini native, aman dipakai apa adanya).

**Field yang TIDAK PERNAH ADA sejak awal:** nama merchant/toko. Tidak ada di skema manapun.

### 3.2 Koreksi klaim "anonimisasi merchant" → tidak akurat

**Klaim di draft sekarang (salah):** *"CORD-v2 anonymizes merchant-identifying information..."*

**Fakta:** Merchant/nama toko **bukan dianonimkan** — field itu **memang tidak pernah menjadi bagian dari skema anotasi CORD-v2 sejak awal** (skema aslinya memang hanya fokus ke item menu dan total transaksi, mengikuti desain task CORD/SROIE original).

**Tindakan:**
- [ ] Ganti kalimat jadi: *"CORD-v2's annotation schema does not capture merchant identity as a structured field; ground truth is limited to itemized menu entries and financial totals."*

### 3.3 `menu_items_count` adalah metrik TURUNAN, bukan field asli

Ground truth CORD-v2 **tidak punya field bernama `menu_items_count`**. Yang ada hanya array `menu` (bisa berisi 1 objek atau list beberapa objek). `menu_items_count` yang dipakai di paper adalah **hasil hitung sendiri** (`len(menu)` kalau list, `1` kalau objek tunggal).

**Tindakan:**
- [ ] Tambahkan kalimat eksplisit di Methodology: *"menu_items_count is a derived metric computed as the cardinality of the menu array in the ground truth annotation, as CORD-v2 does not natively provide this as a discrete field."*

### 3.4 Klaim "following established/standard evaluation protocol" → PERLU DIPERBAIKI

**Bukti dari model card resmi** (`ratlinghitman/qwen3vl-4b-receipt-extraction-gguf`), hasil evaluasi CORD-v2 test split (100 resi — split yang SAMA dengan yang dipakai paper ini):

| Metrik resmi (protokol CORD standar) | Nilai | Definisi |
|---|---|---|
| **field_f1** | 0.8737 | Flatten seluruh JSON (predicted vs gold) jadi pasangan (field-path, value), hitung precision/recall di level itu — mencakup SEMUA field, bukan cuma 2 |
| **nTED** (normalized Tree Edit Distance) | 0.9051 | Bandingkan struktur pohon JSON penuh — "following the CORD paper" (dikutip langsung dari model card) |
| json_validity | 0.9700 | — |
| exact_match | 0.4000 | — |

**Kesimpulan:** Protokol standar CORD-v2 yang sesungguhnya adalah **field_f1 (seluruh field) dan nTED**, BUKAN isolasi ke `total_price` + `menu_items_count` saja seperti klaim draft sekarang.

**Tindakan (pilih salah satu):**
- [ ] **Opsi aman (kalau waktu terbatas):** ubah kalimat dari "following established benchmarks" menjadi jujur sebagai keputusan mempersempit scope, misal: *"Due to time constraints, our evaluation focuses on two representative structured fields (total_price and menu_items_count) rather than the full field set used in standard CORD-v2 benchmarking."*
- [ ] **Opsi lebih kuat (kalau masih ada waktu 1-2 hari):** tambahkan `field_f1` sebagai metrik tambahan — definisinya sudah jelas dari model card di atas, dan hasilnya bisa **langsung dibandingkan** dengan angka resmi 0.8737 sebagai validasi eksternal

---

## 💡 BONUS TEMUAN PENTING — Baseline Resmi & Isu Metodologis

### 4.1 Model fine-tuned punya baseline single-stage resmi

Model card `ratlinghitman/qwen3vl-4b-receipt-extraction-gguf` melaporkan performa **VLM SAJA langsung menghasilkan JSON** (tanpa tahap 2/LLM) di test split CORD-v2 yang sama: **field_f1 = 0.8737**.

**Prompt resmi yang dipakai untuk training/eval model ini (WAJIB dicocokkan):**
```
Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!
```

**Tindakan:**
- [ ] **Cek apakah prompt Stage 1 di pipeline kamu untuk model fine-tuned ini PERSIS SAMA** dengan prompt resmi di atas — kalau beda, ini bisa menjelaskan penyimpangan hasil dari angka 0.8737
- [ ] Pertimbangkan menambahkan paragraf di Discussion yang mengantisipasi pertanyaan reviewer: *"mengapa perlu pipeline 2-tahap kalau VLM fine-tuned saja sudah mencapai field_f1=0.87 secara single-stage?"* — jawaban yang masuk akal: pipeline 2-tahap memberi fleksibilitas mengganti model teks tanpa retraining VLM, dan tetap diperlukan untuk VLM generic (non-fine-tuned) yang outputnya belum terstruktur
- [ ] **Peluang bagus:** kutip angka field_f1=0.8737 ini di Related Work atau Results sebagai *external reference point* yang memperkuat validitas eksperimen — bukti bahwa hasil papermu punya pembanding yang sudah dipublikasikan resmi, bukan cuma klaim internal

### 4.2 Arsitektur kuantisasi model fine-tuned — detail teknis untuk Methodology

Dari model card, kuantisasi model fine-tuned **TIDAK seragam di seluruh model**:
- Bagian **bahasa (language tower)**: dikuantisasi **Q4_K_M** (4-bit)
- Bagian **vision (mmproj/vision tower)**: **TIDAK dikuantisasi**, tetap **f16**

**Tindakan:**
- [ ] Perbaiki deskripsi di Methodology dari "the VLM is 4-bit quantized" menjadi lebih presisi: *"the language decoder is quantized to 4-bit (Q4_K_M) while the vision encoder remains at f16 precision, consistent with the published model configuration"*

---

## 📋 CHECKLIST RINGKAS — Urutan Pengerjaan

1. [ ] Ganti semua "Gemma 4B"/"Gemma 12B" → "Gemma4 E4B" + penjelasan effective parameters (§1.1)
2. [ ] Cek `ollama ps` + `nvidia-smi` untuk verifikasi mekanisme VRAM swapping vs model reload (§2.1)
3. [ ] Tambah kalimat penjelasan Recall di Evaluation Metrics (§2.2)
4. [ ] Perbaiki klaim "anonymization" → "schema tidak mencakup merchant" (§3.2)
5. [ ] Tambah kalimat eksplisit `menu_items_count` adalah derived metric (§3.3)
6. [ ] Perbaiki/lunakkan klaim "standard evaluation protocol"; pertimbangkan tambah field_f1 (§3.4)
7. [ ] Cocokkan prompt Stage 1 untuk model fine-tuned dengan prompt resmi di model card (§4.1)
8. [ ] Perbaiki deskripsi kuantisasi VLM fine-tuned (bahasa 4-bit, vision f16) (§4.2)
9. [ ] **JANGAN sentuh daftar referensi** — tandai `[CITATION NEEDED: ...]` kalau perlu tambahan, biarkan user yang isi (§1.2)

---

## 🔗 Sumber Verifikasi (untuk referensi silang, bukan untuk dikutip langsung di paper tanpa dicek ulang)

- Dataset: https://huggingface.co/datasets/naver-clova-ix/cord-v2
- Model fine-tuned: https://huggingface.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf
- Base model VLM: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
- Gemma 3n/4 E4B architecture: https://ai.google.dev/gemma/docs/gemma-3n
