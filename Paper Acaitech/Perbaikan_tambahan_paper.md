## PERBAIKAN & TAMBAHAN UNTUK DRAFT PAPER — Round Terakhir Sebelum Submit

### 1. Lengkapi Section V.C (Ablation Study) — laporkan SEMUA delta, jangan selektif

**Masalah saat ini:** paragraf `menu_items_count` di Section V.C cuma melaporkan 1 dari 3 pasangan LLM (Gemma4 E4B, −5.53pp), padahal ketiganya menunjukkan regresi. Ini bisa terlihat seperti cherry-picking kalau reviewer hitung sendiri dari Table I.

**Ganti paragraf itu dengan versi lengkap:**

menu_items_count F1 — fine-tuning introduces a regression across all LLM pairings:

With Qwen2.5 14B: 0.8095 (FT) vs 0.8571 (Base) → −4.76 pp
With Gemma4 E4B: 0.8636 (FT) vs 0.9189 (Base) → −5.53 pp
With Llama3.1 8B: 0.3333 (FT) vs 0.7097 (Base) → −37.64 pp

Sesuaikan angka di atas persis dengan Table I final (cek ulang kalau ada perubahan data terbaru).

---

### 2. Cek sitasi referensi [8] (HELM) — pastikan terpakai atau hapus

Cek seluruh isi paper (Introduction, Related Work, Methodology, Results, Discussion, Conclusion) — apakah teks `[8]` benar-benar muncul di badan paper (bukan cuma di daftar References).

- **Kalau TIDAK ditemukan sitasi [8] di manapun:** tambahkan 1 kalimat yang relevan, contoh di Related Work bagian B atau di Methodology bagian E (Evaluation Metrics), semacam:
  > "Following holistic evaluation principles that jointly assess efficiency and quality [8], our evaluation combines inference speed metrics with extraction accuracy metrics rather than treating them in isolation."
- **Atau, kalau tidak ada tempat yang pas:** hapus entri [8] dari daftar References, dan renumber semua sitasi setelahnya (referensi [9] jadi [8], dst. — cek ulang SEMUA nomor sitasi di seluruh teks ikut berubah, jangan cuma di daftar pustaka).

Lakukan pengecekan yang sama untuk referensi lain juga (pastikan tidak ada nomor referensi lain yang ternyata juga tidak pernah disitasi di badan teks) — kalau ketemu, laporkan ke saya dulu sebelum dihapus, jangan dihapus otomatis.

---

### 3. Generate Figure 2 — Pareto Scatter Plot (F1 vs Total Latency)

Buat script Python (pakai matplotlib, style publication-quality 300 DPI) yang menghasilkan scatter plot dari Table I + Table II data (9 titik, P1-P9):

- Sumbu X: Total Latency (s) — dari Table II
- Sumbu Y: Overall F1 — dari Table I
- Setiap titik diberi label "P1" s.d. "P9"
- **Highlight P5 secara visual berbeda** (warna kontras, misal merah/emas, atau lingkaran lebih besar) — karena P5 adalah Pareto-optimal
- Judul: "Pareto Frontier: Extraction Accuracy vs. Inference Latency"
- Label sumbu: "Total Latency (seconds)" dan "Overall F1-Score"
- Simpan sebagai `figure2_pareto.png`, 300 DPI, `bbox_inches="tight"`

---

### 4. Generate Figure 3 — Ablation Delta Grouped Bar Chart

Buat script Python (matplotlib) untuk grouped bar chart:

- 3 kelompok di sumbu X: "Qwen2.5 14B", "Gemma4 E4B", "Llama3.1 8B"
- 2 bar per kelompok: delta `total_price` F1 dan delta `menu_items_count` F1 (FT − Base, dalam persentase poin)
- **Warna hijau untuk delta positif, merah untuk delta negatif** (bukan warna seragam — supaya langsung kelihatan mana yang membaik/memburuk)
- Tambahkan garis horizontal di y=0 sebagai baseline
- Tampilkan angka delta di atas/bawah tiap bar (data label)
- Judul: "Effect of CORD-v2 Fine-Tuning on Extraction Accuracy by Field"
- Label sumbu Y: "F1 Delta (percentage points, FT − Base)"
- Simpan sebagai `figure3_ablation_delta.png`, 300 DPI

Gunakan data delta yang SAMA PERSIS dengan yang sudah diperbaiki di poin #1 di atas (6 nilai: 3 LLM × 2 field).

---
