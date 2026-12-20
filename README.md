# Finance-Bot — asisten pencatatan pengeluaran di Telegram

**Mulai dari [aplikasi demo mandiri `finance_bot/`](finance_bot/README.md).**
FinBot menerima teks atau foto struk rupiah, menampilkan rincian untuk dikonfirmasi,
dan membantu pengguna mencari, meringkas, atau mengekspor catatan mereka. Model
foto **SS-FT** dan model teks **Qwen3.5-4B** berjalan secara lokal melalui
llama-server. Telegram tetap memerlukan internet.

- [Panduan menjalankan demo](finance_bot/README.md) — instalasi, konfigurasi model, dan struktur source.
- [Checklist demo](finance_bot/DEMO_CHECKLIST.md) — contoh interaksi dan pengujian di Telegram.
- [Catatan verifikasi](finance_bot/VERIFICATION.md) — cakupan uji otomatis dan batas hasilnya.

```powershell
Set-Location finance_bot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

Repositori ini memuat kode aplikasi, konfigurasi contoh, dan pengujian sintetis.
Naskah skripsi, berkas penelitian ICAITech, hasil eksperimen, model, token, dan
database pengguna disimpan di luar berkas yang dilacak.

## Versi root v2 (cadangan)

`main.py`, `agent/`, dan `tools/` di root merupakan versi aplikasi terdahulu dengan
database dan konfigurasi tersendiri. Gunakan
[panduan v2](PANDUAN_UJI_FINANCE_BOT_LAB.md) jika perlu menjalankan versi ini.
Paket transfer v2 dapat dibuat lewat `package_bot_lab.py`.

### Status dan batasan v2

- Teks dan foto menghasilkan **draf**; transaksi baru tersimpan setelah pengguna mengonfirmasi.
- Foto default: **SS-FT → adapter/validasi Python → pratinjau → konfirmasi**.
  Qwen3.5-4B menangani teks dan ReAct, bukan menulis ulang ekstraksi foto.
- Profil `ssft` mengambil total, nama dan jumlah baris. Detail nominal item/pajak,
  merchant dan tanggal tidak dipetakan; status selalu belum terverifikasi dan tanggal
  pengganti diberi peringatan. IDR berasal dari deklarasi operator untuk data uji
  yang diketahui rupiah, **bukan deteksi VLM**. Lihat batas kontrak di panduan lab.
- Profil lama VLM → LLM teks masih tersedia dengan `FINANCE_RECEIPT_MODE=legacy_two_stage`
  dan `FINANCE_MODEL_BACKEND=ollama`, untuk kompatibilitas; bukan konfigurasi uji SS-FT.
  Python memakai `Decimal` dan nominal integer dalam satuan 1/100 rupiah.
- Dukungan awal: satu foto berisi satu struk cetak minimarket, kafe, atau restoran,
  pada cakupan IDR yang dijelaskan di atas. Dokumen/PDF, chat grup, edit per item,
  pelatihan model, dan Google Sheets tidak termasuk alur v2.
- Nama hasil pembacaan tetap prediksi model, bukan jaminan identitas barang benar.
- Laporan ringkas bersifat deterministik. Tool analisis saat ini mengembalikan
  ringkasan tersebut, bukan rekomendasi finansial generatif.
- Uji otomatis menggunakan data sintetis dan model/Telegram tiruan. Keberhasilan
  live, akurasi struk nyata, serta latensi pada laptop/PC lab **belum dibuktikan oleh uji ini**.

## Menjalankan

Gunakan Python yang kompatibel dengan dependensi dan buat lingkungan virtual baru.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-bot-lab-lock.txt
```

Konfigurasikan `.env` secara lokal; jangan menimpa `.env` yang sudah ada atau membagikan
token/kredensialnya. Pada folder deployment baru, gunakan `.env.lab.example` dan
`lab_models.example.json`. Profil aplikasi ditentukan oleh:

```dotenv
FINANCE_MODEL_BACKEND=llamacpp
FINANCE_RECEIPT_MODE=ssft
FINANCE_VISION_MODEL=FT
FINANCE_TEXT_MODEL=Q
FINANCE_VISION_URL=http://127.0.0.1:8081
FINANCE_TEXT_URL=http://127.0.0.1:8082
FINANCE_RECEIPT_CURRENCY=IDR
FINANCE_V2_DB_PATH=database/finance_lab_ssft_v1.db
```

Template lama `.env.example` bukan profil lab terbaru. Kode memuat `.env` dengan
`override=True`. Di terminal terpisah, jalankan dua server dari bobot lab yang
hash-nya sudah diperiksa, lalu preflight dan bot:

```powershell
.\.venv\Scripts\python.exe lab_bot.py start-vision
.\.venv\Scripts\python.exe lab_bot.py start-text
.\.venv\Scripts\python.exe lab_bot.py preflight
.\.venv\Scripts\python.exe main.py
```

Perintah terakhir menginisialisasi database v2 lalu memulai polling Telegram.
Jangan menjalankannya bersamaan dengan benchmark yang mengatur residensi model.
Inferensi foto dibatasi satu pekerjaan sekaligus; dijalankan pada thread terpisah
agar event loop tidak diblokir. Panggilan pipeline mempunyai timeout 180 detik per tahap.
Prompt/preprocessing SS-FT mengikuti profil riset; hasil aplikasi tetap memerlukan
uji tersendiri karena Telegram dan kontrak data berbeda. Tidak ada unduhan model otomatis.

## Database dan data lama

Default baru: **`database/finance_v2.db`**, bukan `database/finance.db`.
Path dapat diubah menggunakan `FINANCE_V2_DB_PATH` (path relatif dihitung dari working directory).
Database dan tabel hanya diinisialisasi melalui pemanggilan eksplisit, bukan saat impor modul v2.

Tidak ada migrasi atau penetapan pemilik otomatis untuk data lama. Data lama tidak
akan muncul pada riwayat v2. Migrasi harus dibahas setelah pemilik data dikonfirmasi;
selalu siapkan backup sebelum migrasi apa pun. Menunjuk v2 ke database yang memiliki
tabel legacy `transaksi` akan ditolak.

Entitas:

| Tabel | Peran |
|---|---|
| `app_users` | ID pengguna Telegram, tanpa menyimpan profil/nama pengguna |
| `expense_drafts` | Draf persisten, status, dan identitas permintaan untuk idempotensi |
| `expenses` | Transaksi induk per pengguna, total final, data asli/interpretasi/validasi |
| `expense_items` | Detail item anak; duplikat baris tetap dipertahankan |
| `user_budgets` | Budget kategori per pengguna |

Pemilik berasal dari `Update.effective_user.id` dalam chat pribadi, tidak dari
parameter LLM. Query riwayat, detail, laporan, budget, ekspor, dan penghapusan
selalu dibatasi pemilik. Konfirmasi batch atomik dan idempoten; tombol draf lama
tidak dapat menyetujui draf yang baru. Draf aktif tidak dapat diganti diam-diam.
Satu pesan teks dapat memuat beberapa transaksi; satu struk selalu satu transaksi.

Total struk adalah **total tercetak yang dikonfirmasi**, bukan penjumlahan ulang
yang menimpa total asli. Ringkasan dan Excel menjumlahkan transaksi induk, sehingga
pajak/diskon tidak hilang atau dihitung ganda. Kategori induk mengikuti kategori item
jika semuanya sama; jika campuran digunakan `Lain-lain`. Tidak ada alokasi pajak/diskon per item.

Data asli dan respons model disimpan sebagai data pribadi lokal pada transaksi yang
dikonfirmasi; bukan ground truth. Draf yang dibatalkan dibersihkan, sedangkan draf yang
dikonfirmasi menyisakan penanda idempotensi dan hasilnya. Penghapusan transaksi menghapus
detail anak dan payload transaksi; penanda permintaan tetap ada. Database tidak dienkripsi
oleh aplikasi; lindungi akses perangkat, backup, dan file database.
Foto diproses di memori dan tidak ditulis ke `temp_photos/` oleh alur baru.

## Validasi nominal

Status hanya menilai konsistensi berdasarkan pembacaan yang tersedia:

- `konsisten`: rincian dan hubungan nominal yang tersedia cocok.
- `belum_terverifikasi`: rincian/komponen tidak lengkap atau perlakuannya belum jelas.
- `tidak_konsisten`: terdapat perbedaan nominal atau perhitungan.

**Pada profil legacy dua tahap**, diskon, pajak, layanan, dan pembulatan diproses jika terbaca. Pajak yang sudah
termasuk tidak ditambahkan lagi. Persentase dihitung hanya jika dasar nominal
tersedia; interpretasi LLM dapat merujuk subtotal struk yang tercetak, tetapi tidak
membuat dasar angka baru. Situasi berjenjang yang tidak jelas tidak ditebak.

Pada profil legacy, jika total akhir tidak terbaca, tidak positif, atau mata uang tidak diketahui/bukan IDR,
tidak dibuat draf. Jika total jelas tetapi rincian belum dapat diverifikasi atau
tidak konsisten, pratinjau memperingatkan pengguna; pengguna dapat menyimpan total
tercetak tersebut secara sadar atau membatalkan. Tanggal pengganti hari ini selalu
ditandai jika tanggal asli tidak tersedia/valid.

Pada profil SS-FT, syarat mata uang adalah deklarasi operator IDR dan keluaran tidak
menyatakan mata uang asing. Harga/subtotal item tetap kosong; tidak ada verifikasi
aritmetika rinci. Total harus positif dan lolos parsing ketat. Peringatan IDR dan
kelengkapan tampil sebelum pengguna mengonfirmasi. Ini profil uji, bukan detektor
universal semua struk atau mata uang.

## Perintah

`/start`, `/help`, `/batal`, `/riwayat [kategori]`, `/detail [id]`, `/laporan`,
`/laporan_minggu`, `/laporan_bulan`, `/export`, `/export_semua`, `/budget [kategori] [nominal]`,
`/kategori`, `/hapus [id]`, `/hapus_semua`.

Penghapusan juga meminta konfirmasi, dan hanya menyentuh transaksi pengguna sendiri.
Excel memiliki sheet transaksi, rincian item, dan komponen biaya; tidak dibatasi 1.000
baris dan string model tidak dieksekusi sebagai formula. File ekspor sementara dihapus
setelah pengiriman API selesai. Google Sheets tidak dipanggil sekalipun konfigurasinya
masih ada dalam `.env`.

## Pengujian offline

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

Seluruh database dan workbook pengujian dibuat dalam direktori sementara. Model dan
API Telegram ditirukan; tidak perlu token, Ollama aktif, GPU, atau dataset penelitian.
Jangan gunakan blanket discovery dari root: `test_parse.py` adalah smoke test legacy
yang memanggil model langsung.

Pengujian meliputi isolasi pengguna, rollback batch, konfirmasi berulang/bersamaan,
pemulihan draf, penolakan identitas palsu pada ReAct, validasi nominal, dua tahap
legacy, SS-FT satu panggilan, serta kesesuaian laporan dan Excel. Ini belum menggantikan pengujian
akhir pada struk nyata atau perbandingan dua alur menggunakan keluaran VLM yang sama.

## Waktu respons dan bukti penelitian

Log `request_completed` mencatat durasi sejak handler mulai dipanggil sampai operasi
pengiriman API di dalam handler selesai, termasuk antrean lock/inferensi setelah
handler dimulai. Ini bukan waktu sampai tampilan terlihat di perangkat pengguna,
tidak mencakup antrean sebelum dispatch handler, dan tidak memasukkan waktu berpikir
pengguna. Konfirmasi dicatat sebagai permintaan terpisah. Log tidak memuat identitas
pengguna, isi transaksi, token, prompt, atau respons model.

Metadata tahap model yang disimpan bersama transaksi mencakup alias/tag model, opsi,
hash prompt, wall time, dan statistik Ollama bila tersedia pada profil legacy. Digest model dan
spesifikasi perangkat masih perlu dicatat saat pengujian nyata. Jangan memakai
angka eksperimen paper sebagai akurasi atau latensi aplikasi v2.

## Modul legacy

`tools/database.py`, `parse_receipt.py`, `parse_text.py`, `report.py`, `export.py`,
`google_sheets.py`, dan `agent/prompts.py` dipertahankan untuk provenance/kompatibilitas,
tetapi bukan jalur penyimpanan/pipeline bot v2. **Mengimpor `tools/database.py` masih
menginisialisasi database legacy**. Jangan menjalankan contoh manualnya sebagai tes aman.

