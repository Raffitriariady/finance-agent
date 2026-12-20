# Pengujian Finance-Bot: SS-FT foto + Qwen3.5-4B teks

**Profil:** `bot-v2-ssft-v1`, disiapkan 7 Desember 2026.
**Status:** implementasi dan tes offline tersedia. Panduan ini BUKAN hasil lulus
Telegram/GPU nyata. Isi hasil aktual hanya setelah pengujian di PC lab.

## 1. Yang berubah

| File | Perubahan |
|---|---|
| `tools/model_client.py` | Klien llama-server lokal, timeout, penolakan respons terpotong/reasoning; dipakai parser langsung dan ReAct. |
| `tools/ssft_receipt.py` | Adapter JSON asli SS-FT/CORD ke satu transaksi dengan item anak; tanpa inferensi kedua. |
| `tools/receipt_pipeline.py` | Default foto SS-FT satu panggilan, resize 1.200 px/JPEG 85; teks memakai model Q. Profil dua tahap lama masih tersedia secara eksplisit. |
| `agent/agent.py` | ReAct menggunakan backend yang sama; periode minggu/bulan lalu diperbaiki pada rute langsung. |
| `main.py` | Pesan proses foto sesuai profil SS-FT; batas konfirmasi/pemilik tetap dipertahankan. |
| `tools/expense_views.py` | Daftar nama, jumlah baris, total dan peringatan disajikan Python, bukan LLM. |
| `lab_bot.py` | Periksa hash bobot/server, launcher dua server, preflight, dan smoke teks opsional. |
| `.env.lab.example`, `lab_models.example.json` | Template deployment uji dan path/hash model yang sama dengan eksperimen. |
| `requirements-bot-lab.txt`, `requirements-bot-lab-lock.txt` | Dependensi bot aktif; lock hasil lingkungan verifikasi, tanpa Google Sheets/Ollama. |
| `tests/` | Regresi aplikasi, klien model, adapter SS-FT, dan fault injection sementara. |

Tidak diubah: `.env` pribadi, kredensial, database, DOCX skripsi, hasil eksperimen,
dan runner riset. Import aplikasi tidak menginisialisasi SQLite atau memulai polling.

### Pembagian tugas

```text
Foto Telegram -> SS-FT (FT) -> parse/validasi/format Python -> draf -> konfirmasi -> SQLite
Teks pengeluaran -> Qwen3.5-4B (Q) -> validasi Python -> draf -> konfirmasi -> SQLite
Perintah/pertanyaan -> rute langsung atau ReAct Q -> tools berskop pengguna
```

Riwayat, laporan dan perintah slash tertentu diproses langsung oleh kode. Jangan
mengklaim semua fitur selalu memanggil Q. Jalur foto bukan FT-Q: Q tidak membaca
atau menulis ulang hasil struk. Q juga tidak mempunyai hak mengonfirmasi transaksi.

## 2. Batas kontrak data: baca sebelum menguji

- Prompt foto identik dengan prompt Stage 1 eksperimen. Keluaran checkpoint
  dapat berupa JSON CORD bersarang, bukan selalu tepat tiga key datar. Adapter
  mengambil total, nama menu utama, dan jumlah baris; duplikat tidak dihapus.
- Adapter aplikasi tidak mengimpor runner/dataset/NumPy penelitian. Parsing uang
  sengaja lebih ketat daripada normalisasi untuk scoring riset.
- Harga item, qty, subtotal, pajak/diskon, merchant dan tanggal **tidak dipetakan**
  pada profil ini, meskipun sebagian mungkin ada pada JSON mentah. Harga item
  tetap kosong, kategori `Lain-lain`, tanggal memakai hari pencatatan dengan
  peringatan bahwa itu tanggal pengganti. Tidak ada tanggal struk hasil tebakan.
- Status foto adalah `belum_terverifikasi`; tidak ada klaim aritmetika rincian cocok.
  Total hasil pembacaan tetap dipakai, bukan diganti oleh jumlah item.
- `FINANCE_RECEIPT_CURRENCY=IDR` adalah **pernyataan operator** bahwa data uji sudah
  diketahui rupiah. Ini bukan deteksi mata uang. Draf memperingatkan hal tersebut.
  Tanpa deklarasi ini jalur foto ditolak. Keluaran yang eksplisit menyatakan mata
  uang asing juga ditolak, tetapi deteksi semua struk asing belum didukung.
- Kirim hanya struk CORD-v2 yang diketahui IDR, satu struk per foto. Jangan gunakan
  profil ini sebagai bukti kemampuan umum membedakan mata uang atau jumlah struk.
- JSON/total/item yang tidak dapat digunakan ditolak; tidak ada retry otomatis
  memakai LLM lain. Pembatalan/konfirmasi tetap menjadi hak pemilik melalui Telegram.
- Telegram dapat mengompresi foto. Kualitas dan waktu aplikasi tidak otomatis sama
  dengan eksperimen JPEG di benchmark. Inferensi lokal; pengiriman lewat Telegram
  tetap memakai layanan eksternal.

**Implikasi U04:** skenario lama meminta perbandingan subtotal/rincian dan total.
Profil tiga atribut tidak menyediakan dasar untuk verifikasi itu. U04 versi lama
harus dicatat **belum didukung/tidak memenuhi kriteria**, bukan lulus karena total
tampil. Sebelum pelaksanaan, sepakati revisi U04 menjadi: "total tidak ditimpa
perhitungan, rincian hilang ditandai, dan peringatan belum terverifikasi tampil".
Simpan kedua definisi dalam catatan perubahan protokol. Tes aritmetika validator
lama tetap tes offline komponen, bukan bukti foto SS-FT mengeluarkan rincian lengkap.

## 3. Cara memindahkan kode ke PC lab

**Disarankan: deployment baru, jangan menimpa folder penelitian/data lama.**

1. Salin `skripsi/PAKET_UJI_FINANCE_BOT_LAB_20261207.zip` ke PC lab.
2. Ekstrak, misalnya menjadi `D:\FinanceBotLab`. Pastikan `main.py`, `agent/`,
   `tools/`, `tests/`, `lab_bot.py`, dan panduan ini langsung berada di folder itu.
   Jalankan seluruh perintah dari folder tersebut.
3. Paket hanya memuat kode aktif, tes sintetis, template dan panduan. Tidak ada
   `.env`, token, database, transaksi, foto pribadi, venv, bobot model atau arsip riset.
4. Jika menyalin manual dari repo, gunakan **seluruh isi paket aktif**, bukan hanya
   lima file yang berubah. `expense_store.py`, `expense_service.py`, validator,
   views, prompts dan tools v2 harus ikut; versi lama di PC lab bisa tidak cocok.
5. Bobot GGUF, projector f16, dan folder llama-server lengkap/DLL tetap memakai
   instalasi eksperimen yang sudah ada. Jangan menyalin hanya EXE tanpa DLL.

`PACKAGE_MANIFEST.json` di ZIP memuat SHA-256 file paket. Tidak perlu `git pull`
atau membawa seluruh folder paper. Untuk membuat ulang paket setelah perbaikan:

```powershell
python -B package_bot_lab.py --output skripsi/PAKET_UJI_FINANCE_BOT_LAB_20261207.zip
```

Paket yang sudah ada tidak ditimpa. Gunakan nama versi baru untuk percobaan baru.

## 4. Persiapan lingkungan — terminal PowerShell

Gunakan Python 3.12 yang bekerja (lab sebelumnya 3.12.16). Tidak perlu aktivasi
venv, sehingga kebijakan eksekusi PowerShell tidak perlu dilonggarkan.

```powershell
Set-Location 'D:\FinanceBotLab'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-bot-lab-lock.txt
```

Jika versi Python berbeda dan lock tidak kompatibel, pakai
`requirements-bot-lab.txt`, lalu simpan `pip freeze` aktual. Jangan memperbaiki
lingkungan virtual dari mesin lain.

Pada **folder deployment baru yang belum memiliki `.env`/konfigurasi**, salin:

```powershell
Copy-Item .env.lab.example .env
Copy-Item lab_models.example.json lab_models.json
New-Item -ItemType Directory -Path lab_bot_results -Force
```

Jangan jalankan dua perintah salin itu di atas konfigurasi yang sudah terisi.
Isi `TELEGRAM_BOT_TOKEN` pada `.env` secara lokal. Sebaiknya gunakan bot uji dari
BotFather. Jangan mengirim token ke ChatGPT, tangkapan layar, atau hasil uji.

Isi `.env` lain pada template sudah menunjuk FT/Q di port 8081/8082 dan database
baru `database/finance_lab_ssft_v1.db`. Jangan arahkan ke `finance.db` atau database
pribadi. `.env` dimuat dengan `override=True`; mengubah variabel shell saja dapat
kalah oleh isinya. Template `.env.example` lama bukan profil lab ini.

Edit **path** di `lab_models.json` bila lokasi berkas berbeda. Contoh path D:/HF_CACHE
dan D:/RAGAS diambil dari manifest eksperimen, bukan jaminan folder itu masih ada.
Hash/revisi merupakan identitas model eksperimen; jangan menggantinya untuk
melewati kegagalan. FT memerlukan projector **pasangan FT**, bukan projector VLM dasar.

## 5. Pemeriksaan sebelum menyalakan model

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v 2>&1 | Tee-Object lab_bot_results/offline-tests.txt
.\.venv\Scripts\python.exe lab_bot.py check-files
.\.venv\Scripts\python.exe lab_bot.py inventory | Tee-Object lab_bot_results/inventory.txt
.\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding utf8 lab_bot_results/packages.txt
```

Hasil suite yang diharapkan pada versi paket ini: **90 tes, OK**. Ini tetap hasil
offline/mock, bukan 90 uji nyata. Simpan output aktual PC lab; jangan menyalin
hasil verifikasi laptop sebagai hasil lab.

`check-files` membaca/hash sekitar beberapa GB file, lalu memeriksa `--version`;
tidak memuat model untuk inferensi, tidak mengubah bobot atau database. Bila path
salah, sesuaikan path. Bila hash/build beda, periksa bersama sebelum melanjutkan.

Pastikan tidak ada benchmark, bot lama, atau penelitian lain memakai GPU yang sama.
Cek `nvidia-smi`. Jangan mematikan proses orang lain atau menjalankan benchmark
yang mengosongkan residensi model. Jika `CUDA_VISIBLE_DEVICES` diatur, catat dan
pastikan pemetaan `CUDA0` benar, bukan mengubah pembatasan GPU milik lab sembarangan.

## 6. Menjalankan — empat terminal

Semua terminal berada di `D:\FinanceBotLab`; gunakan venv yang sama.

### Terminal A — SS-FT foto

```powershell
.\.venv\Scripts\python.exe lab_bot.py start-vision
```

### Terminal B — Qwen3.5-4B teks

```powershell
.\.venv\Scripts\python.exe lab_bot.py start-text
```

Tunggu kedua server siap. Launcher menggunakan build 12774, satu GPU CUDA0,
context 4.096, parallel 1, kuantisasi Q4_K_M dan reasoning dinonaktifkan. Qwen
dijalankan text-only `--no-mmproj`. Kedua server resident adalah keadaan aplikasi,
bukan konfigurasi SS-FT saja pada tabel benchmark. Tidak ada auto-download atau
penghentian proses lain. Port terpakai ditolak, bukan direbut.

### Terminal C — preflight lalu Telegram

```powershell
.\.venv\Scripts\python.exe lab_bot.py preflight
.\.venv\Scripts\python.exe lab_bot.py preflight --smoke
.\.venv\Scripts\python.exe -B main.py 2>&1 | Tee-Object lab_bot_results/bot.log
```

`preflight` hanya `/health` dan `/v1/models`: tanpa inferensi atau Telegram/SQLite.
`--smoke` menambahkan **satu inferensi teks sintetis Qwen** (makan siang 25.000),
tanpa draf/database. Baru `main.py` menginisialisasi database uji dan memulai polling.
Pastikan hanya satu proses polling memakai token itu (hindari Telegram Conflict).

### Terminal D — GPU dan fault injection terisolasi

```powershell
nvidia-smi
.\.venv\Scripts\python.exe -B -m unittest tests.test_lab_scenarios -v 2>&1 | Tee-Object lab_bot_results/fault-tests.txt
```

Fault tests selalu menggunakan database sementara dan Telegram/model mock. Tidak
menyuntikkan kegagalan ke database bot yang sedang berjalan. Tidak perlu GPU.

Untuk berhenti, Ctrl+C pada C, kemudian B dan A. Hentikan hanya server yang kita
jalankan. Jangan menghapus database antar percobaan; pakai nama DB baru untuk sesi
baru bila perlu, dan catat keterkaitannya dengan bukti.

## 7. Urutan uji praktis

Siapkan dua akun Telegram A/B, satu bot uji, Excel/LibreOffice, dan foto CORD-v2
yang sudah tersedia di PC lab. Tidak perlu koleksi foto primer baru. Jangan
menjalankan ulang akurasi 100 struk untuk uji fitur ini.

Sebelum mulai, salin [`docs/template_uji_finance_bot_v2.csv`](docs/template_uji_finance_bot_v2.csv)
ke folder hasil di luar Git. Isi
tanggal, versi kode (`PACKAGE_MANIFEST.json`), konfigurasi, masukan/ID CORD, kondisi
awal, tindakan, hasil aktual, status dan bukti. Semua baris template awalnya
`belum_dijalankan`, bukan lulus.

### A. Smoke end-to-end terlebih dahulu

1. A: `/start`, kemudian `/riwayat`. Database uji awal seharusnya kosong.
2. A: `hari ini makan siang 25000 rupiah`. Periksa draf nominal 25.000; **belum simpan**.
3. A: `/riwayat` dan `/laporan`: transaksi baru belum masuk. Pilih Simpan.
4. A: `/riwayat`, `/detail ID`, `/laporan`: tepat satu transaksi teks senilai 25.000.
5. A: kirim satu CORD yang sudah diketahui terbaca, **sebagai foto**, bukan dokumen.
6. Cocokkan nama/total draf dengan gambar. Jangan menjadikan hasil lama sebagai
   jaminan keluaran baru benar. Catat ID gambar, versi file/hash, dan perubahan
   kompresi Telegram bila ada. Periksa peringatan IDR, tanggal pengganti, rincian hilang.
7. Simpan foto itu. Riwayat bertambah tepat satu transaksi struk, bukan per item.
8. A: `/export_semua`. Buka workbook dan cocokkan total transaksi induk serta nama
   item, termasuk duplikat. Harga/subtotal item kosong memang batas profil.

Jika tahap ini gagal, simpan bukti gagal dan log dahulu. Jangan mengisi seluruh
skenario sebagai lulus. Perbaikan kode harus mendapat versi/percobaan baru.

### B. Matriks U01–U13

| ID | Tindakan dan hasil yang harus diperiksa | Bentuk bukti |
|---|---|---|
| U01 | Teks nominal jelas -> draf -> belum masuk riwayat -> Simpan -> total benar. Tambahkan input ambigu sebagai subkasus: harus klarifikasi/ditolak. | Telegram nyata, draf/riwayat/laporan sebelum–sesudah. |
| U02 | Foto CORD -> hanya SS-FT -> daftar nama/total/jumlah baris -> Simpan -> satu induk dengan item anak. Nilai yang salah tetap dicatat salah. | Telegram nyata dan detail transaksi; metadata model tersimpan lokal. |
| U03 | Foto dengan total sengaja ditutup memakai salinan gambar sekunder. Draf tidak boleh dianggap valid bila total gagal terbaca. Model dapat menebak total: bila terjadi, catat gagal pada subkasus itu. Tidak ada garansi deteksi semua non-struk. | Gambar turunan/ID sumber dan tangkapan respons; tes kegagalan parsing tambahan tersedia offline. |
| U04 | Catat keterbatasan kontrak di §2. Uji revisi: total tidak diganti, rincian hilang ditandai, status belum terverifikasi. U04 aritmetika lama belum didukung. | Definisi awal/revisi terpisah, draf dan detail nyata. |
| U05 | Buat draf -> Batal -> riwayat tidak bertambah -> masukan baru tetap bisa dibuatkan draf. | Telegram nyata. |
| U06 | Simpan sekali, ulangi `ya`; tidak ada duplikasi. Buat draf baru, coba tombol draf lama bila masih ada; tidak boleh menyetujui draf baru. Keyboard yang sudah hilang dapat membuat subkasus live tidak dapat dilakukan. | Live untuk ulang `ya`; tes callback berulang/stale offline sebagai pelengkap, jangan dilabeli klik nyata. |
| U07 | Buat draf pending, Ctrl+C hanya bot C, jalankan lagi `main.py`, `/start`, pastikan draf pemilik yang sama pulih lalu putuskan. | Telegram nyata, catatan restart dan riwayat. |
| U08 | B simpan transaksi sintetis 9.000. A/B cek riwayat, detail ID akun lain, laporan, ekspor. Tidak ada kebocoran. Draf akun A tidak muncul pada B. | Dua akun nyata dengan alias A/B pada laporan; identitas asli disamarkan. |
| U09 | Jalankan fault test insert item gagal: induk dan item rollback, draf tetap pending, retry berhasil tepat satu. Jangan merusak DB live. | `test_U09_item_insert_failure_rolls_back_parent_and_can_retry`; bukti injeksi gangguan terisolasi, bukan murni black-box live. |
| U10 | `/riwayat`, `/detail ID` transaksi sendiri sesudah Simpan; nominal dan pemilik sesuai. | Telegram nyata. |
| U11 | `/laporan`, `/laporan_bulan`, `/export_semua`. Total induk cocok, workbook terkirim/dapat dibuka, akun lain tidak ikut. | Telegram nyata dan workbook uji. |
| U12 | Setelah draf sebelumnya selesai, matikan A saja, kirim foto baru: pesan gagal/tidak ada transaksi baru; hidupkan A kembali. Matikan B, kirim teks baru; hal yang sama. Kegagalan kirim Excel diperiksa lewat fault test mock. | Live untuk server mati; fault test terpisah untuk API kirim gagal, jangan digabung sebagai seluruhnya live. |
| U13 | Di grup uji kirim teks/foto: gunakan chat pribadi, tidak boleh ada catatan grup. Tes konfirmasi draf asing memakai mock karena callback pemilik lain tidak mudah diuji dari UI Telegram. | Grup nyata + `test_second_user_cannot_confirm_foreign_callback`, dipisah statusnya. |

Subkasus lain yang berguna: `/hapus ID` Batal lalu Simpan (milik sendiri),
`/budget Makanan & Minuman 500000`, `/kategori`, dokumen/PDF ditolak. Catat sebagai
kasus tambahan, jangan diam-diam mengubah denominator U01–U13.

### C. Memastikan Qwen bukan sekadar terpasang

Masukan teks pengeluaran di U01 memanggil Qwen melalui parser langsung. Untuk
menjalankan **ReAct**, coba pertanyaan yang tidak terkena rute langsung, misalnya
`Berapa total pengeluaranku?`. Periksa log `react_model_request`, tool yang dipilih,
dan kesesuaian jawaban dengan `/laporan_bulan`. Catat bila jawaban/model salah.
`/laporan` atau kata "laporan" saja biasanya rute deterministik, bukan bukti ReAct.
Keberhasilan beberapa kasus ini bukan bukti Qwen terbaik untuk semua tugas agen.

## 8. Bukti dan pelaporan Bab V

Simpan folder hasil dengan subfolder `screenshots/`, `exports/` dan catatan per
percobaan. Hash input CORD dan screenshot dapat dicatat memakai:

```powershell
Get-FileHash 'D:\lokasi-data-cord\cord-test-000.jpg' -Algorithm SHA256
```

Catat ID sumber dan cara membuat turunan U03. Gambar turunan untuk uji kegagalan
aplikasi bukan tambahan data primer atau pengganti sampel evaluasi CORD yang dibekukan.

Laporan tiap kasus membedakan **lulus, gagal, belum dijalankan, belum didukung**.
Jika satu ID punya beberapa subkasus, laporkan per subkasus; jangan meluluskan ID
yang baru sebagian teruji. Hitung denominator hanya dari kasus yang benar-benar
dijalankan. Tidak perlu memaksakan angka "100% berhasil".

- Bab IV: rancangan, pembagian SS-FT/Q, kontrak IDR dan batas rincian, perubahan U04.
- Bab V §5.2.5: hasil aktual dan bukti; pisahkan live/model nyata, mock/offline,
  dan fault injection. §5.3.4 membahas apakah penerapan memenuhi kebutuhan.
- Bab VI: baru perbarui kesimpulan penerapan berdasarkan hasil itu.
- Angka 0,9084 dan 1,980 detik tetap hasil eksperimen yang berbeda, bukan skor
  akurasi dan latensi end-to-end bot. Jangan menghitung ulang tabel eksperimen.
- `request_completed ... backend_seconds` berakhir pada penyelesaian panggilan API,
  bukan saat tampilan terlihat di ponsel; jangan menyebutnya waktu visual Telegram.

**Privasi:** jangan bagikan `.env`, database, token, username/ID Telegram nyata,
URL request bertoken, atau isi transaksi pribadi. Gunakan masukan sintetis dan
CORD. Respons model dan metadata disimpan lokal di payload transaksi; perlakukan
DB sebagai privat. Log server mentah juga jangan diunggah tanpa peninjauan.
Untuk meminta bantuan, kirim pesan error yang disamarkan, hasil offline, versi
paket, dan baris template yang relevan; tidak perlu mengirim database mentah.

## 9. Jika menemui masalah

- **Model/path tidak ditemukan:** edit lokasi di `lab_models.json`, bukan hash.
- **Port 8081/8082 terpakai:** cek terminal milikmu. Jangan kill proses global.
- **Out of memory:** simpan pesan error, `nvidia-smi`, konfigurasi. Hentikan server
  milikmu saja. Jangan mengubah quantization/context diam-diam lalu mengklaim sama
  dengan protokol sebelumnya. Bahas perubahan sebagai profil aplikasi baru.
- **Respons terpotong/reasoning:** pastikan kedua server dijalankan lewat launcher,
  build/argumen cocok, dan model Q benar. Jangan aktifkan fallback model lain.
- **Foto terkirim sebagai dokumen:** kirim ulang sebagai foto; PDF/dokumen belum didukung.
- **Laporan kosong:** transaksi masih pending, akun berbeda, atau periode berbeda.
  Foto memakai tanggal pengganti hari pencatatan; jangan menganggap tanggal CORD terbaca.
- **Telegram Conflict:** hentikan polling bot dengan token sama di mesin/terminal lain.
- **Kode diperbaiki:** arsipkan bukti gagal, buat paket/versi baru, ulangi kasus
  terdampak dan regresi. Jangan menghapus catatan gagal atau mengganti hasil beku.
