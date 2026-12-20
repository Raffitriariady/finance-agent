# Finance-Bot — demo percakapan lokal

Aplikasi mandiri **3.2.0-demo**, terpisah dari kode root versi lama dan artefak
penelitian. Folder ini dapat disalin sendiri ke PC lab. Tidak memerlukan folder
skripsi/paper, dataset, Ollama, Google Sheets, atau server/cloud model berbayar.
**Internet tetap diperlukan untuk Telegram** dan instalasi dependensi awal.

## Yang berubah

- Riwayat dan pertanyaan total yang jelas langsung membaca catatan, tanpa
  menunggu antrean model. Pesan pencatatan yang jelas masuk ke parser tanpa
  panggilan pemilihan aksi; Simpan tetap membutuhkan konfirmasi.
- Kalau habis meminta “cek riwayat minggu ini”, lanjut “kalau minggu kemarin?”
  untuk melihat riwayat minggu lalu. Bisa juga “cari transaksi kopi” untuk
  mencari di nama transaksi, toko, dan item struk, lalu “detail transaksi #3”.
- Dari hasil pencarian, “lihat yang kedua” membuka baris kedua yang tadi
  ditampilkan. Setelah membuka transaksi, “ganti kategori ke makanan”
  menampilkan pratinjau perubahan untuk catatan itu. “Hapus yang tadi”
  tetap memerlukan konfirmasi penghapusan.
- “Set budget makan Rp500 ribu” menetapkan batas bulanan. “Sisa budget makan
  berapa?” membandingkannya dengan pengeluaran kategori tersebut yang sudah
  disimpan bulan ini. Budget hanya acuan; pencatatan tidak diblokir.
- Untuk merapikan catatan, bilang “hapus transaksi #3”, “hapus transaksi
  terbaru”, “hapus riwayat minggu lalu”, atau “hapus semua riwayat”. FinBot
  menampilkan cakupan, jumlah, dan total sebelum menghapus. Tekan **Hapus**
  atau balas **ya hapus**. “Hapus pengeluaran” tanpa sasaran akan ditanya balik.
- Qwen menulis perkenalan, sapaan, jawaban kemampuan, dan ucapan terima kasih
  dengan persona FinBot. Pesan seperti “siapa kamu?” langsung masuk ke penulis
  balasan, tanpa inferensi pemilihan tool. Jika Qwen lambat, gagal, atau mengirim
  format yang tidak sah, balasan cadangan tetap tersedia. Daftar lengkap di `/help`.
- Topik di luar peran pencatat pengeluaran diarahkan kembali ke fungsi FinBot.
  Untuk pertanyaan campuran yang dapat dipisahkan, bot hanya menjawab bagian
  catatan pengeluaran, tanpa membuat draf karena topik lain.

- Ngobrol langsung: “berapa nih pengeluaran aku bulan ini”, lalu “kalau makan
  aja?” atau “kalau bulan lalu?”. Qwen memilih tool/filter; Python mengambil dan
  menghitung data milik akun. Qwen menyusun kalimat dengan penanda fakta; Python
  menyisipkan nominal, jumlah transaksi, dan periode dari tool. Total disampaikan dulu;
  lanjutkan “boleh lihat rinciannya?” atau “rincian per kategori” bila diperlukan.
- SQLite menyimpan filter percakapan dan ID transaksi yang baru ditampilkan,
  tanpa menyimpan teks percakapan atau total. Rujukan kedaluwarsa bersama
  konteks; memilih kategori atau menghapus selalu memeriksa akun dan ID.
  Untuk menghindari perkenalan berulang,
  sampai tiga giliran obrolan ringan per akun digunakan dari memori sementara.
  Cache dibatasi, kedaluwarsa (default 30 menit), dan hilang saat proses restart.
  `/reset_konteks` mengosongkan konteks tanpa menghapus transaksi.
- Pertanyaan baca tetap bisa dijawab ketika ada draf. Draf belum dikonfirmasi
  tidak masuk laporan; pencatatan baru tidak menimpa draf lama.
- Satu pembayaran lewat teks dapat berisi beberapa item. Contoh: makan siang
  dengan nasi Rp12.000 dan es teh Rp4.000 menjadi **satu transaksi Rp16.000**.
  Jika pesan juga menyebut pembayaran lain, misalnya parkir, pembayaran lain
  tetap dicatat terpisah. Jika nominalnya bertentangan, FinBot bertanya dulu.
- Tampilan sebelum Simpan mengikuti bot awal: daftar item, total, dan “Mau
  kusimpan?”. Tekan **Lihat rincian** untuk memeriksa nama asli, angka yang
  belum terbaca, atau mode foto. Catatan lama dibaca seperti semula.
- SS-FT mempertahankan nama, qty, harga satuan dan subtotal baris **jika tersedia**.
  Satu baris berisi 2 pcs tetap satu baris dengan qty 2. Duplikat tetap ada.
- Kalau total akhir tidak terbaca tetapi subtotal dan penyesuaiannya cukup
  jelas, FinBot menunjukkan **Total perkiraan**. Contoh: Rp82.313 + pajak
  Rp8.231 → Rp90.544. Jika subtotal hilang, FinBot dapat menjumlahkan baris
  yang terbaca ketika dasar biaya cukup jelas. Terapkan **Simpan perkiraan**
  hanya setelah memeriksanya.
- Kalau angkanya belum cukup, rincian tetap ada dalam draf. **Baca ulang**
  meminta SS-FT membaca bagian bawah foto yang sama; jika foto terpotong,
  kirim foto sambungan dengan caption **`bagian bawah struk`**. Kalau tahu
  nominal yang benar, balas “totalnya Rp90.544”. Nominal pengguna ditampilkan
  terpisah dari total yang tercetak; perubahan menampilkan tombol Simpan baru.
- `/pengaturan`: **Satu tahap** (default) atau **Dua tahap**, disimpan per akun dan
  persisten setelah restart. Perubahan berlaku pada foto berikutnya, bukan draf aktif.
- Tahap kedua Qwen hanya menyarankan label/kategori per indeks. Nominal, qty,
  sumber asli dan urutan baris tidak dapat ditulis ulang. Gagal tahap kedua
  dilaporkan; tidak ada fallback diam-diam ke satu tahap.
- Tombol **Ganti kategori** memungkinkan pengguna memilih kategori induk
  sebelum Simpan; nominal tidak diubah. Ringkasan kategori memakai transaksi
  induk, bukan menjumlahkan nama item/qty lagi.
- Konfirmasi tetap eksplisit dan idempoten. Satu foto -> satu transaksi induk
  dengan item anak. Akun lain tidak dapat membaca/mengonfirmasi draf atau transaksi.

Ini pematangan demo, **bukan klaim sistem telah disertifikasi production-ready**.
Model lokal dan Telegram nyata pada versi baru tetap perlu dicoba di PC lab.
Checklist demo: [DEMO_CHECKLIST.md](DEMO_CHECKLIST.md).

## Struktur source code

```text
finance_bot/
├── main.py                 Entrypoint Telegram
├── run_models.py           Launcher dan pemeriksaan server lokal
├── finbot/
│   ├── agent/              Routing percakapan, prompt, dan persona FinBot
│   ├── tools/              Pencatatan, struk, SQLite, riwayat, laporan, dan Excel
│   ├── telegram_app.py     Handler chat, tombol, dan konfirmasi
│   ├── config.py           Konfigurasi lokal aplikasi
│   └── models.py           Klien llama-server lokal
└── tests/                  Tes offline
```

Folder `agent/` dan `tools/` berada di namespace `finbot`, sehingga paket
demo dapat berjalan sendiri tanpa mengimpor modul root proyek lama.

## Model yang digunakan

Sebagai referensi, source lama (`7de7fae`) memakai Ollama. Fallback di kode
adalah Qwen2.5-3B-Instruct Q4_K_M untuk agen/parser teks dan `qwen2.5vl:3b`
untuk foto. `.env.example` waktu itu memberi contoh `gemma4` dan `llava`; tag
yang aktif saat screenshot tidak dapat dipastikan dari konfigurasi contoh.
Konfirmasi foto yang ringkas berasal dari formatter Telegram, bukan dari
model yang menulis ulang hasil ekstraksi.

| Peran | Model | Cara eksekusi |
|---|---|---|
| Foto, kedua mode | SS-FT: Qwen3-VL 4B adaptasi struk publik, Q4_K_M | Alias `FT`, projector **f16 pasangan FT** |
| Percakapan, parser teks, label tahap kedua | Qwen3.5-4B Q4_K_M | Alias `Q`, **text-only / tanpa projector** |

`models.example.json` memuat revisi, SHA-256, dan contoh path file yang digunakan
pada paket 7 Desember. Launcher memeriksa file dan build llama-server **12774 /
171527522** sebelum menjalankan server. Alias tidak menjadi pengganti pemeriksaan
hash. Tidak ada download atau penggantian model otomatis.

Kedua model dapat resident bersamaan pada GPU yang dipilih. Permintaan aplikasi
diantrikan agar hanya satu pekerjaan inferensi berjalan sekaligus. Pemakaian VRAM
aplikasi bukan angka benchmark SS-FT saja. Jangan jalankan bersama benchmark yang
mengatur residensi model atau penelitian lain pada GPU yang sama.

## Persiapan PC lab — PowerShell

**Sudah memakai versi demo sebelumnya?** Hentikan polling bot demo. Ekstrak ZIP revisi
dan salin isinya ke folder demo yang sama, dengan mengganti file kode yang lama.
Paket tidak berisi `.env`, `models.json`, atau `data/`, sehingga pengaturan dan
catatan demo tetap ada. Jika kedua llama-server yang sama masih siap, cukup ulangi
preflight dan jalankan kembali `main.py`. Cek log startup menunjukkan `3.2.0-demo`.
Database demo yang sudah ada bisa dipakai langsung.

**Untuk pemasangan pertama, gunakan folder baru**, misalnya `D:\FinanceBotDemo`, dengan `main.py` langsung di
dalamnya. Jangan menimpa deployment 7 Desember atau database lama.

```powershell
Set-Location 'D:\FinanceBotDemo'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Gunakan Python 3.12 atau 3.13 yang bekerja; jangan memindahkan venv antar-PC.
Verifikasi offline di mesin pengembangan memakai Python 3.13; ulangi suite pada
interpreter lab. Jika instalasi lock gagal, laporkan error, jangan mengganti versi
dependensi diam-diam sebelum sidang.

Pada folder baru yang **belum memiliki** konfigurasi:

```powershell
Copy-Item .env.example .env
Copy-Item models.example.json models.json
```

Isi token bot uji pada `.env` secara lokal. Sesuaikan **path** EXE, GGUF dan projector
pada `models.json` jika lokasi lab berbeda; pertahankan hash untuk memastikan
model yang sama. Folder runtime beserta DLL tetap diperlukan. Opsional isi
`FINBOT_ALLOWED_USERS` dengan ID numerik akun penguji agar pemakaian demo dibatasi.
Kosong berarti semua akun chat pribadi boleh memakai bot dengan data terpisah.

Hanya `.env` folder aplikasi ini yang dimuat saat startup, tidak mencari `.env`
di folder induk. Variabel baru memakai prefiks `FINBOT_`, bukan konfigurasi root
lama `FINANCE_`/`OLLAMA_`. Default SQLite adalah `data/finance_bot_demo.db`, ditambatkan
ke folder aplikasi. Database lama tidak dimigrasikan atau diberi pemilik otomatis.

## Periksa sebelum demo

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_models.py check-files
.\.venv\Scripts\python.exe run_models.py inventory
```

Suite pertama **tidak memanggil model/Telegram** dan memakai database sementara.
`check-files` menghitung hash beberapa GB bobot dan memeriksa versi EXE, tanpa
inferensi. `inventory` membaca info GPU. Jika path/hash berbeda, berhenti dan
periksa sebabnya; jangan mengubah hash sekadar agar lolos.

## Jalankan — tiga terminal

Semua terminal berada di folder aplikasi yang sama.

**Terminal A: SS-FT**

```powershell
.\.venv\Scripts\python.exe run_models.py start-vision
```

**Terminal B: Qwen**

```powershell
.\.venv\Scripts\python.exe run_models.py start-text
```

Tunggu keduanya siap. Jangan menghentikan server milik orang lain jika port
8081/8082 terpakai. `CUDA0` adalah perangkat yang dikonfigurasi launcher; jika
`CUDA_VISIBLE_DEVICES` sudah diatur lab, periksa pemetaannya, jangan menimpa alokasi
GPU penelitian dosen.

**Terminal C: preflight, smoke opsional, kemudian Telegram**

```powershell
.\.venv\Scripts\python.exe run_models.py preflight
.\.venv\Scripts\python.exe run_models.py preflight --smoke
.\.venv\Scripts\python.exe -B main.py
```

`preflight` hanya mengecek health/alias server. `--smoke` menambahkan tiga inferensi
sintetis Qwen: parser satu makan siang Rp16.000 dengan dua item, planner pertanyaan bulan ini dan
perkenalan FinBot, tanpa SQLite atau Telegram. Baru `main.py` menginisialisasi
database demo dan memulai polling Telegram.

Jangan menjalankan bot root dan bot baru menggunakan token yang sama sekaligus.
Jika muncul Telegram Conflict, hentikan polling lama milikmu. Ctrl+C di C
menghentikan bot; lalu Ctrl+C B dan A menghentikan server milik launcher tersebut.
Tidak ada `kill all`, unload model milik orang lain, atau reset database otomatis.

## Percakapan dan tombol

Contoh yang perlu dilatih di lab (jawaban tergantung data akunmu):

1. “Berapa nih pengeluaran aku bulan ini?”
2. “Kalau makan aja?” — periode sebelumnya dipertahankan.
3. “Kalau bulan lalu?” — kategori sebelumnya dipertahankan.
4. “Bikinin Excel yang tadi” — filter sebelumnya digunakan.
5. “Tadi parkir 9 ribu” — draf, **belum transaksi tersimpan**.
6. Sambil pending, tanya total lagi. Nilai draf belum masuk.
7. Pilih Simpan lalu tanya total lagi; database dibaca ulang.

Qwen menjalankan pemilihan tool terstruktur yang dibatasi allowlist, bukan SQL
bebas. Jika planner tidak tersedia, permintaan baca sederhana memiliki fallback
kode; permintaan pencatatan ambigu tidak dieksekusi. `/laporan` dan perintah slash
tetap tersedia sebagai pintasan deterministik. Catatan kosong berarti **belum ada
yang tercatat**, bukan kesimpulan bahwa pengguna sama sekali tidak mengeluarkan uang.

Perintah:
`/start`, `/help`, `/draf`, `/batal`, `/riwayat`, `/detail ID`, `/laporan`,
`/laporan_minggu`, `/laporan_bulan`, `/export`, `/export_semua`, `/kategori`,
`/budget kategori nominal`, `/hapus ID`, `/hapus_semua`, `/pengaturan`,
`/reset_konteks`.

Penghapusan selalu menampilkan draf konfirmasi. Tidak ada model yang dapat
mengonfirmasi transaksi, mengganti user_id, atau memilih path ekspor.

## Batas data struk yang penting

- Input VLM adalah seluruh foto setelah prapemrosesan 1.200 px/JPEG 85. Prompt
  foto tetap umum dan sama pada kedua mode. Model tidak dijamin membaca semua
  atribut atau selalu benar, walaupun foto utuh dikirim.
- Mapping CORD: `nm` nama, `cnt` qty, `unitprice` harga satuan, dan **`price` subtotal
  baris**, bukan otomatis harga satuan. Pada schema non-CORD, kolom `price` yang
  ambigu tidak dipaksakan. Sub-menu tidak dipromosikan menjadi item utama.
- Nilai kosong/ambigu tetap null dan diperingatkan, tidak berubah menjadi 0/qty 1.
  Total tercetak, jika terbaca, selalu dipakai. Jika kosong, Python dapat
  menghitung perkiraan dari subtotal dan penyesuaian yang terbaca, atau dari
  rincian lengkap. Uang tunai dan kembalian tidak dipakai sebagai total.
- Merchant/tanggal hanya dipakai jika eksplisit. Tanggal pengganti hari pencatatan
  selalu diberi peringatan. SS-FT tidak dijamin mengeluarkan metadata itu.
- Untuk perkiraan, kolom pajak/layanan/diskon terpisah di blok subtotal CORD
  diperlakukan sebagai penyesuaian subtotal. Biaya yang sudah termasuk tidak
  dihitung lagi; biaya ambigu atau angka yang bertentangan perlu foto ulang atau
  nominal dari pengguna. Perkiraan yang disetujui ditandai di riwayat, rincian,
  dan kolom validasi Excel. Kolom total tercetak tetap kosong.
- `FINBOT_DEFAULT_CURRENCY=IDR` adalah default operator untuk cakupan struk rupiah,
  **bukan deteksi visual**. Jika dipakai karena mata uang tidak terbaca, draf
  memperingatkan pengguna. Keluaran yang eksplisit menyatakan mata uang asing
  ditolak; ini bukan jaminan deteksi semua struk asing.
- Label/kategori tahap kedua adalah saran, bukan bukti visual. Nama asli tetap
  ditampilkan bila berubah. Pengguna dapat membatalkan atau memilih kategori draf.
- Mode aplikasi dua tahap ini **bukan FT-Q pada eksperimen**. Durasi dan kualitas
  demo tidak boleh diberi label hasil benchmark/akurasi skripsi.
- Kirim satu struk per foto; Telegram bisa mengompresi foto. Foto tambahan
  dengan caption `bagian bawah struk` hanya melengkapi draf yang sedang aktif.
  Dokumen/PDF, edit qty/nominal per item, dan multi-struk belum tersedia.

## Privasi dan status

Foto diproses di memori. ID berkas Telegram dapat tersimpan pada draf aktif
agar foto bisa dibaca ulang; ID itu tidak disalin ke riwayat saat disimpan.
Respons asli dan metadata dapat disimpan di payload transaksi/draf lokal
untuk keterlacakan. SQLite tidak dienkripsi aplikasi; lindungi
PC dan backup. Jangan kirim `.env`, token, database atau log server mentah ke
ChatGPT/GitHub. Logging aplikasi hanya nama operasi, kelas error dan durasi, bukan
isi transaksi atau URL Telegram bertoken.

Lihat [VERIFICATION.md](VERIFICATION.md) untuk hasil offline versi ini. Tes mock
bukan bukti bahwa percakapan/model nyata sudah berhasil pada setiap skenario.

## Membuat paket bersih

```powershell
python -B package.py --output releases/finance_bot_demo_20261220_v320.zip
```

ZIP berisi kode, tes sintetis, dokumen dan template konfigurasi melalui allowlist.
Tidak berisi `.env`, `models.json`, data pengguna, bobot, venv, cache, logs,
folder skripsi atau paper. File ZIP yang sudah ada tidak ditimpa; gunakan versi
nama baru untuk revisi selanjutnya.
