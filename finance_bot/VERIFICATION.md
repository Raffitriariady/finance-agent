# Verifikasi pengembangan — 20 Desember 2026

Versi: **3.2.0-demo**. Ini catatan pengujian offline, bukan hasil demo GPU/Telegram.

- Suite **174 tes: semuanya lulus**, exit code 0, dengan
  database/workbook sementara serta model dan Telegram tiruan.
- Lingkungan verifikasi: Windows, Python 3.13.15, venv baru di direktori sementara;
  dependensi sesuai `requirements.txt`. Lingkungan virtual lama tidak diasumsikan
  portabel atau dipindahkan ke lab.
- Tes meliputi konteks periode/kategori lintas pesan, perubahan total setelah
  konfirmasi, pertanyaan saat draf pending, ketepatan agregasi, dan isolasi akun.
- Uji regresi mencakup riwayat minggu ini → minggu kemarin, pencarian nama item
  berdasarkan akun, dan penghapusan terbaru/periode/seluruh riwayat. Tes Telegram
  memeriksa bahwa “ya” saja tidak menghapus, serta konfirmasi ulang tetap aman.
- Jalur langsung dicek dengan antrean model penuh. Konteks pilihan hasil cari,
  ubah kategori dengan konfirmasi, dan budget berdasarkan transaksi akun sendiri diuji.
- Estimasi dari banyak baris, kuantitas × harga, koreksi angka tercetak, baca
  ulang, dan kelanjutan foto setelah restart diuji dengan keluaran model tiruan.
  Tombol lama tidak bisa mengonfirmasi total yang telah direvisi.
- Regresi percakapan mencakup “siapa kamu” dan “tes siapa kamu”, menu `/help`,
  kemampuan bot, sapaan, ucapan terima kasih, rincian yang mengikuti filter,
  dan pertanyaan lanjutan ketika planner salah memilih bantuan. Perkenalan
  tetap tersedia saat antrean model penuh, tanpa mengubah draf atau konteks.
- Tes persona memeriksa bahwa Qwen tiruan menulis perkenalan dan jawaban
  lanjutan, riwayat akun terpisah, dan input penulis jawaban keuangan tidak
  memuat nominal hasil query. Fakta dirender melalui penanda, dengan fallback
  untuk balasan tidak valid. Permintaan di luar peran dan campuran diuji terpisah.
- Kasus makan siang Rp16.000 diuji lewat handler Telegram tiruan sampai
  konfirmasi: satu transaksi, dua item, dan tidak muncul ganda saat konfirmasi
  diulang. Tes juga mencakup pembayaran terpisah, harga item yang tidak diketahui,
  konflik total, serta akses rincian tampilan sebelum Simpan.
- Foto diuji untuk qty/harga/subtotal, duplikat, satu baris qty 2, nominal ambigu,
  total bertentangan, metadata eksplisit, biaya tidak diketahui dan respons rusak.
- Keluaran SS-FT tiruan berisi sembilan item, subtotal Rp82.313, dan pajak
  Rp8.231 tanpa total akhir. Kedua mode menghasilkan Rp90.544 sebagai
  perkiraan. Handler Telegram tiruan menampilkan dasarnya, menyimpan satu
  transaksi setelah konfirmasi, dan tidak menggandakannya saat diulang.
- Kedua mode mempunyai Stage 1 identik; Qwen tidak boleh mengubah angka atau indeks
  dan tidak ada fallback diam-diam ketika tahap kedua gagal.
- Mode per akun, perubahan kategori, persistensi setelah pembukaan ulang database,
  TTL konteks, callback asing/stale, replay update, dan konfirmasi atomis diperiksa.
- Fault injection penulisan item memakai trigger SQLite di database sementara:
  induk dan item rollback; retry hanya menghasilkan satu transaksi.
- Kegagalan kirim Telegram/Excel, antrean penuh, dan notifikasi typing gagal
  ditirukan. Tidak ada database pengguna atau koneksi Telegram/model nyata.
- Import aplikasi tidak membuka SQLite, membaca `.env`, atau menghubungi jaringan.
- Rilis memakai allowlist, SHA-256 file, dan menolak menimpa ZIP yang sudah ada.

Kode aktif root, token, kredensial dan database lama dipertahankan. File konfigurasi
contoh mempertahankan pasangan SS-FT/projector dan Qwen serta hash/build pada paket
yang sebelumnya dijalankan di lab. Ini bukan audit file GPU/runtime lab yang
sedang terpasang; jalankan `run_models.py check-files` di PC lab.

SHA-256 kode root, tes root, konfigurasi dan berkas rahasia yang ada dibandingkan
sebelum/sesudah pekerjaan: tidak berubah. Nilai/isi berkas rahasia tidak dicetak.
Konfigurasi model contoh aplikasi baru cocok dengan konfigurasi paket 7 Desember.

## Yang belum dibuktikan oleh verifikasi ini

- Kualitas perencanaan percakapan dan pembacaan foto **model nyata pada versi baru**.
- Kebutuhan VRAM/latensi aplikasi ketika dua server resident, koneksi Telegram,
  serta semua kondisi perangkat lab.
- Percakapan panjang, semua variasi bahasa, struk, mata uang, atau banyak pengguna.
- Jaminan production-ready, enkripsi database, atau evaluasi ketepatan tambahan.

Latihan nyata tetap mengikuti `DEMO_CHECKLIST.md`. Hasil percobaan demo bukan
pengganti, pengulangan identik, atau perubahan hasil eksperimen skripsi.
