# Checklist demo sidang

Ini rencana pengujian live, bukan daftar hasil yang sudah lulus.

## Sebelum tampil

- [ ] Pakai folder/database/bot uji terpisah; root versi lama tetap cadangan.
- [ ] Verifikasi hash model dan build server; kedua server siap.
- [ ] Pastikan GPU tersedia dan tidak dipakai pekerjaan dosen.
- [ ] Jalankan suite offline, preflight, dan smoke teks.
- [ ] Bot hanya polling dari satu proses dengan token itu.
- [ ] Pakai teks sintetis dan foto struk yang boleh ditampilkan; samarkan identitas.
- [ ] Periksa jam/tanggal PC agar periode laporan sesuai.

## Alur utama — percakapan

- [ ] Kirim “tes halo” → “siapa kamu?” → “sekali lagi kamu itu bot apa”: FinBot
  memperkenalkan diri dan memberi jawaban lanjutan yang singkat tanpa menyalin
  perkenalan sebelumnya. Periksa bahwa `conversation_voice_fallback` tidak
  muncul pada alur ini bila Qwen sehat.
- [ ] Kirim “bisa bantu apa?”, “makasih” dan `/help`: tiap masukan punya respons sesuai maksud.
- [ ] Kirim “bisa bantu bikin tugas kuliah?”: bot mengarahkan kembali ke catatan
  pengeluaran. Campurkan dengan “cek pengeluaran bulan ini” dan periksa bahwa
  hanya bagian pengeluaran yang dijawab.
- [ ] Kirim “hari ini makan siang 25000 rupiah”; periksa draf belum tersimpan.
- [ ] Saat pending, tanya “berapa nih pengeluaran aku bulan ini”; nilai baru belum ikut.
- [ ] Simpan; tanyakan lagi. Nominal bertambah tepat sekali.
- [ ] Ketik “tadi makan siang nasi goreng 12rb dan es teh 4rb”. Periksa
  dua baris item, total Rp16.000, dan pertanyaan “Mau kusimpan?”. Setelah
  Simpan, riwayat harus bertambah satu transaksi; Excel punya dua baris item.
- [ ] Ketik “ojek 8rb lalu makan siang 15rb”. Periksa dua pembayaran terpisah.
- [ ] Kirim “tadi parkir 9 ribu”; simpan.
- [ ] Tanya total bulan ini; lanjut “kalau makan aja?” lalu “kalau bulan lalu?”.
- [ ] Minta “boleh lihat rinciannya?” untuk daftar transaksi sesuai filter, lalu
  “rincian per kategori” untuk pembagian pengeluaran pada periode yang sama.
- [ ] Pastikan konteks benar, angka sama dengan catatan; hasil kosong tidak dianggap tidak pernah belanja.
- [ ] “Bikinin Excel yang tadi”; buka workbook dan cocokkan filter.
- [ ] “Cek riwayat minggu ini” → “kalau minggu kemarin”: keduanya menampilkan
  riwayat untuk minggu yang benar, atau memberitahu bahwa catatan kosong.
- [ ] “Cari transaksi kopi” → “detail transaksi #ID” dengan ID dari hasil.
- [ ] “Cari transaksi kopi” → “lihat yang kedua” → “ganti kategori ke makanan”.
  Sebelum konfirmasi, kategori dan nominal catatan tetap seperti sebelumnya.
- [ ] “Set budget makan Rp500 ribu” → “sisa budget makan berapa?”. Cocokkan
  dengan pengeluaran kategori makan yang sudah tersimpan dan coba kondisi
  melewati anggaran.
- [ ] “Hapus pengeluaran”: bot meminta sasaran. “Hapus transaksi terbaru”:
  cek bahwa bot menunjukkan transaksi yang dimaksud, lalu batalkan.
- [ ] Pada data uji, “hapus riwayat semua pencatatan”: periksa cakupan dan
  total. Balas “ya” dan pastikan belum ada yang terhapus. Tekan **Hapus**
  atau balas “ya hapus”, lalu cek bahwa akun uji kedua tidak ikut berubah.
- [ ] `/reset_konteks`; transaksi tetap ada.

## Foto dan pengaturan

- [ ] `/pengaturan`, pilih satu tahap; kirim satu foto yang mempunyai qty 2.
- [ ] Periksa satu baris dengan qty 2, bukan dua baris hasil ekspansi.
- [ ] Harga satuan/subtotal yang tidak terbaca tetap kosong, bukan angka buatan.
- [ ] Coba foto dengan total akhir terpotong namun subtotal dan nominal pajak
  terlihat. Untuk contoh Rp82.313 + Rp8.231, periksa label **Total perkiraan:
  Rp90.544** dan pastikan nilainya belum ikut laporan sebelum Simpan.
- [ ] Jika nominal pajak tidak terbaca dan tidak ada total akhir, pastikan bot
  mempertahankan item tanpa tombol Simpan. Coba **Baca ulang**, kirim foto
  sambungan dengan caption `bagian bawah struk`, atau ketik nominal yang diketahui.
- [ ] Periksa bahwa hasil baca ulang menampilkan tombol Simpan baru dan
  tombol lama tidak bisa menyetujui perubahan. Rincian item tidak berlipat.
- [ ] Ketuk **Lihat rincian** untuk melihat mode foto, nama asli, atau informasi
  yang belum pasti. Kembali ke Simpan/Batal tanpa membuat transaksi kedua.
- [ ] Pilih kategori draf bila hasil satu tahap belum mempunyai kategori.
- [ ] Batal, ubah ke dua tahap, kirim ulang foto yang sama.
- [ ] Periksa saran label/kategori dan nama asli; angka tetap berasal dari SS-FT.
- [ ] Jangan simpan dua kali struk yang sama hanya untuk membandingkan mode.
- [ ] Saat ada draf, ubah pengaturan; draf lama tidak berubah.
- [ ] Restart bot milikmu: mode akun dan draf pending tetap ada.

## Keamanan dan kegagalan

- [ ] Akun kedua punya pengaturan dan transaksi sendiri.
- [ ] Detail/penghapusan ID milik akun lain ditolak.
- [ ] Balas ya lagi setelah Simpan: tidak ada transaksi ganda.
- [ ] Grup diarahkan ke chat pribadi.
- [ ] Matikan hanya server Q milikmu, coba dua tahap: error jelas, tidak fallback diam-diam.
- [ ] Hidupkan Q lagi; pastikan tidak ada draf baru dari permintaan gagal.
- [ ] Jangan simulasi kerusakan database live; rollback cukup tes sementara.

Catat aktual, gagal dan revisi. Jangan menyembunyikan kegagalan dengan mengulang
diam-diam sampai hasilnya bagus. Bagian yang tidak dilatih jangan dinyatakan lulus.
