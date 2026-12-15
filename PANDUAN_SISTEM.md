# Panduan Penggunaan Sistem Audit Kerusakan Jalan Berbasis AI

Sistem ini adalah sebuah *Dashboard Enterprise* berbasis Streamlit yang dirancang khusus untuk memonitor, menyimulasikan, dan mengevaluasi kerusakan jalan menggunakan teknologi *Computer Vision* (YOLOv8 & YOLO-World) serta Sistem Pendukung Keputusan (SPK) yang merujuk pada standar Manual Bina Marga 2011.

---

## 1. Persiapan & Cara Menjalankan Aplikasi

Pastikan Anda sudah berada di dalam folder proyek (`PROYEK_BINA_MARGA`) melalui Terminal / PowerShell / Command Prompt.

### Langkah Menjalankan:
1. Buka Terminal / PowerShell di folder proyek ini.
2. Jalankan aplikasi menggunakan perintah Python resmi:
   ```powershell
   python -m streamlit run app/main.py
   ```
   > 💡 **Catatan untuk Windows:** Menggunakan perintah `python -m streamlit run ...` lebih direkomendasikan daripada `streamlit run ...` karena lebih stabil dan terhindar dari pemblokiran *Windows Smart App Control* / *Application Control Policy*.
3. Aplikasi akan otomatis terbuka di *browser* Anda (biasanya pada alamat `http://localhost:8501`).

---

## 2. Alur Penggunaan Aplikasi (Navigasi Menu)

Aplikasi ini menggunakan sistem *Sidebar Navigation* (menu di sebelah kiri) untuk membagi fitur operasional dan analitik agar rapi dan profesional. Terdapat 4 fitur utama:

### 🌟 Fitur 1: Pemetaan Database (Mode Pemantauan Skala Besar)
Fitur ini berfungsi untuk memvisualisasikan hasil deteksi massal dari ratusan foto survei ke dalam bentuk Peta Digital Interaktif.

**Cara Penggunaan:**
1. Buka menu **Pemetaan Database** di *sidebar*.
2. Pilih sumber data dari kotak *dropdown* (Eksperimen A, B, atau C).
3. Tunggu beberapa detik, Peta Interaktif akan muncul dengan pin merah yang tersebar di sepanjang ruas jalan.
4. **Interaksi:** Klik salah satu pin merah di peta. Di panel sebelah kiri, Anda akan melihat detail lengkap:
   - Klasifikasi Jenis Kerusakan (Lubang, Retak, Mulus, dll).
   - Kondisi Lingkungan Sekitar (Parit, Hutan, Genangan).
   - Lokasi Administratif (Kecamatan/Kabupaten).
   - Posisi STA (Stationing).
   - Rekomendasi Tindakan Sementara.
   - **Bukti Visual:** Sistem secara otomatis akan menampilkan foto asli jalan raya yang terkait dengan titik tersebut.

> **Catatan Teknologi:** Jika ada foto dari kamera survei yang kehilangan data GPS (karena kepanasan/korup), sistem ini dibekali fitur *Geospatial Fallback* yang akan menarik rute asli jalan raya menggunakan API **OSRM** dan mendistribusikan titik fotonya secara akurat (tidak menumpuk di satu tempat).

---

### 🌟 Fitur 2: Simulasi Audit Lapangan (Mode Pengujian Satuan)
Fitur ini bertindak sebagai alat simulasi interaktif bagi inspektur jalan. Fitur ini menggabungkan kecerdasan AI (untuk klasifikasi) dan keahlian manusia (untuk pengukuran fisik).

**Tahap 1: Deteksi AI (Diagnosis Awal)**
1. Masuk ke menu **Simulasi Audit Lapangan**.
2. Unggah 1 foto jalan yang ingin dianalisis.
3. Klik tombol biru **"Jalankan Deteksi Kerusakan (AI)"**.
4. Sistem akan mengerahkan 3 model YOLO dan YOLO-World secara bersamaan.
5. Anda akan disajikan dengan bukti foto kotak (*bounding box*) dari masing-masing model beserta diagnosis lingkungannya (apakah ada parit/genangan yang merusak aspal).

**Tahap 2: Input Ukuran & Hitung SPK (Tindak Lanjut)**
Setelah AI selesai mendeteksi, sistem akan memunculkan form input manual secara **dinamis**:
1. Jika AI mendeteksi **Lubang** atau **Retak**, sistem akan meminta Anda memasukkan data fisik lapangan (Kedalaman, Lebar, Jarak dari tepi).
2. *(Sistem Pengecualian: Jika AI mendeteksi jalan tersebut **Mulus**, form input tidak akan muncul dan skor akan otomatis 0 / AMAN).*
3. Setelah angka dimensi dimasukkan (> 0), klik **"Kalkulasi Skor SPK Akhir"**.
4. Mesin SPK akan meracik kombinasi bahaya antara (1) Bobot Jenis Kerusakan + (2) Bobot Keparahan Dimensi + (3) Bahaya Lingkungan.
5. Hasil akhirnya adalah **Skor 0-100** lengkap dengan tingkat prioritas (Darurat/Rutin) dan Rekomendasi Penanganan Spesifik (misal: "P5 - Penambalan Lubang").

---

### 🌟 Fitur 3: Lapor Kerusakan (Aduan Masyarakat Terpadu - *Role-Based*)
Fitur ini bertindak sebagai platform E-Government / Smart City untuk menampung, memvalidasi, dan mengelola pelaporan jalan rusak dari masyarakat umum. Fitur ini dilengkapi dengan simulasi **Multi-Peran (Role-Based)**.

**Cara Penggunaan (Peran Masyarakat / Pelapor):**
1. Masuk ke menu **Lapor Kerusakan (Aduan Masyarakat)**.
2. Pastikan opsi *Radio Button* peran diatur ke **Masyarakat (Pelapor)**.
3. Warga mengunggah foto jalan rusak dari HP (⚠️ **Syarat Mutlak:** Foto harus diambil dari kamera HP dengan metadata GPS/Lokasi menyala. Foto dari internet tanpa GPS otomatis ditolak).
4. Klik **Jalankan Deteksi AI & Validasi**. Jika AI mendeteksi jalan tersebut mulus, laporan ditolak seketika (mencegah *spam* database).
5. Jika AI mengkonfirmasi adanya kerusakan, form input dimensi (Kedalaman, Lebar, dll) akan otomatis terbuka di bawah foto.
6. Isi estimasi ukuran fisik lalu klik **Kirim Laporan Resmi & Hitung SPK**.
7. Laporan tersimpan otomatis ke database dengan status awal **Sedang Ditinjau**, lengkap dengan perolehan Skor Keparahan SPK.

**Cara Penggunaan (Peran Admin Bina Marga / Verifikator):**
1. Ubah peran di bagian atas halaman menjadi **Admin Bina Marga (Verifikator)**.
2. Form unggah laporan akan ditutup otomatis untuk mencegah Admin membuat laporan fiktif.
3. Buka tab **Peta Live Aduan**. Anda akan disuguhkan *Dashboard Manajemen Proyek Jalan*.
4. Peta interaktif ini dilengkapi dengan sistem Kode Warna Urgensi:
   - 🔴 **Merah** = Sedang Ditinjau (Laporan baru masuk)
   - 🟡 **Kuning** = Akan Diperbaiki (Sudah masuk Rencana Anggaran)
   - 🟠 **Oranye** = Sedang Diperbaiki (Terdapat pekerja/alat berat di lapangan)
5. **Manajemen Status (Manajemen Tiket):** Klik salah satu titik warna di peta. Di panel sebelah kanan, Anda akan melihat foto asli pelaporan warga, jenis kerusakan, skor SPK, ukuran fisik, dan sebuah *Dropdown Menu* untuk **Update Status Laporan**.
6. **Resolusi Tiket:** Jika pengerjaan aspal telah selesai, Admin dapat mengubah status laporan menjadi **Sudah Diperbaiki** lalu menekan tombol Simpan. Sistem akan memuat ulang halaman dan secara otomatis menghapus (menghilangkan) titik tersebut dari peta untuk selamanya (Peta menjadi bersih kembali).

---

### 🌟 Fitur 4: Evaluasi Kinerja AI (Analitik Performa)
Fitur ini ditujukan bagi pengembang atau Dosen Pembimbing untuk melihat secara transparan seberapa pintar dan akurat model AI yang digunakan.

**Cara Penggunaan & Membaca Rapor AI:**
1. Masuk ke menu **Evaluasi Kinerja AI**.
2. Pilih model/eksperimen yang ingin diintip rapornya.
3. Di bagian atas, Anda akan melihat 5 skor utama:
   - **Precision:** Seberapa akurat AI dalam menunjuk kerusakan (jarang *False Positive*).
   - **Recall:** Seberapa peka AI menemukan kerusakan di jalan (jarang *False Negative*).
   - **F1-Score:** Rata-rata harmonik penyeimbang antara Precision dan Recall.
   - **mAP50 & mAP50-95:** Skor mutlak *Computer Vision* yang menilai presisi gambar kotak sekaligus ketepatan nama kelas.
4. Di bagian bawah, Anda bisa menganalisis grafik kurva pelatihan (*Loss Curve*) dan **Matriks Konfusi (Confusion Matrix)** untuk melihat detail titik kelemahan model (misal: apakah AI sering salah mengira Retak Garis sebagai Retak Buaya).

---

## 3. Penutup
Dengan menggabungkan Deteksi Visual (*Computer Vision*), Kecerdasan Pemetaan (*OSRM Routing*), dan Sistem Pakar (Perhitungan SPK Manual Bina Marga), aplikasi ini merupakan purwarupa (proof of concept) yang dikembangkan selama magang. Hasil deteksi dan skor SPK masih bersifat pendukung dan perlu diverifikasi oleh petugas sebelum dijadikan dasar keputusan penanganan.
