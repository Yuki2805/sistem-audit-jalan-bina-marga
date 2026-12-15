# Sistem Audit Kerusakan Jalan Berbasis Computer Vision dan SPK

Purwarupa (proof of concept) yang dikembangkan selama magang di Dinas Pekerjaan Umum Bina Marga Provinsi Jawa Timur (6 Juli - 4 September 2026). Sistem ini mendeteksi kerusakan jalan dari foto survei, mengekstraksi lokasinya, lalu memberi skor prioritas penanganan berbasis aturan Manual Konstruksi dan Bangunan Bina Marga 2011.

## Fitur
- Deteksi 8 kelas kerusakan jalan dengan YOLOv8n (amblas, butir_lepas, jejak_roda, kegemukan, lubang, retak_buaya, retak_garis, rusak_tepi).
- Deteksi objek lingkungan (parit, genangan air) dengan YOLO-World.
- Ekstraksi lokasi: EXIF GPS, EasyOCR pada watermark foto, dan estimasi koordinat dengan OSRM dan rumus Haversine untuk foto tanpa GPS.
- Sistem pendukung keputusan (skor 0-100, prioritas P1-P6) berbasis aturan.
- Dashboard Streamlit dengan peta Folium dan modul aduan masyarakat.

## Video demo
https://drive.google.com/drive/folders/1dQ6xLLC_W5pHQluaXm2CCd2UXGqkPA_h?usp=sharing

## Struktur
- `app/main.py`: aplikasi Streamlit.
- `src/`: modul deteksi, ekstraksi lokasi, SPK, augmentasi, dan pelatihan.
- `laporan_magang/images/`: grafik hasil perbandingan model.
- `PANDUAN_SISTEM.md`: panduan penggunaan aplikasi.

## Yang tidak disertakan
Dataset foto survei, hasil CSV, data aduan, dan bobot model (`*.pt`) tidak diunggah karena berasal dari data instansi mitra. Karena itu aplikasi tidak dapat dijalankan penuh tanpa berkas tersebut. Untuk informasi lebih lanjut, hubungi penulis.

## Menjalankan
```bash
pip install -r requirements.txt
python -m streamlit run app/main.py
```

## Keterbatasan
Hasil masih berupa purwarupa. Pada validasi lokal (26 citra, 42 instance), mAP50 terbaik adalah 0,2013 (Model C, sequential fine-tuning), sehingga keluaran deteksi dan skor SPK perlu diverifikasi petugas sebelum dipakai sebagai dasar keputusan.

## Penulis
Rabbani Yuki Arfiansyach, S1 Sains Data, Universitas Negeri Surabaya.
Frendy Zahril Ramadhani, S1 Sains Data, Universitas Negeri Surabaya.