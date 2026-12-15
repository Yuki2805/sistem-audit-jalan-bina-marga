"""
Paket `src`: Modul Inti Sistem Audit Infrastruktur Jalan
=========================================================
Paket ini merangkum seluruh logika inti dari sistem analisis citra kerusakan jalan,
yang terdiri dari beberapa sub-modul utama:
- `ocr_extractor`: Ekstraksi nilai STA, koordinat GPS, serta wilayah administratif.
- `ai_detector`  : Modul deteksi objek kerusakan jalan menggunakan arsitektur YOLOv8, 
                   serta deteksi lingkungan menggunakan YOLO-World.
- `spk_engine`   : Mesin Sistem Pendukung Keputusan (SPK) yang merujuk pada standar 
                   Manual Bina Marga 2011.
- `train_model`  : Utilitas pelatihan dan penyesuaian (*fine-tuning*) model.
"""