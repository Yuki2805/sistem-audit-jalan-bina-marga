"""
Modul Debug OCR: debug_ocr.py
==============================
Skrip sederhana untuk melakukan pengujian fungsionalitas pembacaan teks (OCR)
pada citra menggunakan library EasyOCR. Digunakan untuk memastikan instalasi
dan konfigurasi environment OCR telah berjalan dengan baik sebelum modul
ekstraksi utama dijalankan.
"""

import os
from typing import List

import easyocr


def debug_ocr(image_path: str) -> None:
    """
    Menjalankan pengujian EasyOCR pada citra yang ditentukan dan menampilkan
    hasil ekstraksi teks mentah ke console.

    Args:
        image_path (str): Path absolut atau relatif menuju file citra.
    """
    print("[INFO] Memulai proses pengujian (debug) OCR...")

    if not os.path.exists(image_path):
        print(f"[ERROR] Citra tidak ditemukan pada direktori: {image_path}")
        return

    print("[INFO] Citra ditemukan. Menginisialisasi modul EasyOCR...")
    try:
        reader = easyocr.Reader(['en'], gpu=True)
        # Membaca teks pada citra tanpa mengembalikan bounding box (detail=0)
        hasil: List[str] = reader.readtext(image_path, detail=0)

        print("\n=== HASIL EKSTRAKSI TEKS MENTAH (RAW TEXT) ===")
        for baris in hasil:
            print(baris)
        print("==============================================\n")
        print("[INFO] Proses pengujian OCR selesai.")

    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan saat membaca citra: {e}")


if __name__ == "__main__":
    # Path absolut yang diberikan untuk pengujian
    IMAGE_PATH = (
        r"C:\Magang\PROYEK_BINA_MARGA uji coba\dataset\1_raw\uji_lapangan"
        r"\ruas_kasian_balung_jember\0+000--Ruas-Kasian---Balung-(Link-35.035)_20260619_101710.jpg"
    )
    debug_ocr(IMAGE_PATH)