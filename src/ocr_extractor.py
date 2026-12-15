"""
Modul 1: ocr_extractor.py
=========================
Modul ini bertugas membaca citra kerusakan jalan pada direktori dataset
dan mengekstraksi metadata lokasi. Terdapat dua metode fusi spasial:
1. Ekstraksi EXIF GPS (Tingkat Akurasi 100%) - Membaca metadata internal gambar.
2. OCR Text Fallback - Jika EXIF hilang, mencoba mengekstraksi metadata 
   dari watermark teks pada citra menggunakan EasyOCR dan regex.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import pandas as pd
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

try:
    import easyocr
except ImportError:
    easyocr = None

_VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _build_relative_path(image_path: Path, base_dir: Optional[Path] = None) -> str:
    """Membentuk path relatif (folder/nama_file) dengan pemisah '/' sebagai kunci unik."""
    if base_dir is not None:
        try:
            return image_path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return f"{image_path.parent.name}/{image_path.name}"


def _convert_to_degrees(value: Any) -> float:
    """
    Mengonversi tipe data EXIF GPS (Derajat, Menit, Detik) menjadi angka desimal.
    Mendukung format pecahan IFDRational yang dikembalikan oleh Pillow.
    """
    try:
        d = float(value[0])
        m = float(value[1])
        s = float(value[2])
        return d + (m / 60.0) + (s / 3600.0)
    except Exception:
        return 0.0


class OCRExtractor:
    """Kelas utilitas untuk mengekstraksi metadata lokasi dari citra (EXIF & OCR)."""

    def __init__(self, raw_dir: str = "dataset/1_raw/uji_lapangan", use_gpu: bool = False) -> None:
        """
        Inisialisasi objek OCRExtractor.

        Args:
            raw_dir (str): Direktori target yang berisi citra lapangan.
            use_gpu (bool): Gunakan akselerasi GPU jika True.
        """
        self.raw_dir: Path = Path(raw_dir)
        self._reader: Optional[Any] = None
        self._use_gpu: bool = use_gpu

    @property
    def reader(self) -> Any:
        """Melakukan instansiasi EasyOCR secara lazy load."""
        if self._reader is None:
            if easyocr is None:
                raise ImportError(
                    "Paket 'easyocr' belum terpasang. Jalankan perintah: "
                    "pip install easyocr"
                )
            self._reader = easyocr.Reader(["en"], gpu=self._use_gpu)
        return self._reader

    def _read_text(self, image_path: Path) -> str:
        """Membaca dan menggabungkan teks watermark (OCR)."""
        try:
            hasil = self.reader.readtext(str(image_path), detail=0)
            return " ".join(hasil)
        except Exception as e:
            print(f"[PERINGATAN] Gagal menginisialisasi OCR pada '{image_path.name}': {e}")
            return ""

    def _extract_exif_gps(self, image_path: Path) -> Tuple[Optional[float], Optional[float]]:
        """Mengekstraksi data GPS dari Metadata EXIF gambar (Jauh lebih andal)."""
        try:
            img = Image.open(image_path)
            exif = img._getexif()
            if not exif:
                return None, None
                
            gps_info = {}
            for tag, value in exif.items():
                decoded = TAGS.get(tag, tag)
                if decoded == "GPSInfo":
                    for t in value:
                        sub_decoded = GPSTAGS.get(t, t)
                        gps_info[sub_decoded] = value[t]

            gps_lat = gps_info.get("GPSLatitude")
            gps_lat_ref = gps_info.get("GPSLatitudeRef")
            gps_lon = gps_info.get("GPSLongitude")
            gps_lon_ref = gps_info.get("GPSLongitudeRef")

            if gps_lat and gps_lat_ref and gps_lon and gps_lon_ref:
                import math
                lat = _convert_to_degrees(gps_lat)
                if gps_lat_ref != "N":
                    lat = -lat
                lon = _convert_to_degrees(gps_lon)
                if gps_lon_ref != "E":
                    lon = -lon
                    
                if math.isnan(lat) or math.isnan(lon):
                    return None, None
                    
                return lat, lon
        except Exception:
            return None, None
            
        return None, None

    def extract_from_image(self, image_path: Path) -> Dict[str, Any]:
        """
        Mengekstraksi field metadata lokasi (Coba EXIF -> Fallback ke OCR).
        """
        lat, lon = self._extract_exif_gps(image_path)
        
        teks = self._read_text(image_path)
        sta: Optional[str] = None
        kecamatan: Optional[str] = None
        kabupaten: Optional[str] = None
        
        # 1. Ekstraksi STA (Format: 0+000)
        match_sta = re.search(r"(\d+\s*\+\s*\d{3})", teks)
        if match_sta:
            sta = match_sta.group(1).replace(" ", "")
            
        # 2. Ekstraksi Koordinat GPS (Fallback ke OCR jika EXIF gagal)
        if lat is None or lon is None:
            match_se = re.search(r"(\d{1,2}\.\d+)[SN]\s*(\d{1,3}\.\d+)[EW]", teks, re.IGNORECASE)
            if match_se:
                lat = -float(match_se.group(1))
                lon = float(match_se.group(2))
            else:
                match_std = re.search(r"(-?\d{1,2}\.\d+)[,\s]+(-?\d{1,3}\.\d+)", teks)
                if match_std:
                    lat = float(match_std.group(1))
                    lon = float(match_std.group(2))

        # 3. Ekstraksi Wilayah Administratif (Bina Marga)
        match_kec = re.search(r"Kec(?:amatan)?\.?\s*([A-Za-z\s]+?)(?:;|\n|Kab|$)", teks, re.IGNORECASE)
        if match_kec:
            kecamatan = match_kec.group(1).strip()
            
        match_kab = re.search(r"(?:Kab(?:upaten)?|Kota)\.?\s*([A-Za-z\s]+?)(?:\d{5}|$)", teks, re.IGNORECASE)
        if match_kab:
            kabupaten = match_kab.group(1).strip()

        wajib_ada = (lat, lon) # Fokuskan prioritas ke koordinat untuk pemetaan
        data_lengkap = all(v is not None for v in wajib_ada)

        return {
            "Path_Relatif": _build_relative_path(image_path, self.raw_dir),
            "Nama_File": image_path.name,
            "Ruas_Jalan": image_path.parent.name,
            "Latitude": lat,
            "Longitude": lon,
            "STA": sta,
            "Kecamatan": kecamatan,
            "Kabupaten": kabupaten,
            "Data_Lengkap": data_lengkap,
        }

    def process_folder(self) -> pd.DataFrame:
        """Memproses metadata dari folder sumber secara iteratif."""
        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Direktori sumber tidak ditemukan: {self.raw_dir}")

        baris = []
        for path in sorted(self.raw_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in _VALID_EXTENSIONS:
                print(f"[INFO] Mengekstraksi geospasial dari: {path.name}...")
                try:
                    baris.append(self.extract_from_image(path))
                except Exception as e:
                    print(f"[PERINGATAN] Melewati berkas '{path.name}' dikarenakan galat internal: {e}")
                    continue

        return pd.DataFrame(baris)

    @staticmethod
    def get_complete_only(df: pd.DataFrame) -> pd.DataFrame:
        """Menyaring baris yang minimal memiliki atribut vital (Data_Lengkap = True)."""
        if "Data_Lengkap" not in df.columns:
            return df
        return df[df["Data_Lengkap"]].reset_index(drop=True)


if __name__ == "__main__":
    extractor = OCRExtractor(use_gpu=True)
    df_semua = extractor.process_folder()
    df_lengkap = OCRExtractor.get_complete_only(df_semua)

    print(f"\n[HASIL] Total citra terdeteksi        : {len(df_semua)}")
    print(f"[HASIL] Citra dengan koordinat valid  : {len(df_lengkap)}")
    print(f"[HASIL] Citra kehilangan koordinat    : {len(df_semua) - len(df_lengkap)}")

    out_dir = Path("dataset/3_processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    file_tujuan = out_dir / "metadata_lokasi.csv"
    df_lengkap.to_csv(file_tujuan, index=False)
    print(f"[SUKSES] Data telah disimpan pada rute {file_tujuan}")