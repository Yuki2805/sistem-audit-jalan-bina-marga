"""
Modul 3: spk_engine.py
=======================
Sistem Pendukung Keputusan (SPK) Berbasis Aturan (Rule-Based Expert System)
Diadaptasi secara konseptual dari referensi:
  - Manual Konstruksi dan Bangunan No. 001-01/M/BM/2011 
    (Survei Kondisi Jalan untuk Pemeliharaan Rutin)
  - Manual Konstruksi dan Bangunan No. 001-02/M/BM/2011 
    (Metode Perbaikan Standar untuk Pemeliharaan Rutin Jalan)

Modul ini merekonsiliasi keluaran ekstraksi geografis (Modul 1) dengan deteksi 
visual AI (Modul 2) untuk merumuskan klasifikasi keparahan jalan, mengusulkan 
rekomendasi intervensi fisik (kode P1-P6), mengkalkulasi bobot heuristik prioritas, 
serta membukukan kompilasi data tersebut ke repositori output (CSV).

CATATAN BATASAN DAN PRINSIP DESAIN:
  1. Tingkat keparahan dari sumber ESTIMASI_VISUAL berbasis proksi rasio bounding 
     box tidak dirancang sebagai metrik ekuivalen teknis pengukuran mistar 1,2 m.
  2. Status Prioritas dihasilkan dari matriks heuristik dan difungsikan eksklusif 
     untuk pemetaan level layanan pada antarmuka *dashboard* semata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Dict

import pandas as pd

# Ambang pengukuran empiris kedalaman (satuan mm). 
# Hanya diperhitungkan ketika tipe Sumber_Data_Keparahan == "AKTUAL".
AMBANG_KEDALAMAN_MM: Dict[str, Dict[str, int]] = {
    "lubang": {"dangkal": 50, "dalam": 50},
    "jejak_roda": {"dangkal": 30, "dalam": 30},
    "amblas": {"dangkal": 50, "dalam": 50},
    "rusak_tepi": {"dangkal": 50, "dalam": 50},
}


def _rekomendasi_penanganan(jenis: str, tingkat: str) -> str:
    """
    Mengalkulasi preskripsi intervensi teknis jalan.

    Args:
        jenis (str): Klasifikasi taksonomi kerusakan.
        tingkat (str): Gradasi tingkat keparahan (Ringan/Sedang/Berat).

    Returns:
        str: Proposisi penanganan (P1-P6) sesuai panduan teknis.
    """
    jenis = (jenis or "").lower()
    
    if jenis in ["lubang", "jejak_roda", "amblas"]:
        return "P5 (Penambalan Lubang)" if tingkat == "Berat" else "P6 (Perataan)"
        
    if jenis == "rusak_tepi":
        return "P2 (Pengaspalan)" if tingkat == "Ringan" else "P5 (Penambalan Lubang)"
        
    if jenis == "retak_buaya":
        return "P5 (Penambalan Lubang)" if tingkat == "Berat" else "P2 (Pengaspalan)"
        
    if jenis == "retak_garis":
        if tingkat == "Ringan": 
            return "P2 (Pengaspalan)"
        elif tingkat == "Sedang": 
            return "P3 (Penutupan Retak)"
        return "P4 (Pengisian Retak)"
            
    if jenis == "butir_lepas":
        return "P2 (Pengaspalan)"
        
    if jenis == "kegemukan":
        return "P1 (Penebaran Pasir)"
        
    if jenis == "mulus":
        return "Tidak Perlu Tindakan"
        
    return "Tidak Terdefinisi -- Memerlukan Audit Manusia"


class SPKEngine:
    """Mesin inferensi utama untuk perhitungan Sistem Pendukung Keputusan (SPK)."""

    def tentukan_tingkat_kerusakan(
        self,
        jenis_kerusakan: str,
        sumber_data: str,
        rasio_bbox: Optional[float] = None,
        kedalaman_mm: Optional[float] = None,
        lebar_retak_mm: Optional[float] = None,
        jarak_tepi_mm: Optional[float] = None,
    ) -> Tuple[str, str]:
        """
        Nentuin seberapa parah kerusakannya dan tingkat keyakinan (confidence) kita.
        Bisa berdasarkan ukuran asli di lapangan atau tebakan AI dari foto.

        Args:
            jenis_kerusakan (str): Jenis rusaknya apa (lubang, retak, dll).
            sumber_data (str): "AKTUAL" kalau diukur manual, "ESTIMASI_VISUAL" kalau dari tebakan AI.
            rasio_bbox (float, optional): Persentase luas kotak AI dibanding foto.
            kedalaman_mm (float, optional): Kedalaman (untuk lubang/amblas).
            lebar_retak_mm (float, optional): Lebar retakan (untuk retak).
            jarak_tepi_mm (float, optional): Jarak dari pinggir aspal.

        Returns:
            Tuple[str, str]: Tingkat keparahan (Ringan/Sedang/Berat) dan Keyakinan (Tinggi/Sedang/Rendah).
        """
        jenis = (jenis_kerusakan or "").lower()
        if jenis == "mulus":
            return "Tidak Ada", "-"

        if sumber_data == "AKTUAL":
            # Evaluasi Kriteria Penetrasi Vertikal / Kedalaman
            if jenis == "lubang":
                if kedalaman_mm is not None:
                    if kedalaman_mm > 50: return "Berat", "Tinggi"
                    elif kedalaman_mm >= 30: return "Sedang", "Tinggi"
                    return "Ringan", "Tinggi"
            elif jenis == "jejak_roda":
                if kedalaman_mm is not None:
                    if kedalaman_mm > 30: return "Berat", "Tinggi"
                    elif kedalaman_mm >= 15: return "Sedang", "Tinggi"
                    return "Ringan", "Tinggi"
            elif jenis == "amblas":
                if kedalaman_mm is not None:
                    if kedalaman_mm > 50: return "Berat", "Tinggi"
                    elif kedalaman_mm >= 10: return "Sedang", "Tinggi"
                    return "Ringan", "Tinggi"
            
            # Evaluasi Kriteria Kedekatan Tepi Geometris
            elif jenis == "rusak_tepi":
                if jarak_tepi_mm is not None:
                    if jarak_tepi_mm > 100: return "Berat", "Tinggi"
                    elif jarak_tepi_mm >= 50: return "Sedang", "Tinggi"
                    return "Ringan", "Tinggi"
            
            # Evaluasi Kriteria Ekspansi Fraktur Retak
            elif jenis in ["retak_buaya", "retak_garis"]:
                if lebar_retak_mm is not None:
                    if lebar_retak_mm > 2: return "Berat", "Tinggi"
                    elif lebar_retak_mm >= 1: return "Sedang", "Tinggi"
                    return "Ringan", "Tinggi"
            
            # Mekanisme Fallback: Apabila nilai manual luput dilampirkan, devolusi ke inferensi AI
            sumber_data = "ESTIMASI_VISUAL"

        if sumber_data == "ESTIMASI_VISUAL" and rasio_bbox is not None:
            # Proporsi Area Berbasis Estimasi Komputer (Computer Vision)
            if rasio_bbox > 0.40:
                return "Berat", "Sedang"
            if rasio_bbox >= 0.15:
                return "Sedang", "Sedang"
            return "Ringan", "Sedang"

        return "Berat", "-"

    def hitung_skor_prioritas(self, jenis_kerusakan: str, tingkat: str, objek_sekitar: str) -> Tuple[int, str]:
        """
        Algoritma agregasi untuk menyusun kuantifikasi skor prioritas.

        Args:
            jenis_kerusakan (str): Entitas kerusakan jalan.
            tingkat (str): Kondisi fisik jalan (Ringan/Sedang/Berat).
            objek_sekitar (str): Variabel mitigasi ancaman infrastruktur sekunder.

        Returns:
            Tuple[int, str]: Skoring numerik kalkulatif dan deskriptor taksonomi prioritas.
        """
        bobot_kerusakan: Dict[str, int] = {
            "lubang": 40, "amblas": 40, "retak_garis": 40,
            "rusak_tepi": 30,
            "jejak_roda": 20, "kegemukan": 20, "retak_buaya": 20, "butir_lepas": 20,
            "mulus": 0,
        }
        bobot_keparahan: Dict[str, int] = {
            "Berat": 40, 
            "Sedang": 25, 
            "Ringan": 10, 
            "Tidak Ada": 0
        }
        
        # Amplifikasi Nilai Lingkungan
        objek_sekitar_lower = objek_sekitar.lower() if objek_sekitar else ""
        bobot_lingkungan: int = 20 if ("genangan air" in objek_sekitar_lower or "parit" in objek_sekitar_lower) else 0

        skor_kalkulatif: int = (
            bobot_kerusakan.get(jenis_kerusakan, 0)
            + bobot_keparahan.get(tingkat, 0)
            + bobot_lingkungan
        )

        status_prioritas: str = "AMAN"
        if skor_kalkulatif >= 70:
            status_prioritas = "DARURAT TINGGI"
        elif skor_kalkulatif >= 40:
            status_prioritas = "MENENGAH"
            
        return skor_kalkulatif, status_prioritas

    def process(
        self,
        df_deteksi: pd.DataFrame,
        df_lokasi: Optional[pd.DataFrame] = None,
        df_keparahan_manual: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Pipeline fusi data yang mengombinasikan ekstraksi visual AI dengan metadata
        spasial dan penyesuaian anotator lapangan (Human-in-the-Loop).

        Args:
            df_deteksi (pd.DataFrame): Data frame dasar (YOLOv8 & YOLO-World).
            df_lokasi (pd.DataFrame, optional): Data frame lokasi dan georeferensi (OCR).
            df_keparahan_manual (pd.DataFrame, optional): Tabel data injeksi pakar (Manual Input).

        Returns:
            pd.DataFrame: Tabel terpadu, lengkap, dan siap untuk dipublikasikan pada antarmuka *dashboard*.
        """
        df = df_deteksi.copy()

        # Fusi Data I: Penggabungan Entitas Spasial (GPS + OCR)
        if df_lokasi is not None:
            merge_key = "Path_Relatif" if ("Path_Relatif" in df.columns and "Path_Relatif" in df_lokasi.columns) else "Nama_File"
            df_loc_clean = df_lokasi.drop_duplicates(subset=[merge_key]).copy()
            if merge_key == "Path_Relatif" and "Nama_File" in df.columns and "Nama_File" in df_loc_clean.columns:
                df_loc_clean = df_loc_clean.drop(columns=["Nama_File"])
            df = df.merge(df_loc_clean, on=merge_key, how="left")

        # Fusi Data II: Intervensi Pakar / Human-in-the-Loop (Mistar Pengukuran Manual)
        if df_keparahan_manual is not None:
            manual_key = "Path_Relatif" if ("Path_Relatif" in df.columns and "Path_Relatif" in df_keparahan_manual.columns) else "Nama_File"
            df_man_clean = df_keparahan_manual.drop_duplicates(subset=[manual_key]).copy()
            if manual_key == "Path_Relatif" and "Nama_File" in df.columns and "Nama_File" in df_man_clean.columns:
                df_man_clean = df_man_clean.drop(columns=["Nama_File"])
            df = df.merge(df_man_clean, on=manual_key, how="left")
            df["Sumber_Data_Keparahan"] = df["Sumber_Data_Keparahan"].fillna("ESTIMASI_VISUAL")
        else:
            df["Sumber_Data_Keparahan"] = "ESTIMASI_VISUAL"
            df["Kedalaman_mm"] = None
            df["Lebar_Retak_mm"] = None
            df["Jarak_Tepi_mm"] = None

        tingkat_list, confidence_list = [], []
        rekomendasi_list = []
        skor_list, status_list = [], []

        for _, baris in df.iterrows():
            tingkat, confidence = self.tentukan_tingkat_kerusakan(
                jenis_kerusakan=baris.get("Jenis_Kerusakan_AI"),
                sumber_data=baris.get("Sumber_Data_Keparahan", "ESTIMASI_VISUAL"),
                rasio_bbox=baris.get("Rasio_Luas_BBox"),
                kedalaman_mm=baris.get("Kedalaman_mm"),
                lebar_retak_mm=baris.get("Lebar_Retak_mm"),
                jarak_tepi_mm=baris.get("Jarak_Tepi_mm"),
            )
            tingkat_list.append(tingkat)
            confidence_list.append(confidence)

            rekomendasi = _rekomendasi_penanganan(baris.get("Jenis_Kerusakan_AI"), tingkat)
            rekomendasi_list.append(rekomendasi)

            skor, status = self.hitung_skor_prioritas(
                jenis_kerusakan=baris.get("Jenis_Kerusakan_AI"),
                tingkat=tingkat,
                objek_sekitar=baris.get("Objek_Sekitar", ""),
            )
            skor_list.append(skor)
            status_list.append(status)

        df["Tingkat_Kerusakan"] = tingkat_list
        df["Confidence_Keparahan"] = confidence_list
        df["Rekomendasi_Penanganan"] = rekomendasi_list
        df["Skor_Prioritas"] = skor_list
        df["Status_Prioritas"] = status_list

        return df


if __name__ == "__main__":
    import sys
    import glob
    import argparse
    
    # Ekspansi cakupan Path agar dapat mendeteksi paket proyek root
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from src.ocr_extractor import OCRExtractor
    from src.ai_detector import AIDetector, SurroundingObjectDetector
    
    parser = argparse.ArgumentParser(description="Batch Processing Pembuatan CSV Hasil Deteksi")
    parser.add_argument("--model", type=str, choices=["A", "B", "C"], default="A", help="Pilih arsitektur model (A, B, atau C)")
    args = parser.parse_args()

    model_path = f"models/best_model_{args.model}.pt"

    print("\n[INFO] === Tahap 1: Ekstraksi Geospasial (Sistem EXIF & OCR) ===")
    cache_gps = Path("dataset/3_processed/metadata_lokasi.csv")
    if cache_gps.exists():
        print("[INFO] Memuat cache koordinat GPS dari proses sebelumnya (Sangat Cepat)...")
        df_lokasi = pd.read_csv(cache_gps)
    else:
        extractor = OCRExtractor(use_gpu=True)  
        df_lokasi_semua = extractor.process_folder()
        df_lokasi = df_lokasi_semua.dropna(subset=['Latitude', 'Longitude'])
        
        # Simpan cache agar proses model berikutnya jauh lebih cepat
        cache_gps.parent.mkdir(parents=True, exist_ok=True)
        df_lokasi.to_csv(cache_gps, index=False)
        print(f"[HASIL] Tervalidasi {len(df_lokasi)} profil koordinat GPS dari {len(df_lokasi_semua)} berkas.")

    print(f"\n[INFO] === Tahap 2: Ekstraksi Visual Computer Vision (Model {args.model}) ===")
    if not Path(model_path).exists():
        print(f"[ERROR] Berkas bobot {model_path} tidak ditemukan!")
        sys.exit(1)
        
    detector = AIDetector(model_path=model_path)
    sekitar_detector = SurroundingObjectDetector()

    folder_uji = "dataset/1_raw/uji_lapangan"
    daftar_gambar = sorted([
        p for ext in (".jpg", ".jpeg", ".png")
        for p in glob.glob(f"{folder_uji}/**/*{ext}", recursive=True)
    ])
    df_deteksi = detector.process_images(daftar_gambar, root_dir=folder_uji)

    if sekitar_detector.available:
        objek_map: Dict[str, str] = {}
        for path in daftar_gambar:
            path_rel = AIDetector._build_relative_path(path, root_dir=folder_uji)
            objek = sekitar_detector.detect(path)
            objek_map[path_rel] = ", ".join(objek) if objek else "Tidak Ada"
        df_deteksi["Objek_Sekitar"] = df_deteksi["Path_Relatif"].map(objek_map)
    else:
        df_deteksi["Objek_Sekitar"] = "Tidak Dianalisis"

    print("\n[INFO] === Tahap 3: Mesin Sistem Pendukung Keputusan (SPK) ===")
    engine = SPKEngine()
    df_final = engine.process(df_deteksi, df_lokasi=df_lokasi)

    out_dir = Path("dataset/3_processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"data_hasil_deteksi_model_{args.model}.csv"
    df_final.to_csv(out_path, index=False)
    
    print(f"[SUKSES] Seluruh agregasi komputasi selesai.")
    print(f"[SUKSES] Berkas tabel analitik SPK berhasil diterbitkan di rute: {out_path} ({len(df_final)} Entri Terdaftar)")