"""
Modul AI Detector
=================
Script buat ngejalanin model YOLOv8 untuk mendeteksi jenis kerusakan jalan
(ada 8 jenis kerusakan sesuai standar Bina Marga 2011).

Bisa juga pakai YOLO-World buat deteksi kondisi lingkungan sekitar jalan
(misal: parit, genangan air, pohon) secara otomatis.
"""

from pathlib import Path
from typing import Dict, List, Any, Optional

import pandas as pd

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None

# Klasifikasi taksonomi standar (Manual Bina Marga No. 001-01/M/BM/2011)
KELAS_KERUSAKAN: List[str] = [
    "amblas",
    "butir_lepas",
    "jejak_roda",
    "kegemukan",
    "lubang",
    "retak_buaya",
    "retak_garis",
    "rusak_tepi",
]

_VALID_EXTENSIONS: set = {".jpg", ".jpeg", ".png"}

# Definisi rentang kosakata objek sekitar jalan (YOLO-World Open-Vocabulary)
OBJEK_SEKITAR_KELAS: List[str] = [
    "rumah", "trotoar", "parit", "tiang listrik",
    "pohon", "rambu lalu lintas", "genangan air",
    "sungai", "selokan", "sungai kecil", "hutan",
    "tebing", "jurang", "sawah"
]


class AIDetector:
    """Kelas pelaksana inferensi deteksi kerusakan jalan dengan model YOLOv8."""

    def __init__(self, model_path: str = "models/best_model_A.pt", conf_threshold: float = 0.25) -> None:
        """
        Instansiasi objek AIDetector.

        Args:
            model_path (str): Path absolut atau relatif menuju bobot model (weights).
            conf_threshold (float): Batas kepercayaan minimum (confidence score).
        """
        if YOLO is None:
            raise ImportError(
                "Paket 'ultralytics' belum terpasang. Jalankan perintah: pip install ultralytics"
            )
            
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"Berkas bobot model tidak ditemukan pada direktori '{model_path}'. "
                "Harap jalankan modul `src/train_model.py` terlebih dahulu."
            )
            
        self.model = YOLO(str(model_file))
        self.conf_threshold: float = conf_threshold

    def detect(self, image_path: str) -> List[Dict[str, Any]]:
        """
        Mengeksekusi prediksi objek YOLOv8 pada satu citra masukan tunggal.

        Args:
            image_path (str): Lokasi file citra (gambar).

        Returns:
            List[Dict[str, Any]]: Daftar objek yang terdeteksi beserta properti klasifikasinya.
        """
        device = 0 if (torch is not None and torch.cuda.is_available()) else "cpu"
        hasil = self.model.predict(
            source=image_path, conf=self.conf_threshold, verbose=False, device=device
        )
        deteksi: List[Dict[str, Any]] = []
        
        if not hasil:
            return deteksi

        r = hasil[0]
        img_h, img_w = r.orig_shape[0], r.orig_shape[1]
        luas_frame = float(img_w * img_h)

        for box in r.boxes:
            cls_id = int(box.cls[0])
            nama_kelas = r.names.get(cls_id, f"kelas_{cls_id}")
            conf = float(box.conf[0])

            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            luas_bbox = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
            rasio_luas = (luas_bbox / luas_frame) if luas_frame > 0 else 0.0

            deteksi.append({
                "Jenis_Kerusakan_AI": nama_kelas,
                "Confidence": round(conf, 4),
                "Rasio_Luas_BBox": round(rasio_luas, 4),
                "BBox_x1": x1, 
                "BBox_y1": y1, 
                "BBox_x2": x2, 
                "BBox_y2": y2,
            })
            
        return deteksi

    @staticmethod
    def _build_relative_path(image_path: str, root_dir: Optional[str] = None) -> str:
        """Membentuk kunci unik path relatif (folder/nama_file) dengan pemisah '/'."""
        p = Path(image_path)
        if root_dir is not None:
            try:
                return p.resolve().relative_to(Path(root_dir).resolve()).as_posix()
            except ValueError:
                pass
        return f"{p.parent.name}/{p.name}"

    def process_images(
        self, image_paths: List[str], root_dir: Optional[str] = "dataset/1_raw/uji_lapangan"
    ) -> pd.DataFrame:
        """
        Menjalankan proses inferensi secara sekuensial (batch processing).

        Args:
            image_paths (List[str]): Kumpulan lintasan berkas citra.
            root_dir (str, optional): Direktori akar untuk membentuk Path_Relatif.

        Returns:
            pd.DataFrame: DataFrame yang mendeskripsikan atribut masing-masing kerusakan.
        """
        baris: List[Dict[str, Any]] = []
        for path in image_paths:
            nama_file = Path(path).name
            path_relatif = self._build_relative_path(path, root_dir=root_dir)
            try:
                deteksi_list = self.detect(path)
            except Exception as e:
                print(f"[PERINGATAN] Proses deteksi gagal pada berkas '{path_relatif}': {e}")
                continue

            if not deteksi_list:
                baris.append({
                    "Path_Relatif": path_relatif,
                    "Nama_File": nama_file,
                    "Jenis_Kerusakan_AI": "mulus",
                    "Confidence": None,
                    "Rasio_Luas_BBox": 0.0,
                    "BBox_x1": None, "BBox_y1": None, "BBox_x2": None, "BBox_y2": None,
                })
                continue

            for d in deteksi_list:
                baris.append({"Path_Relatif": path_relatif, "Nama_File": nama_file, **d})

        return pd.DataFrame(baris)


class SurroundingObjectDetector:
    """Kelas pemanfaatan model YOLO-World guna deteksi objek lingkungan (Open-Vocabulary)."""

    def __init__(self, model_path: str = "models/yolov8s-worldv2.pt", conf_threshold: float = 0.05) -> None:
        """
        Instansiasi model detektor sekunder. Kelas ini bersifat *optional fall-through*.

        Args:
            model_path (str): Lokasi bobot model YOLO-World.
            conf_threshold (float): Ambang batas kepercayaan deteksi.
        """
        self.available: bool = False
        
        if YOLO is None:
            print("[INFO] Paket 'ultralytics' tidak terdeteksi. Deteksi objek sekitar (lingkungan) akan dilewati.")
            return
            
        if not Path(model_path).exists():
            print(f"[INFO] Bobot spesifik YOLO-World absen pada rutinitas '{model_path}'. "
                  "Langkah deteksi objek sekitar opsional akan diabaikan.")
            return
            
        try:
            self.model = YOLO(model_path)
            self.model.set_classes(OBJEK_SEKITAR_KELAS)
            self.conf_threshold: float = conf_threshold
            self.available = True
        except Exception as e:
            print(f"[PERINGATAN] Kegagalan memuat model sekunder YOLO-World: {e}")

    def detect(self, image_path: str) -> List[str]:
        """
        Mendeteksi objek lingkungan dan mengekstrak entitas namanya.

        Args:
            image_path (str): Lokasi spesifik gambar.

        Returns:
            List[str]: Entitas tekstual daftar nama objek lingkungan di area tersebut.
        """
        if not self.available:
            return []
            
        try:
            hasil = self.model.predict(
                source=image_path, conf=self.conf_threshold, verbose=False
            )
            if not hasil or len(hasil[0].boxes) == 0:
                return []
                
            r = hasil[0]
            return [r.names[int(b.cls[0])] for b in r.boxes]
            
        except Exception as e:
            print(f"[PERINGATAN] Malfungsi saat membaca objek lingkungan pada '{image_path}': {e}")
            return []


if __name__ == "__main__":
    import glob

    print("[INFO] Menginisialisasi modul Utama (AIDetector)...")
    detector = AIDetector(model_path="models/best_model_A.pt")
    
    print("[INFO] Menginisialisasi modul Sekunder (SurroundingObjectDetector)...")
    sekitar_detector = SurroundingObjectDetector()

    folder_uji = "dataset/1_raw/uji_lapangan"
    daftar_gambar = [
        p for ext in _VALID_EXTENSIONS
        for p in glob.glob(f"{folder_uji}/**/*{ext}", recursive=True)
    ]

    print(f"[INFO] Ditemukan {len(daftar_gambar)} berkas citra. Memulai deteksi *batch*...")
    df_deteksi = detector.process_images(daftar_gambar)

    if sekitar_detector.available:
        print("[INFO] Mengeksekusi peninjauan objek lingkungan pada setiap gambar...")
        df_deteksi["Objek_Sekitar"] = None
        
        for path_rel in df_deteksi["Path_Relatif"].unique():
            path_lengkap = next(
                (p for p in daftar_gambar if AIDetector._build_relative_path(p, folder_uji) == path_rel),
                None,
            )
            if path_lengkap:
                objek = sekitar_detector.detect(path_lengkap)
                nilai_objek = ", ".join(objek) if objek else "Tidak Ada"
                df_deteksi.loc[df_deteksi["Path_Relatif"] == path_rel, "Objek_Sekitar"] = nilai_objek
    else:
        df_deteksi["Objek_Sekitar"] = "Tidak Dianalisis"

    out_dir = Path("dataset/3_processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    file_tujuan = out_dir / "hasil_deteksi_mentah.csv"
    df_deteksi.to_csv(file_tujuan, index=False)
    
    print(f"[SUKSES] Rangkaian deteksi berakhir. Basis data tersimpan ke direktori: {file_tujuan}")