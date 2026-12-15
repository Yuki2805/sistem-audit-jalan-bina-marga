"""
Modul Prasyarat Eksperimen: train_model.py
===========================================
Modul fungsional yang ditugaskan untuk memfasilitasi sesi pelatihan (training)
model YOLOv8 berdasarkan pada salah satu dari tiga skema eksperimen yang dirancang:
  - Eksperimen A: Dataset Lokal (Proprietary Bina Marga) dengan Augmentasi.
  - Eksperimen B: Dataset Eksternal (Open Source Benchmark).
  - Eksperimen C: Konfigurasi Hybrid (Kombinasi Sumber Data).

Sintaks Terminal untuk Pemanggilan:
    python src/train_model.py --eksperimen A --epochs 100
    python src/train_model.py --eksperimen B --epochs 100
    python src/train_model.py --eksperimen C --epochs 100
"""

import argparse
import shutil
from pathlib import Path
from typing import Dict

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None


DATA_YAML_PATH: Dict[str, str] = {
    "A": "dataset/2_yolo_ready/eksperimen_A_Lokal/data.yaml",
    "B": "dataset/2_yolo_ready/eksperimen_B_Eksternal/data.yaml",
    "C": "dataset/2_yolo_ready/eksperimen_C_Hybrid/data.yaml",
}


def train(
    eksperimen: str, 
    epochs: int = 100, 
    imgsz: int = 640, 
    batch: int = 16,
    base_model: str = "models/yolov8n.pt"
) -> Path:
    """
    Mengorkestrasi rutinitas pelatihan iteratif YOLOv8 berdasarkan konfigurasi parameter.

    Args:
        eksperimen (str): Indeks skema pelatihan ('A', 'B', atau 'C').
        epochs (int): Jumlah maksimum iterasi lintasan dataset (default: 100).
        imgsz (int): Resolusi dimensi spasial masukan (default: 640).
        batch (int): Alokasi sampel paralel per iterasi memori (default: 16).
        base_model (str): Target pra-inisialisasi arsitektur dasar.

    Returns:
        Path: Direktori tempat artefak bobot (model) terbaik disimpan.
    """
    if YOLO is None:
        raise ImportError(
            "Kompilator Ultralytics tidak termuat. Lakukan eksekusi: 'pip install ultralytics'"
        )
    if eksperimen not in DATA_YAML_PATH:
        raise ValueError(f"Kode Eksperimen invalid. Pilihan terotorisasi: {list(DATA_YAML_PATH.keys())}")

    data_yaml = Path(DATA_YAML_PATH[eksperimen])
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Berkas manifest konfigurasi ('data.yaml') absen di target '{data_yaml}'. "
            "Verifikasi kembali sinkronisasi dataset."
        )
        
    if not Path(base_model).exists():
        raise FileNotFoundError(
            f"Inti arsitektur model dasar tidak terdeteksi pada '{base_model}'. "
            "Harap letakkan bobot prakondisi ('yolov8n.pt') ke dalam direktori 'models/'."
        )

    print(f"\n[INFO] === Menginisialisasi Sesi Pelatihan Eksperimen [{eksperimen}] ===")
    model = YOLO(base_model)
    
    hasil = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs_training",
        name=f"eksperimen_{eksperimen}",
        exist_ok=True,
        device=0  # Memaksa orkestrasi pada unit akselerasi perangkat keras (GPU)
    )

    # Mengekstrak rute bobot paling superior dalam periode komputasi
    best_weight = Path(hasil.save_dir) / "weights" / "best.pt"
    if not best_weight.exists():
        raise FileNotFoundError(f"Komputasi pelatihan final tanpa residu berkas '{best_weight}'.")

    tujuan = Path("models") / f"best_model_{eksperimen}.pt"
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best_weight, tujuan)
    
    print(f"[SUKSES] Bobot model tertinggi terekam secara permanen di '{tujuan}'")
    return tujuan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fasilitator Pelatihan Arsitektur YOLOv8 untuk Eksperimen A/B/C"
    )
    parser.add_argument("--eksperimen", required=True, choices=["A", "B", "C"], help="ID Eksperimen")
    parser.add_argument("--epochs", type=int, default=100, help="Jumlah total perulangan dataset (Epoch)")
    parser.add_argument("--imgsz", type=int, default=640, help="Dimensi piksel masukan gambar")
    parser.add_argument("--batch", type=int, default=16, help="Kapasitas sampel mini-batch")
    
    args = parser.parse_args()

    train(
        eksperimen=args.eksperimen, 
        epochs=args.epochs, 
        imgsz=args.imgsz, 
        batch=args.batch
    )