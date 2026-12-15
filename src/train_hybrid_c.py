"""
Skrip Eksperimen C: train_hybrid_c.py
======================================
Modul untuk melaksanakan skenario Sequential Fine-Tuning (Eksperimen C).
Model mewarisi pengetahuan (weights) dari Eksperimen B, yang kemudian 
dilatih ulang secara bertahap menggunakan dataset Hybrid/Lokal dengan
*learning rate* spesifik untuk meminimalisasi *catastrophic forgetting*.
"""

import shutil
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def train_hybrid_c() -> None:
    """
    Mengeksekusi proses fine-tuning secara skuensial. 
    Metode ini menggunakan checkpoint Eksperimen B sebagai pre-trained weights
    dan mengaplikasikan learning rate yang diturunkan untuk melestarikan memori pola.
    """
    if YOLO is None:
        raise ImportError("Paket dependensi 'ultralytics' belum terdeteksi pada environment.")

    # Konfigurasi data hybrid/lokal target
    data_yaml = Path("dataset/2_yolo_ready/eksperimen_A_Lokal/data.yaml")
    
    # Inisialisasi basis model (Mewarisi bobot dari Eksperimen B)
    base_model = Path("models/best_model_B.pt")
    
    if not base_model.exists():
        raise FileNotFoundError(f"Basis model referensi tidak terdeteksi pada: {base_model}")

    print("\n[INFO] === Menginisialisasi Sequential Fine-Tuning (Eksperimen C) ===")
    print(f"[INFO] Basis Model  : {base_model}")
    print(f"[INFO] Dataset      : {data_yaml}")
    print(f"[INFO] Learning Rate: 0.001 (Disesuaikan untuk retensi parameter memori)")

    model = YOLO(str(base_model))
    
    hasil = model.train(
        data=str(data_yaml),
        epochs=100,
        imgsz=640,
        batch=16,
        project="runs_training",
        name="eksperimen_C",
        exist_ok=True,
        device=0,      # Mengalokasikan komputasi pada GPU utama
        lr0=0.001      # Penyesuaian laju pembelajaran statis
    )

    # Proses retensi model optimal ke dalam repositori utama
    best_weight = Path(hasil.save_dir) / "weights" / "best.pt"
    tujuan = Path("models/best_model_C.pt")
    
    if best_weight.exists():
        tujuan.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_weight, tujuan)
        print(f"\n[SUKSES] Bobot model Eksperimen C (Sequential) berhasil diarsipkan ke {tujuan}")
    else:
        print("\n[ERROR] Kegagalan sistem: Berkas 'best.pt' tidak ditemukan usai proses iterasi.")


if __name__ == "__main__":
    train_hybrid_c()