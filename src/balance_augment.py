"""
Modul Penyeimbangan Dataset: balance_augment.py
=================================================
Modul khusus (utilitas) yang dirancang untuk mengatasi ketimpangan distribusi 
kelas dataset Bina Marga (Class Imbalance) pada *split* pelatihan (train).

STRATEGI (Berdasarkan Konvensi Desain Sebelumnya):
  - Dilaksanakan melalui skrip Python lokal, tidak di lingkungan Roboflow, 
    karena kebutuhan granularitas pada augmentasi citra multi-label.
  - Membatasi modifikasi mutlak pada himpunan partisi `train/`. Data partisi 
    `valid/` sepenuhnya dilindungi dari induksi augmentasi demi menjaga kemurnian evaluasi.
  - Prioritasi pada kelas minoritas. Augmentasi dilakukan pada himpunan objek 
    berkategori langka (contoh: *jejak_roda*), yang secara tak langsung berimplikasi
    turut terangkatnya frekuensi kategori lain di dalam citra bersangkutan (sifat data multi-label).
  - Augmentasi ruang geometris diatur menggunakan framework *Albumentations* 
    guna mempertahankan integritas parameter kotak pembatas (Bounding Box).

Sintaks Eksekusi Terminal:
    python src/balance_augment.py \\
        --input dataset/_staging/bina_marga_export \\
        --output dataset/2_yolo_ready/eksperimen_A_Lokal \\
        --target 120 --max-duplikat 25
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2

try:
    import albumentations as A
except ImportError:  # pragma: no cover
    A = None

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


def _baca_label_yolo(path_label: Path) -> List[Tuple[int, float, float, float, float]]:
    """
    Menguraikan format file teks YOLO ke dalam struktur matriks bounding box.

    Args:
        path_label (Path): Rute menuju berkas label .txt.

    Returns:
        List[Tuple[int, float, float, float, float]]: Representasi bounding box.
    """
    baris_hasil: List[Tuple[int, float, float, float, float]] = []
    if not path_label.exists():
        return baris_hasil
        
    with open(path_label, "r", encoding="utf-8") as f:
        for baris in f:
            baris = baris.strip()
            if not baris:
                continue
                
            bagian = baris.split()
            if len(bagian) != 5:
                continue
                
            try:
                cls_id = int(bagian[0])
                x, y, w, h = (float(v) for v in bagian[1:])
                baris_hasil.append((cls_id, x, y, w, h))
            except ValueError:
                continue
                
    return baris_hasil


def _tulis_label_yolo(path_label: Path, anotasi: List[Tuple[int, float, float, float, float]]) -> None:
    """
    Mendeskripsikan ulang matriks bounding box ke dalam arsitektur format file teks YOLO.

    Args:
        path_label (Path): Target rute destinasi penulisan.
        anotasi (List[Tuple[int, float, float, float, float]]): Susunan koordinat bounding box yang baru.
    """
    with open(path_label, "w", encoding="utf-8") as f:
        for cls_id, x, y, w, h in anotasi:
            f.write(f"{int(cls_id)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def _hitung_instance_per_kelas(folder_labels: Path) -> Counter:
    """
    Menghitung agregasi populasi objek (instance) yang terklasifikasi pada seluruh dataset label.

    Args:
        folder_labels (Path): Lingkungan direktori yang menaungi koleksi label.

    Returns:
        Counter: Tabulasi kuantitatif persebaran instance klasifikasi.
    """
    counter: Counter = Counter()
    for path_label in folder_labels.glob("*.txt"):
        for cls_id, *_ in _baca_label_yolo(path_label):
            if 0 <= cls_id < len(KELAS_KERUSAKAN):
                counter[KELAS_KERUSAKAN[cls_id]] += 1
    return counter


def _bangun_pipeline_augmentasi() -> Any:
    """
    Merangkai struktur hierarki (pipeline) augmentasi moderat berlandaskan parameter optis.

    Returns:
        A.Compose: Objek komposisi dari *Albumentations*.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.6),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.6),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.3),
            A.GaussNoise(p=0.2),
            A.RandomShadow(p=0.15),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
    )


def balance_dan_augment(
    folder_input: Path,
    folder_output: Path,
    target_min_instance: int = 120,
    max_duplikat_per_foto: int = 25,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Skema utama algoritma penyeimbangan: mengekstraksi dataset murni, menduplikasi entitas minor,
    dan melakukan injeksi augmentasi acak tanpa merusak dataset validasi.

    Args:
        folder_input (Path): Sumber akar dataset mentah.
        folder_output (Path): Destinasi utama alokasi dataset termodifikasi.
        target_min_instance (int): Batas minimal keterwakilan kelas pada partisi.
        max_duplikat_per_foto (int): Ambang jenuh amplifikasi per objek.
        seed (int): Penetapan random state seed.

    Returns:
        Dict[str, int]: Buku log hitungan per-kelas hasil penyeimbangan final.
    """
    if A is None:
        raise ImportError(
            "Paket komputasi matriks 'albumentations' gagal terdeteksi. Silakan "
            "menginstall melalui PIP (pip install albumentations)."
        )

    random.seed(seed)

    train_images_in = folder_input / "train" / "images"
    train_labels_in = folder_input / "train" / "labels"
    
    if not train_images_in.exists() or not train_labels_in.exists():
        raise FileNotFoundError(
            f"Struktur 'train/images' atau 'train/labels' tidak termanifestasi di {folder_input}. "
            "Pastikan Anda telah mengekstrak rilis dataset Roboflow dengan benar."
        )

    train_images_out = folder_output / "train" / "images"
    train_labels_out = folder_output / "train" / "labels"
    train_images_out.mkdir(parents=True, exist_ok=True)
    train_labels_out.mkdir(parents=True, exist_ok=True)

    # 1. Penyalinan dataset mentah train/ tanpa perubahan.
    daftar_gambar_asli = [
        p for p in train_images_in.iterdir() if p.suffix.lower() in _VALID_EXTENSIONS
    ]
    for path_gambar in daftar_gambar_asli:
        shutil.copy(path_gambar, train_images_out / path_gambar.name)
        path_label = train_labels_in / f"{path_gambar.stem}.txt"
        if path_label.exists():
            shutil.copy(path_label, train_labels_out / path_label.name)

    # 2. Penyalinan dataset validasi/ yang sangat dikarantina dari mutasi augmentasi.
    for split in ("valid",):
        src_img = folder_input / split / "images"
        src_lbl = folder_input / split / "labels"
        if src_img.exists():
            dst_img = folder_output / split / "images"
            dst_lbl = folder_output / split / "labels"
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lbl.mkdir(parents=True, exist_ok=True)
            for p in src_img.iterdir():
                shutil.copy(p, dst_img / p.name)
            if src_lbl.exists():
                for p in src_lbl.iterdir():
                    shutil.copy(p, dst_lbl / p.name)

    # 3. Pemetaan Direktori Multi-Label: Kelas spesifik menuju lokasi citra penampung.
    peta_kelas_ke_foto: Dict[str, List[Path]] = defaultdict(list)
    for path_gambar in daftar_gambar_asli:
        path_label = train_labels_in / f"{path_gambar.stem}.txt"
        anotasi = _baca_label_yolo(path_label)
        kelas_di_foto = {KELAS_KERUSAKAN[c] for c, *_ in anotasi if 0 <= c < len(KELAS_KERUSAKAN)}
        for kelas in kelas_di_foto:
            peta_kelas_ke_foto[kelas].append(path_gambar)

    pipeline = _bangun_pipeline_augmentasi()
    hitung_saat_ini = _hitung_instance_per_kelas(train_labels_out)
    hitung_duplikat_per_foto: Counter = Counter()

    print("\n[INFO] Log Inventaris Instance (Tahap Prapemrosesan):")
    for kelas in KELAS_KERUSAKAN:
        print(f"  - {kelas:15s}: {hitung_saat_ini.get(kelas, 0)} unit")

    # 4. Injeksi penyeimbangan dari populasi kelas paling marjinal (minor).
    urutan_kelas = sorted(KELAS_KERUSAKAN, key=lambda k: hitung_saat_ini.get(k, 0))

    for kelas in urutan_kelas:
        daftar_foto = peta_kelas_ke_foto.get(kelas, [])
        if not daftar_foto:
            print(f"[PERINGATAN] Nihil presensi dataset dasar untuk kelas '{kelas}', proses diskip.")
            continue

        idx_foto = 0
        while hitung_saat_ini.get(kelas, 0) < target_min_instance:
            path_gambar = daftar_foto[idx_foto % len(daftar_foto)]
            idx_foto += 1

            # Mekanisme proteksi overfit (Ambang Jenuh)
            if hitung_duplikat_per_foto[path_gambar] >= max_duplikat_per_foto:
                if all(
                    hitung_duplikat_per_foto[f] >= max_duplikat_per_foto for f in daftar_foto
                ):
                    print(
                        f"[INFO] Operasi pemenuhan target kelas '{kelas}' menemui ambang batas mutasi "
                        f"pada {hitung_saat_ini.get(kelas, 0)} instance (semua entri sumber mencapai batas maksimum {max_duplikat_per_foto}x replikasi)."
                    )
                    break
                continue

            path_label = train_labels_in / f"{path_gambar.stem}.txt"
            anotasi = _baca_label_yolo(path_label)
            if not anotasi:
                continue

            gambar = cv2.imread(str(path_gambar))
            if gambar is None:
                print(f"[ERROR] Anomali baca diskritus I/O pada citra '{path_gambar.name}'.")
                continue
                
            gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
            bboxes = [(x, y, w, h) for _, x, y, w, h in anotasi]
            class_labels = [c for c, *_ in anotasi]

            try:
                hasil_transform = pipeline(
                    image=gambar_rgb, bboxes=bboxes, class_labels=class_labels
                )
            except Exception as e:
                print(f"[ERROR] Transformasi geometri berujung pada error sistemik: '{path_gambar.name}': {e}")
                continue

            bboxes_baru = hasil_transform["bboxes"]
            label_baru = hasil_transform["class_labels"]
            
            # Pengabaian jika entitas menghilang secara tidak sengaja di tepian citra.
            if not bboxes_baru:
                continue

            hitung_duplikat_per_foto[path_gambar] += 1
            nomor = hitung_duplikat_per_foto[path_gambar]
            nama_baru = f"{path_gambar.stem}_aug{nomor}{path_gambar.suffix}"

            gambar_baru_bgr = cv2.cvtColor(hasil_transform["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(train_images_out / nama_baru), gambar_baru_bgr)

            anotasi_baru = [
                (int(cls), *bbox) for cls, bbox in zip(label_baru, bboxes_baru)
            ]
            _tulis_label_yolo(train_labels_out / f"{path_gambar.stem}_aug{nomor}.txt", anotasi_baru)

            # Re-kalkulasi untuk keseluruhan entitas kelas pada citra baru (Efek domino Multi-Label).
            for cls_id in label_baru:
                cls_id = int(cls_id)
                if 0 <= cls_id < len(KELAS_KERUSAKAN):
                    hitung_saat_ini[KELAS_KERUSAKAN[cls_id]] += 1

    print("\n[INFO] Log Inventaris Instance (Tahap Pascapemrosesan/Final):")
    for kelas in KELAS_KERUSAKAN:
        print(f"  - {kelas:15s}: {hitung_saat_ini.get(kelas, 0)} unit")

    return dict(hitung_saat_ini)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Utilitas Keseimbangan & Augmentasi (Class Balancing Tool) untuk partisi pelatihan (Train Split)."
    )
    parser.add_argument("--input", required=True, help="Direktori target impor (hasil Roboflow, misalnya format YOLO).")
    parser.add_argument("--output", required=True, help="Rute direktori rilis akhir setelah data difusi.")
    parser.add_argument("--target", type=int, default=120, help="Ekspektasi batas kuantitas minimum instance per kelas.")
    parser.add_argument("--max-duplikat", type=int, default=25, help="Ambang toleransi penciptaan replikasi citra sekunder.")
    args = parser.parse_args()

    print("[INFO] Mengeksekusi penyeimbangan kelas secara agresif...")
    balance_dan_augment(
        folder_input=Path(args.input),
        folder_output=Path(args.output),
        target_min_instance=args.target,
        max_duplikat_per_foto=args.max_duplikat,
    )
    print("[SUKSES] Seluruh skema augmentasi usai dijalankan secara terintegrasi.")