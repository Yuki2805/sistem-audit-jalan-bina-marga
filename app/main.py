"""
Dashboard Bina Marga: main.py
==============================
Aplikasi web (Streamlit) untuk memonitor kondisi jalan dan simulasi SPK.
Menyediakan tiga fitur utama:
1. Pemetaan Database: Melihat hasil deteksi massal di peta.
2. Simulasi Audit: Menguji foto jalan satuan dan menghitung prioritas penanganan.
3. Evaluasi AI: Menampilkan metrik akurasi dari model YOLOv8.
"""

import os
import sys
import tempfile
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from ultralytics import YOLO
from PIL import Image

# Konfigurasi Path agar modul 'src' dapat dikenali
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.ai_detector import SurroundingObjectDetector
from src.ocr_extractor import OCRExtractor
from src.spk_engine import SPKEngine

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(page_title="Sistem Audit Kerusakan Jalan", page_icon="🛣️", layout="wide")

st.title("Sistem Audit Kerusakan Jalan")
st.markdown("---")

menu = st.sidebar.radio("Navigasi", ["Dashboard Utama (Peta & Simulasi)", "Lapor Kerusakan (Aduan Masyarakat)", "Evaluasi Kinerja AI"])

if menu == "Dashboard Utama (Peta & Simulasi)":
    tab1, tab2 = st.tabs(["Pemetaan Database", "Simulasi Audit Lapangan"])


# ==========================================
# HALAMAN 1: Pemetaan Database
# ==========================================
    with tab1:
        st.header("Database Pemantauan Jalan")

        st.markdown("### Pilih Sumber Data")
        opsi_csv = {
            "Eksperimen A (Lokal Bina Marga)": "data_hasil_deteksi_model_A.csv",
            "Eksperimen B (Eksternal Benchmark)": "data_hasil_deteksi_model_B.csv",
            "Eksperimen C (Hybrid Fine-Tuned)": "data_hasil_deteksi_model_C.csv"
        }
        pilihan_csv_nama = st.selectbox("Pilih sumber data hasil deteksi massal:", list(opsi_csv.keys()))
        csv_file = opsi_csv[pilihan_csv_nama]
        csv_path = Path(ROOT_DIR) / "dataset/3_processed" / csv_file

        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if 'Latitude' in df.columns and 'Longitude' in df.columns:
                df_map = df.dropna(subset=['Latitude', 'Longitude'])
                if not df_map.empty:
                    col1, col2 = st.columns([2, 1]) 

                    with col1:
                        center_lat = pd.to_numeric(df_map['Latitude'], errors='coerce').mean()
                        center_lon = pd.to_numeric(df_map['Longitude'], errors='coerce').mean()
                        m = folium.Map(location=[center_lat, center_lon], zoom_start=13)

                        import hashlib
                        import numpy as np

                        for _, row in df_map.iterrows():
                            jenis_ai = str(row.get('Jenis_Kerusakan_AI', 'Tidak Diketahui')).upper()
                            sta_val = str(row.get('STA', '-'))
                            status_prio = str(row.get('Status_Prioritas', 'AMAN')).upper()
                            objek = str(row.get('Objek_Sekitar', 'Tidak Ada'))

                            # Micro-Jittering Deterministic (Hash-based) agar pin tidak bergerak saat di-refresh
                            row_key = str(row.get('Path_Relatif') if pd.notna(row.get('Path_Relatif')) else row['Nama_File'])
                            hash_val = int(hashlib.md5(row_key.encode()).hexdigest(), 16)
                            np.random.seed(hash_val % (2**32))
                            jitter_lat = row['Latitude'] + np.random.uniform(-0.00015, 0.00015)
                            jitter_lon = row['Longitude'] + np.random.uniform(-0.00015, 0.00015)

                            if 'MULUS' in jenis_ai or 'TIDAK_RUSAK' in jenis_ai:
                                warna_pin = '#28a745'  # Hijau
                            elif 'AMAN' in status_prio:
                                warna_pin = '#FFD700'  # Kuning Emas
                            elif 'MENENGAH' in status_prio or 'WASPADA' in status_prio:
                                warna_pin = '#FFA500'  # Oranye
                            else:
                                warna_pin = '#dc3545'  # Merah

                            folium.CircleMarker(
                                location=[jitter_lat, jitter_lon],
                                radius=8,
                                color=warna_pin,
                                fill=True,
                                fill_color=warna_pin,
                                fill_opacity=0.9,
                                weight=2,
                                tooltip=f"STA: {sta_val} | Deteksi: {jenis_ai} | Lingkungan: {objek}"
                            ).add_to(m)

                        map_data = st_folium(m, width=800, height=500, returned_objects=["last_object_clicked"])

                    with col2:
                        st.subheader("📸 Detail Analisis Lokasi")
                        if map_data and map_data.get("last_object_clicked"):
                            clicked_lat = map_data["last_object_clicked"]["lat"]
                            clicked_lon = map_data["last_object_clicked"]["lng"]

                            # Toleransi pencarian (filter awal)
                            tol = 0.0003
                            selected = df_map[
                                (abs(pd.to_numeric(df_map['Latitude'], errors='coerce') - clicked_lat) < tol) & 
                                (abs(pd.to_numeric(df_map['Longitude'], errors='coerce') - clicked_lon) < tol)
                            ]

                            # Cari pin yang SANGAT PERSIS diklik dengan mensimulasikan ulang jitternya
                            best_row = None
                            min_dist = 999
                            for _, row_test in selected.iterrows():
                                row_key_test = str(row_test.get('Path_Relatif') if pd.notna(row_test.get('Path_Relatif')) else row_test['Nama_File'])
                                h_val = int(hashlib.md5(row_key_test.encode()).hexdigest(), 16)
                                np.random.seed(h_val % (2**32))
                                j_lat = row_test['Latitude'] + np.random.uniform(-0.00015, 0.00015)
                                j_lon = row_test['Longitude'] + np.random.uniform(-0.00015, 0.00015)
                                dist = (j_lat - clicked_lat)**2 + (j_lon - clicked_lon)**2
                                if dist < min_dist:
                                    min_dist = dist
                                    best_row = row_test

                            if best_row is not None:
                                row = best_row
                                jenis_ai = str(row.get('Jenis_Kerusakan_AI', '-')).upper()

                                st.success(f"**Klasifikasi Prediksi:** {jenis_ai}")
                                st.write(f"**Tingkat Keparahan Fisik:** {row.get('Tingkat_Kerusakan', '-')}")
                                st.write(f"**Identifikasi Lingkungan:** {row.get('Objek_Sekitar', '-')}")
                                st.write(f"**Lokasi Administratif:** Kec. {row.get('Kecamatan', '-')}, Kab. {row.get('Kabupaten', '-')}")
                                st.write(f"**Posisi STA:** {row.get('STA', '-')}")
                                st.info("**Skor Keputusan (SPK):** Tidak Diketahui (Membutuhkan input pengukuran manual di lapangan)")
                                st.error(f"**Rekomendasi Tindakan:** {row.get('Rekomendasi_Penanganan', '-')}")

                                nama_file = str(row.get('Nama_File', row.iloc[0]))
                                path_rel = row.get('Path_Relatif')
                                search_dir = Path(ROOT_DIR) / "dataset/1_raw/uji_lapangan"
                                found_images = []
                                if pd.notna(path_rel) and str(path_rel).strip():
                                    exact_path = search_dir / str(path_rel)
                                    if exact_path.exists():
                                        found_images = [exact_path]
                                if not found_images:
                                    found_images = list(search_dir.rglob(nama_file))

                                if found_images:
                                    with st.spinner("Memproses On-the-Fly BBox..."):
                                        from ultralytics import YOLO
                                        model_map = {
                                            "Eksperimen A (Lokal Bina Marga)": "best_model_A.pt",
                                            "Eksperimen B (Eksternal Benchmark)": "best_model_B.pt",
                                            "Eksperimen C (Hybrid Fine-Tuned)": "best_model_C.pt"
                                        }
                                        nama_model = model_map.get(pilihan_csv_nama)
                                        path_model = Path(ROOT_DIR) / "models" / nama_model

                                        if path_model.exists() and 'MULUS' not in jenis_ai and 'TIDAK_RUSAK' not in jenis_ai:
                                            model = YOLO(str(path_model))
                                            from PIL import Image
                                            img_raw = Image.open(str(found_images[0])).convert("RGB")
                                            res = model(img_raw)[0]
                                            res_img = res.plot()[..., ::-1]
                                            st.image(res_img, caption=f"Rekonstruksi Visual {nama_model}", use_column_width=True)
                                        else:
                                            st.image(str(found_images[0]), caption="Citra Mentah (Tidak Ada Kerusakan Terdeteksi)", use_column_width=True)
                        else:
                            st.info("Silakan pilih pin lokasi pada peta untuk menampilkan detail dan Bounding Box.")
                else:
                    st.error("Titik koordinat valid tidak ditemukan dalam sumber data.")
        else:
            st.warning("Data hasil deteksi belum tersedia. Jalankan proses analisis batch terlebih dahulu.")


    # ==========================================
    # HALAMAN 2: Uji Lapangan
    # ==========================================

    with tab2:
        st.header("Simulasi Audit Lapangan")
        st.write("Unggah foto jalan agar AI mendeteksi kerusakan, lalu tentukan parameter fisik untuk mendapatkan rekomendasi penanganan secara akurat.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("1. Data Visual Lapangan")
            uploaded_file = st.file_uploader("Unggah Citra Lapangan (Format: JPG/PNG):", type=['jpg', 'jpeg', 'png'])
            st.markdown("---")
            st.subheader("2. Deteksi Lingkungan Sekitar")
            st.write("AI (YOLO-World) akan otomatis mencari keberadaan parit, genangan air, pohon, dll di sekitar jalan rusak.")
            st.write("Silakan klik tombol di bawah untuk mulai menganalisis foto.")

            if st.button("Jalankan Deteksi Kerusakan (AI)", type="primary"):
                if uploaded_file is None:
                    st.error("Mohon unggah gambar terlebih dahulu!")
                else:
                    image = Image.open(uploaded_file).convert("RGB")
                    from ultralytics import YOLO

                    with st.spinner("Mengekstraksi Data Lingkungan (YOLO-World)..."):
                        try:
                            world_path = Path(ROOT_DIR) / "models" / "yolov8s-world.pt"
                            world_model = YOLO(str(world_path))

                            # YOLO-World menggunakan CLIP (Language Model) berbahasa Inggris
                            en_classes = ["tree", "house", "forest", "ditch", "cliff", "river", "puddle", "sidewalk"]
                            id_map = {
                                "tree": "pohon", "house": "rumah", "forest": "hutan", "ditch": "parit", 
                                "cliff": "jurang", "river": "sungai", "puddle": "genangan air", "sidewalk": "trotoar"
                            }

                            world_model.set_classes(en_classes)
                            w_res = world_model(image, conf=0.05)[0]

                            lingkungan = []
                            for box in w_res.boxes:
                                en_label = w_res.names[int(box.cls[0])]
                                lingkungan.append(id_map.get(en_label, en_label))
                            lingkungan = list(set(lingkungan))
                        except Exception as e:
                            st.warning(f"Gagal memuat YOLO-World: {e}")
                            lingkungan = []

                    st.session_state.lingkungan = lingkungan
                    st.session_state.hasil_deteksi = {}

                    model_info = [
                        ("Model A (Lokal Bina Marga)", "best_model_A.pt"),
                        ("Model B (Eksternal Benchmark)", "best_model_B.pt"),
                        ("Model C (Hybrid Fine-Tuned)", "best_model_C.pt")
                    ]

                    for nama_model, path_model in model_info:
                        full_path = Path(ROOT_DIR) / "models" / path_model
                        if full_path.exists():
                            model = YOLO(str(full_path))
                            res = model(image)[0]
                            jenis_kerusakan = res.names[int(res.boxes.cls[0])] if len(res.boxes.cls) > 0 else "tidak_rusak"
                            res_img = res.plot()[..., ::-1]
                            st.session_state.hasil_deteksi[nama_model] = {
                                "jenis": jenis_kerusakan,
                                "res_img": res_img
                            }
                    st.session_state.deteksi_selesai = True

        if st.session_state.get('deteksi_selesai', False):
            model_info = [
                ("Model A (Lokal Bina Marga)", "best_model_A.pt"),
                ("Model B (Eksternal Benchmark)", "best_model_B.pt"),
                ("Model C (Hybrid Fine-Tuned)", "best_model_C.pt")
            ]

            st.markdown("---")
            st.subheader("Tahap 1: Hasil Deteksi AI")

            if st.session_state.get('lingkungan'):
                st.write(f"**Identifikasi Lingkungan:** {', '.join(st.session_state.lingkungan)}")
            else:
                st.write("**Identifikasi Lingkungan:** Tidak Ada")

            col_a, col_b, col_c = st.columns(3)
            cols = [col_a, col_b, col_c]

            for idx, (nama_model, _) in enumerate(model_info):
                data = st.session_state.hasil_deteksi.get(nama_model)
                if data:
                    with cols[idx]:
                        st.markdown(f"**{nama_model}**")
                        st.image(data['res_img'], use_column_width=True)
                        if data['jenis'] == "tidak_rusak":
                            st.success("Prediksi: **Tidak Ada Kerusakan**")
                        else:
                            st.error(f"Prediksi: **{data['jenis']}**")

            st.markdown("---")
            st.subheader("Tahap 2: Input Ukuran & Hitung SPK")
            st.write("Masukkan ukuran asli di lapangan (kedalaman, lebar, dll) untuk menghitung skor penanganan.")

            input_cols = st.columns(3)
            inputs = {}
            ada_rusak = False

            for idx, (nama_model, _) in enumerate(model_info):
                data = st.session_state.hasil_deteksi.get(nama_model)
                if data and data['jenis'] != "tidak_rusak":
                    ada_rusak = True
                    with input_cols[idx]:
                        st.write(f"**Input untuk {nama_model}**")
                        kedalaman = st.number_input(f"Kedalaman (cm)", min_value=0.0, value=0.0, key=f"d_{idx}")
                        lebar = st.number_input(f"Lebar (cm)", min_value=0.0, value=0.0, key=f"w_{idx}")
                        jarak_tepi = st.number_input(f"Jarak Tepi (m)", min_value=0.0, value=0.0, key=f"j_{idx}")
                        inputs[nama_model] = (kedalaman, lebar, jarak_tepi)
                elif data:
                    with input_cols[idx]:
                        st.info(f"Tidak ada kerusakan terdeteksi oleh {nama_model}.")

            if ada_rusak:
                if st.button("Kalkulasi Skor SPK Akhir", type="primary"):
                    from src.spk_engine import SPKEngine
                    engine = SPKEngine()

                    st.markdown("### Hasil Keputusan SPK")
                    res_cols = st.columns(3)

                    for idx, (nama_model, _) in enumerate(model_info):
                        data = st.session_state.hasil_deteksi.get(nama_model)
                        with res_cols[idx]:
                            if data and data['jenis'] != "tidak_rusak":
                                d, w, j = inputs[nama_model]

                                if d == 0 and w == 0 and j == 0:
                                    st.warning("⚠️ Mohon masukkan angka > 0 pada form di atas!")
                                else:
                                    df_det = pd.DataFrame([{
                                        "Nama_File": "dummy.jpg", "Jenis_Kerusakan_AI": data['jenis'],
                                        "Rasio_Luas_BBox": 0.5, "Objek_Sekitar": ", ".join(st.session_state.lingkungan) if st.session_state.lingkungan else "Tidak Ada"
                                    }])
                                    df_kep = pd.DataFrame([{
                                        "Nama_File": "dummy.jpg", "Sumber_Data_Keparahan": "AKTUAL",
                                        "Kedalaman_mm": d * 10.0,
                                        "Lebar_Retak_mm": w * 10.0,
                                        "Jarak_Tepi_mm": j * 1000.0
                                    }])

                                    spk_hasil = engine.process(df_det, df_keparahan_manual=df_kep).iloc[0]
                                    st.metric("Skor SPK", f"{spk_hasil['Skor_Prioritas']} ({spk_hasil['Status_Prioritas']})")
                                    st.caption(f"Rekomendasi: {spk_hasil['Rekomendasi_Penanganan']}")
                            elif data:
                                st.metric("Skor SPK", "0 (AMAN)")
            else:
                st.success("Semua model mendeteksi jalan mulus. Tidak diperlukan kalkulasi SPK.")

            st.markdown("---")
            with st.expander("Detail Perhitungan Sistem Pendukung Keputusan (SPK)"):
                st.markdown("""
                **Formulasi Skor SPK:** `Skor Prioritas = (Bobot Kerusakan) + (Bobot Keparahan) + (Bobot Lingkungan)`

                **1. Bobot Kategori Kerusakan (Maksimal 40 Poin):**
                - **40 Poin**: Lubang, Amblas, Retak Garis (Kritis Struktural)
                - **30 Poin**: Rusak Tepi (Prioritas Menengah)
                - **20 Poin**: Jejak Roda, Kegemukan, Retak Buaya, Butir Lepas (Prioritas Rendah)

                    **2. Bobot Tingkat Keparahan Fisik (Maksimal 40 Poin):**
                    - Dievaluasi melalui input parameter metrik lapangan (Kedalaman, Lebar, Jarak Tepi).
                    - **40 Poin**: Kategori Berat 
                    - **25 Poin**: Kategori Sedang
                    - **10 Poin**: Kategori Ringan

                    **3. Bobot Faktor Lingkungan (Maksimal 20 Poin):**
                    - **+20 Poin Ekstra**: Apabila terdeteksi objek 'Parit' atau 'Genangan Air' di sekitar area kerusakan yang berpotensi mempercepat degradasi jalan.

                    **Klasifikasi Status Prioritas Penanganan:**
                    - **Skor ≥ 70 Poin** : Prioritas Tinggi (Darurat)
                    - **Skor 40 - 69 Poin** : Prioritas Menengah
                    - **Skor < 40 Poin** : Penanganan Rutin (Aman)
                    """)

# ==========================================
# HALAMAN BARU: Lapor Kerusakan (Aduan)
# ==========================================
elif menu == "Lapor Kerusakan (Aduan Masyarakat)":
    st.header("Layanan Aduan Masyarakat")
    st.write("Laporkan jalan rusak di sekitar Anda. Sistem AI akan memverifikasi laporan secara otomatis sebelum masuk ke database.")
    
    peran = st.radio("Pilih Peran Simulasi Demo:", ["Masyarakat (Pelapor)", "Admin Bina Marga (Verifikator)"], horizontal=True)
    st.markdown("---")
    
    aduan_tab1, aduan_tab2 = st.tabs(["Buat Laporan Baru", "Peta Live Aduan"])
    
    with aduan_tab1:
        if peran == "Admin Bina Marga (Verifikator)":
            st.info("Anda sedang berperan sebagai **Admin Bina Marga**. Halaman pengaduan ditutup untuk Admin. Silakan buka tab **Peta Live Aduan** untuk memverifikasi dan mengubah status laporan masyarakat.")
        else:
            st.subheader("Formulir Pengaduan")
            st.warning("⚠️ SYARAT MUTLAK: Foto harus diambil langsung dari kamera HP dengan fitur Lokasi (GPS) dalam keadaan menyala.")
            
            foto_aduan = st.file_uploader("Unggah Foto Jalan Rusak:", type=['jpg', 'jpeg', 'png'], key="aduan_uploader")
            
            if st.button("Jalankan Deteksi AI & Validasi", type="primary"):
                if foto_aduan is not None:
                    from PIL import Image
                    from PIL.ExifTags import TAGS, GPSTAGS
                    import datetime
                    
                    img_aduan = Image.open(foto_aduan)
                    
                    def get_gps_coords(image):
                        try:
                            exif = image.getexif()
                            if not exif: return None, None
                            gps_info = exif.get_ifd(0x8825)
                            if not gps_info: return None, None
                            
                            lat = gps_info.get(2)
                            lat_ref = gps_info.get(1)
                            lon = gps_info.get(4)
                            lon_ref = gps_info.get(3)
                            
                            if lat and lon and lat_ref and lon_ref:
                                lat_decimal = float(lat[0]) + float(lat[1])/60.0 + float(lat[2])/3600.0
                                if lat_ref == 'S': lat_decimal = -lat_decimal
                                
                                lon_decimal = float(lon[0]) + float(lon[1])/60.0 + float(lon[2])/3600.0
                                if lon_ref == 'W': lon_decimal = -lon_decimal
                                return lat_decimal, lon_decimal
                        except Exception:
                            pass
                        return None, None
                    
                    lat, lon = get_gps_coords(img_aduan)
                    
                    if lat is None or lon is None:
                        st.error("Laporan Ditolak: Foto tidak memiliki koordinat GPS. Harap pastikan fitur lokasi (Geotagging) di HP aktif saat memfoto.")
                    else:
                        with st.spinner("AI sedang memverifikasi laporan Anda..."):
                            from ultralytics import YOLO
                            model_path = Path(ROOT_DIR) / "models" / "best_model_A.pt"
                            world_path = Path(ROOT_DIR) / "models" / "yolov8s-world.pt"
                            
                            if model_path.exists():
                                model_ai = YOLO(str(model_path))
                                res = model_ai(img_aduan)[0]
                                jenis = res.names[int(res.boxes.cls[0])] if len(res.boxes.cls) > 0 else "tidak_rusak"
                                
                                if jenis == "tidak_rusak" or jenis == "mulus":
                                    st.error("Laporan Ditolak: AI mendeteksi jalan dalam kondisi mulus. Terima kasih atas partisipasinya.")
                                else:
                                    lingkungan = []
                                    try:
                                        w_model = YOLO(str(world_path))
                                        w_model.set_classes(["tree", "house", "forest", "ditch", "cliff", "river", "puddle", "sidewalk"])
                                        w_res = w_model(img_aduan, conf=0.05)[0]
                                        id_map = {"tree": "pohon", "house": "rumah", "forest": "hutan", "ditch": "parit", "cliff": "jurang", "river": "sungai", "puddle": "genangan air", "sidewalk": "trotoar"}
                                        for box in w_res.boxes:
                                            en_label = w_res.names[int(box.cls[0])]
                                            lingkungan.append(id_map.get(en_label, en_label))
                                        lingkungan = list(set(lingkungan))
                                    except:
                                        pass
                                    
                                    st.session_state.aduan_valid = True
                                    st.session_state.aduan_jenis = jenis
                                    st.session_state.aduan_lat = lat
                                    st.session_state.aduan_lon = lon
                                    st.session_state.aduan_lingkungan = lingkungan
                                    st.session_state.aduan_img_res = res.plot()[..., ::-1]
                                    st.session_state.aduan_img_raw = img_aduan
                                    st.success("Validasi Berhasil! Silakan lengkapi data fisik di bawah ini.")
                            else:
                                st.error("Model AI tidak ditemukan!")
                else:
                    st.warning("Mohon unggah foto terlebih dahulu.")
    
            if st.session_state.get('aduan_valid', False):
                st.markdown("---")
                st.subheader("Tahap Lanjutan: Input Fisik & SPK")
                
                c_img, c_form = st.columns([1, 1])
                with c_img:
                    st.image(st.session_state.aduan_img_res, caption=f"Kerusakan Terdeteksi: {str(st.session_state.aduan_jenis).upper()}", use_column_width=True)
                    st.write(f"**Lingkungan:** {', '.join(st.session_state.aduan_lingkungan) if st.session_state.aduan_lingkungan else 'Tidak Ada'}")
                    st.write(f"**Koordinat:** {st.session_state.aduan_lat:.5f}, {st.session_state.aduan_lon:.5f}")
                
                with c_form:
                    st.write("**Masukkan Perkiraan Ukuran (Wajib Diisi):**")
                    d_val = st.number_input("Kedalaman (cm)", min_value=0.0, value=0.0, key="aduan_d")
                    w_val = st.number_input("Lebar (cm)", min_value=0.0, value=0.0, key="aduan_w")
                    j_val = st.number_input("Jarak Tepi (m)", min_value=0.0, value=0.0, key="aduan_j")
                    
                    if st.button("Kirim Laporan Resmi & Hitung SPK", type="primary"):
                        if d_val == 0 and w_val == 0 and j_val == 0:
                            st.error("Mohon isi ukuran fisik minimal salah satu parameter > 0!")
                        else:
                            from src.spk_engine import SPKEngine
                            engine = SPKEngine()
                            
                            df_det = pd.DataFrame([{
                                "Nama_File": "aduan.jpg", "Jenis_Kerusakan_AI": st.session_state.aduan_jenis,
                                "Rasio_Luas_BBox": 0.5, "Objek_Sekitar": ", ".join(st.session_state.aduan_lingkungan) if st.session_state.aduan_lingkungan else "Tidak Ada"
                            }])
                            df_kep = pd.DataFrame([{
                                "Nama_File": "aduan.jpg", "Sumber_Data_Keparahan": "AKTUAL",
                                "Kedalaman_mm": d_val * 10.0, "Lebar_Retak_mm": w_val * 10.0, "Jarak_Tepi_mm": j_val * 1000.0
                            }])
                            
                            spk_hasil = engine.process(df_det, df_keparahan_manual=df_kep).iloc[0]
                            
                            import datetime
                            waktu_sekarang = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            nama_file_baru = f"aduan_{waktu_sekarang}.jpg"
                            path_simpan = Path(ROOT_DIR) / "dataset/1_raw/aduan_masyarakat" / nama_file_baru
                            st.session_state.aduan_img_raw.convert('RGB').save(path_simpan)
                            
                            csv_aduan_path = Path(ROOT_DIR) / "dataset/3_processed/data_aduan.csv"
                            df_baru = pd.DataFrame([{
                                'Nama_File': nama_file_baru,
                                'Waktu_Lapor': waktu_sekarang,
                                'Latitude': st.session_state.aduan_lat,
                                'Longitude': st.session_state.aduan_lon,
                                'Jenis_Kerusakan_AI': st.session_state.aduan_jenis,
                                'Lingkungan': ", ".join(st.session_state.aduan_lingkungan) if st.session_state.aduan_lingkungan else "Tidak Ada",
                                'Kedalaman_cm': d_val,
                                'Lebar_cm': w_val,
                                'Jarak_Tepi_m': j_val,
                                'Skor_SPK': spk_hasil['Skor_Prioritas'],
                                'Status_Perbaikan': 'Sedang Ditinjau'
                            }])
                            df_baru.to_csv(csv_aduan_path, mode='a', header=not csv_aduan_path.exists(), index=False)
                            
                            st.success(f"Laporan Resmi Berhasil Dikirim! Skor Keparahan: {spk_hasil['Skor_Prioritas']} ({spk_hasil['Status_Prioritas']})")
                            st.session_state.aduan_valid = False

    with aduan_tab2:
        st.subheader("Peta Hotspot Aduan Masyarakat")
        st.write("Titik laporan yang telah diselesaikan (Sudah Diperbaiki) otomatis dihilangkan dari peta.")
        
        csv_aduan_path = Path(ROOT_DIR) / "dataset/3_processed/data_aduan.csv"
        if csv_aduan_path.exists():
            df_aduan_full = pd.read_csv(csv_aduan_path)
            if 'Status_Perbaikan' not in df_aduan_full.columns:
                df_aduan_full['Status_Perbaikan'] = 'Sedang Ditinjau'
                
            df_map = df_aduan_full[df_aduan_full['Status_Perbaikan'] != 'Sudah Diperbaiki'].copy()
            
            if not df_map.empty:
                col_map_aduan, col_detail_aduan = st.columns([2, 1])
                
                with col_map_aduan:
                    center_lat = pd.to_numeric(df_map['Latitude'], errors='coerce').mean()
                    center_lon = pd.to_numeric(df_map['Longitude'], errors='coerce').mean()
                    m_aduan = folium.Map(location=[center_lat, center_lon], zoom_start=11)
                    
                    status_colors = {
                        "Sedang Ditinjau": "#dc3545", # Merah
                        "Akan Diperbaiki": "#ffc107", # Kuning
                        "Sedang Diperbaiki": "#fd7e14" # Oranye
                    }
                    
                    for _, row in df_map.iterrows():
                        skor = row.get('Skor_SPK', 0)
                        status = row.get('Status_Perbaikan', 'Sedang Ditinjau')
                        pin_color = status_colors.get(status, "#007bff")
                        
                        tooltip_text = f"[{status}] Waktu: {row['Waktu_Lapor']} | SPK: {skor}"
                        
                        import hashlib
                        import numpy as np
                        h_val = int(hashlib.md5(str(row['Nama_File']).encode()).hexdigest(), 16)
                        np.random.seed(h_val % (2**32))
                        j_lat = row['Latitude'] + np.random.uniform(-0.00015, 0.00015)
                        j_lon = row['Longitude'] + np.random.uniform(-0.00015, 0.00015)
                        
                        folium.CircleMarker(
                            location=[j_lat, j_lon],
                            radius=9,
                            color=pin_color,
                            fill=True,
                            fill_color=pin_color,
                            fill_opacity=0.9,
                            weight=2,
                            tooltip=tooltip_text
                        ).add_to(m_aduan)
                    
                    map_aduan_data = st_folium(m_aduan, width=800, height=500, returned_objects=["last_object_clicked"], key="map_aduan")
                
                with col_detail_aduan:
                    st.subheader("📸 Detail Laporan")
                    if map_aduan_data and map_aduan_data.get("last_object_clicked"):
                        clicked_lat = map_aduan_data["last_object_clicked"]["lat"]
                        clicked_lon = map_aduan_data["last_object_clicked"]["lng"]
                        
                        best_row = None
                        min_dist = 999
                        import hashlib
                        import numpy as np
                        for _, row_test in df_map.iterrows():
                            h_val = int(hashlib.md5(str(row_test['Nama_File']).encode()).hexdigest(), 16)
                            np.random.seed(h_val % (2**32))
                            j_lat = row_test['Latitude'] + np.random.uniform(-0.00015, 0.00015)
                            j_lon = row_test['Longitude'] + np.random.uniform(-0.00015, 0.00015)
                            dist = (j_lat - clicked_lat)**2 + (j_lon - clicked_lon)**2
                            if dist < min_dist:
                                min_dist = dist
                                best_row = row_test
                                
                        if best_row is not None:
                            st.success(f"**Kerusakan AI:** {str(best_row['Jenis_Kerusakan_AI']).upper()}")
                            
                            status_now = best_row.get('Status_Perbaikan', 'Sedang Ditinjau')
                            st.write(f"**Status:** {status_now}")
                            st.write(f"**Skor SPK:** {best_row.get('Skor_SPK', 0)}")
                            st.write(f"**Kedalaman:** {best_row.get('Kedalaman_cm', 0)} cm | **Lebar:** {best_row.get('Lebar_cm', 0)} cm")
                            st.caption(f"Waktu Lapor: {best_row['Waktu_Lapor']}")
                            
                            img_path = Path(ROOT_DIR) / "dataset/1_raw/aduan_masyarakat" / str(best_row['Nama_File'])
                            if img_path.exists():
                                st.image(str(img_path), caption="Foto Bukti Aduan", use_column_width=True)
                            
                            if peran == "Admin Bina Marga (Verifikator)":
                                st.markdown("---")
                                st.subheader("🛠️ Panel Admin")
                                options = ["Sedang Ditinjau", "Akan Diperbaiki", "Sedang Diperbaiki", "Sudah Diperbaiki"]
                                try:
                                    idx_now = options.index(status_now)
                                except:
                                    idx_now = 0
                                new_status = st.selectbox("Update Status Laporan:", options, index=idx_now, key=f"status_{best_row['Nama_File']}")
                                
                                if st.button("Simpan Perubahan", type="primary", key=f"btn_{best_row['Nama_File']}"):
                                    df_full = pd.read_csv(csv_aduan_path)
                                    if 'Status_Perbaikan' not in df_full.columns:
                                        df_full['Status_Perbaikan'] = 'Sedang Ditinjau'
                                    df_full.loc[df_full['Nama_File'] == best_row['Nama_File'], 'Status_Perbaikan'] = new_status
                                    df_full.to_csv(csv_aduan_path, index=False)
                                    st.success("Status berhasil diupdate! Peta akan otomatis diperbarui.")
                                    st.rerun()
                    else:
                        st.info("Silakan klik pin pada peta untuk melihat foto dan detail pelaporan.")
            else:
                st.info("Semua laporan aduan masyarakat sudah diselesaikan atau belum ada data.")
                m_kosong = folium.Map(location=[-7.250445, 112.768845], zoom_start=8)
                st_folium(m_kosong, width=1000, height=500, key="map_aduan_kosong")
        else:
            st.info("File database aduan belum terinisialisasi.")

elif menu == "Evaluasi Kinerja AI":
    st.header("Evaluasi Kinerja AI")
    st.write("Melihat seberapa pintar dan akurat model AI berdasarkan hasil proses pelatihannya (mAP, Precision, Recall).")
    
    st.markdown("### Direktori Laporan Pelatihan")
    opsi_metrik = {
        "Eksperimen A (Lokal Bina Marga)": "eksperimen_A",
        "Eksperimen B (Eksternal Benchmark)": "eksperimen_B",
        "Eksperimen C (Hybrid Fine-Tuned)": "eksperimen_C"
    }
    pilihan_metrik_nama = st.selectbox("Pilih Target Eksperimen yang Dievaluasi:", list(opsi_metrik.keys()))
    folder_metrik = Path(ROOT_DIR) / "runs/detect/runs_training" / opsi_metrik[pilihan_metrik_nama]
    
    if not folder_metrik.exists():
        st.warning(f"Data metrik untuk {pilihan_metrik_nama} belum tersedia di dalam direktori penyimpanan.")
    else:
        # Membaca metrik terakhir dari results.csv
        csv_results = folder_metrik / "results.csv"
        if csv_results.exists():
            try:
                df_res = pd.read_csv(csv_results)
                df_res.columns = df_res.columns.str.strip()
                if not df_res.empty:
                    last_epoch = df_res.iloc[-1]
                    st.markdown("#### Pencapaian Akurasi Final (Iterasi Pelatihan Terakhir)")
                    c1, c2, c3, c4, c5 = st.columns(5)
                    
                    p = float(last_epoch.get('metrics/precision(B)', 0))
                    r = float(last_epoch.get('metrics/recall(B)', 0))
                    f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
                    
                    c1.metric("Precision (P)", f"{p:.3f}")
                    c2.metric("Recall (R)", f"{r:.3f}")
                    c3.metric("F1-Score", f"{f1:.3f}")
                    c4.metric("mAP50", f"{float(last_epoch.get('metrics/mAP50(B)', 0)):.3f}")
                    c5.metric("mAP50-95", f"{float(last_epoch.get('metrics/mAP50-95(B)', 0)):.3f}")
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses data results.csv: {e}")
                
        st.markdown("---")
        st.markdown("### Visualisasi Grafik Performa")
        
        col_grafik1, col_grafik2 = st.columns(2)
        
        with col_grafik1:
            st.subheader("Kurva Pelatihan (Loss & mAP)")
            img_results = folder_metrik / "results.png"
            if img_results.exists():
                st.image(str(img_results), use_column_width=True, caption="Kurva tren pergerakan mAP dan nilai Loss terhadap jumlah iterasi (epoch).")
            else:
                st.info("Visualisasi results.png tidak ditemukan.")
                
            st.subheader("Kurva Precision-Recall")
            img_pr = folder_metrik / "BoxPR_curve.png"
            if img_pr.exists():
                st.image(str(img_pr), use_column_width=True, caption="Kurva yang merepresentasikan keseimbangan antara Precision dan Recall dari sistem klasifikasi.")
            else:
                st.info("Visualisasi BoxPR_curve.png tidak ditemukan.")
                
        with col_grafik2:
            st.subheader("Matriks Konfusi (Confusion Matrix)")
            img_cm = folder_metrik / "confusion_matrix_normalized.png"
            if not img_cm.exists():
                img_cm = folder_metrik / "confusion_matrix.png"
            
            if img_cm.exists():
                st.image(str(img_cm), use_column_width=True, caption="Mengukur tingkat keberhasilan model dalam mengklasifikasikan setiap kelas kerusakan secara akurat (tanpa False Positive/Negative).")
            else:
                st.info("Visualisasi matriks konfusi tidak ditemukan.")