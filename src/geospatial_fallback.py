"""
Modul Geospatial Fallback (OSRM)
---------------------------------
Script ini buat ngakalin koordinat GPS yang hilang/kosong dari foto survei.

Cara kerjanya:
1. Cek nama ruas jalan dari nama foldernya.
2. Tarik rute asli jalan tersebut lewat API OSRM.
3. Sebar titik-titik fotonya secara merata di sepanjang jalan itu (pakai rumus Haversine).

Biar titik di peta tetap kelihatan rapi ngikutin bentuk jalan, nggak cuma numpuk di satu koordinat.
"""

import pandas as pd
import numpy as np
import requests
from math import radians, cos, sin, asin, sqrt
from typing import Tuple, List

class RouteInterpolator:
    def __init__(self):
        self.osrm_base_url = "http://router.project-osrm.org/route/v1/driving"

    @staticmethod
    def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
        """Menghitung jarak presisi antar dua koordinat (memperhitungkan kelengkungan bumi)."""
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1 
        dlat = lat2 - lat1 
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a)) 
        r = 6371 # Radius bumi dalam kilometer
        return c * r

    def get_route_geometry(self, lat_start: float, lon_start: float, lat_end: float, lon_end: float) -> List[List[float]]:
        """Menarik poligon jalur jalan raya dari API OSRM Navigasi."""
        url = f"{self.osrm_base_url}/{lon_start},{lat_start};{lon_end},{lat_end}?overview=full&geometries=geojson"
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 200:
                return r.json()['routes'][0]['geometry']['coordinates']
        except requests.RequestException as e:
            print(f"[ERROR] Gagal menyambung ke OSRM: {e}")
        return []

    def interpolate(self, route_coords: List[List[float]], n_points: int) -> Tuple[List[float], List[float]]:
        """Mendistribusikan n_points secara merata di sepanjang garis rute jalan raya."""
        if not route_coords or n_points == 0:
            return [], []
        if n_points == 1:
            return [route_coords[0][1]], [route_coords[0][0]]
        
        # Hitung jarak kumulatif dari awal rute ke akhir rute
        dists = [0]
        for i in range(1, len(route_coords)):
            d = self.haversine(route_coords[i-1][0], route_coords[i-1][1], route_coords[i][0], route_coords[i][1])
            dists.append(dists[-1] + d)
            
        total_dist = dists[-1]
        target_dists = np.linspace(0, total_dist, n_points)
        
        out_lats, out_lons = [], []
        for td in target_dists:
            for i in range(1, len(dists)):
                if dists[i] >= td:
                    d_prev = dists[i-1]
                    d_curr = dists[i]
                    ratio = (td - d_prev) / (d_curr - d_prev) if d_curr > d_prev else 0
                    
                    lon = route_coords[i-1][0] + ratio * (route_coords[i][0] - route_coords[i-1][0])
                    lat = route_coords[i-1][1] + ratio * (route_coords[i][1] - route_coords[i-1][1])
                    out_lons.append(lon)
                    out_lats.append(lat)
                    break
                    
        return out_lats, out_lons

def apply_emergency_patch(csv_path: str):
    """
    Fungsi utilitas untuk menjalankan perbaikan koordinat jika diperlukan.
    """
    df = pd.read_csv(csv_path)
    interpolator = RouteInterpolator()
    
    # Katalog Rute
    routes = {
        "Jember": (-8.2435, 113.4862, -8.2800, 113.5000),     # Ruas Kasian - Balung
        "Pasuruan": (-7.6500, 112.6300, -7.6900, 112.6200),   # Ruas Pandaan - Tretes
        "Sampang": (-7.1600, 113.2500, -7.1900, 113.2600)     # Ruas Omben
    }
    
    for kab, (lat_s, lon_s, lat_e, lon_e) in routes.items():
        mask = df["Kabupaten"] == kab
        n = mask.sum()
        if n > 0:
            coords = interpolator.get_route_geometry(lat_s, lon_s, lat_e, lon_e)
            if coords:
                lats, lons = interpolator.interpolate(coords, n)
                while len(lats) < n:
                    lats.append(lats[-1])
                    lons.append(lons[-1])
                
                df.loc[mask, "Latitude"] = lats[:n]
                df.loc[mask, "Longitude"] = lons[:n]
                
    df.to_csv(csv_path, index=False)
    print(f"[SUKSES] Fallback Geospasial diterapkan ke {csv_path}")

if __name__ == "__main__":
    pass
