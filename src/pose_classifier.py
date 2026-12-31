import numpy as np
import math
from pose_analyzer import Konfigurasi

def hitung_duduk(bahu, pinggul, lutut):
    panjang_badan = np.linalg.norm(np.array(bahu) - np.array(pinggul))
    selisih_y = abs(lutut.y - pinggul.y)
    rasio = selisih_y / panjang_badan if panjang_badan != 0 else 0
    return rasio < Konfigurasi.min_conf  # Ambang batas untuk duduk, bisa disesuaikan sesuai kebutuhan

def sudut_antara(a, b):
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(np.clip(cos, -1.0, 1.0)))

def klasifikasi_postur(Konfigurasi,keypoints, conf):
    titik_wajib = [5, 6, 11, 12, 13, 14]  # titik-titik yang wajib ada untuk klasifikasi

    if any(conf[titik] < Konfigurasi.min_conf for titik in titik_wajib):
        return "Tidak dapat diklasifikasikan"

    # cek berdiri atau duduk
    bahu = (keypoints[titik_wajib[5]], keypoints[titik_wajib[6]])
    pinggul = (keypoints[titik_wajib[11]], keypoints[titik_wajib[12]])
    lutut = (keypoints[titik_wajib[13]], keypoints[titik_wajib[14]])

    duduk = hitung_duduk(bahu, pinggul, lutut)
    if not duduk:
        return "Berdiri atau lainnya."

    # sudut batang tubuh kepada garis vertikal
    vektor_badan = np.array(bahu) - np.array(pinggul)
    vertikal = np.array([0, 1])
    sudut_badan = sudut_antara(vektor_badan, vertikal)

    # membandingkan dengan ambang batas untuk menentukan postur
    if sudut_badan > Konfigurasi.ambang_lebar_bahu:
        return "Bahu miring"
    else:
        return "Duduk tegak"