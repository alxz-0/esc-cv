"""Analisis postur tubuh bagian atas untuk banyak orang, dari waktu ke waktu."""
from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

# Indeks 17 keypoint model COCO
HIDUNG = 0
BAHU_KIRI, BAHU_KANAN = 5, 6
PINGGUL_KIRI, PINGGUL_KANAN = 11, 12
LUTUT_KIRI, LUTUT_KANAN = 13, 14
TANGAN_KIRI, TANGAN_KANAN = 9, 10


NAMA_STATUS = ("menunduk", "bahu_miring", "tangan_naik")


@dataclass
class Konfigurasi:
    # --- kualitas data ---
    min_conf: float = 0.5           # keyakinan minimum sebuah titik agar dipakai
    min_lebar_bahu: float = 20.0    # piksel; lebih kecil = orang terlalu jauh/kecil

    # --- ambang batas (WAJIB dikalibrasi dari rekamanmu sendiri) ---
    ambang_menunduk: float = 0.30       # rasio_menunduk DI BAWAH ini = menunduk
    ambang_bahu_miring: float = 15.0    # derajat, DI ATAS ini = bahu miring
    ambang_tangan_naik: float = 0.30    # tangan di atas bahu sebesar fraksi ini x lebar bahu

    # --- waktu (detik kondisi harus bertahan sebelum dianggap aktif) ---
    durasi_min: dict = field(default_factory=lambda: {
        "menunduk": 3.0, "bahu_miring": 5.0, "tangan_naik": 1.0,
    })
    jendela_halus: int = 5       # median dari N sampel terakhir (meredam getaran)
    lupa_setelah: float = 10.0   # detik tidak terlihat -> riwayat orang itu dihapus


def hitung_metrik(kp, conf, cfg):
    """Metrik postur satu orang pada satu frame. None kalau bahu tidak terbaca."""
    def ok(i):
        return conf[i] >= cfg.min_conf and bool(np.any(kp[i] > 0))

    if not (ok(BAHU_KIRI) and ok(BAHU_KANAN)):
        return None

    bk, bn = kp[BAHU_KIRI], kp[BAHU_KANAN]
    lebar = float(np.linalg.norm(bk - bn))
    if lebar < cfg.min_lebar_bahu:
        return None

    m = {"lebar_bahu": lebar}

    # Kemiringan garis bahu terhadap horizontal (0 = rata), tidak peduli kiri/kanan tertukar
    sudut = np.degrees(np.arctan2(bn[1] - bk[1], bn[0] - bk[0]))
    m["bahu_miring"] = float(abs((sudut + 90) % 180 - 90))

    tengah = (bk + bn) / 2

    # Menunduk: seberapa tinggi hidung di atas garis bahu, dalam satuan lebar bahu
    if ok(HIDUNG):
        m["rasio_menunduk"] = float((tengah[1] - kp[HIDUNG][1]) / lebar)

    # Tangan naik: pergelangan jauh lebih tinggi dari garis bahu
    naik = 0.0
    for idx in (TANGAN_KIRI, TANGAN_KANAN):
        if ok(idx) and (tengah[1] - kp[idx][1]) / lebar > cfg.ambang_tangan_naik:
            naik = 1.0
    m["tangan_naik"] = naik
    return m


def _evaluasi(m, cfg):
    """Metrik (sudah dihaluskan) -> kondisi benar/salah. Kunci hilang = tidak bisa dinilai."""
    k = {}
    if "rasio_menunduk" in m:
        k["menunduk"] = m["rasio_menunduk"] < cfg.ambang_menunduk
    k["bahu_miring"] = m["bahu_miring"] > cfg.ambang_bahu_miring
    k["tangan_naik"] = m["tangan_naik"] > 0.5
    return k


class _Riwayat:
    def __init__(self, n):
        self.nilai = defaultdict(lambda: deque(maxlen=n))
        self.mulai = {}       # nama kondisi -> waktu kondisi mulai benar terus-menerus
        self.terakhir = 0.0   # kapan terakhir terlihat
        self.aktif = {}       # status aktif pada sampel sebelumnya (untuk mendeteksi kejadian baru)


class AnalisisPostur:
    """Menyimpan riwayat tiap orang (per ID) agar durasi kondisi bisa dihitung."""

    def __init__(self, cfg=None):
        self.cfg = cfg or Konfigurasi()
        self.riwayat = {}

    def update(self, orang, t):
        """
        orang : keluaran detect_pose
        t     : waktu frame dalam detik (nomor_frame / fps, atau waktu jam)
        Mengembalikan list hasil per orang yang terbaca.
        """
        hasil = []
        for i, o in enumerate(orang):
            kunci = o["id"] if o["id"] is not None else -(i + 1)
            m = hitung_metrik(o["kp"], o["conf"], self.cfg)
            if m is None:
                continue

            r = self.riwayat.setdefault(kunci, _Riwayat(self.cfg.jendela_halus))
            r.terakhir = t

            halus = {}
            for nama, nilai in m.items():
                r.nilai[nama].append(nilai)
                halus[nama] = float(np.median(r.nilai[nama]))

            kondisi = _evaluasi(halus, self.cfg)
            status, durasi, baru = {}, {}, {}
            for nama in NAMA_STATUS:
                if kondisi.get(nama):
                    r.mulai.setdefault(nama, t)
                else:
                    r.mulai.pop(nama, None)   # salah ATAU tidak bisa dinilai -> reset
                d = t - r.mulai[nama] if nama in r.mulai else 0.0
                durasi[nama] = d
                status[nama] = d >= self.cfg.durasi_min[nama]
                baru[nama] = status[nama] and not r.aktif.get(nama, False)
            r.aktif = dict(status)

            hasil.append({
                "id": kunci, "box": o["box"], "metrik": halus,
                "kondisi": kondisi, "status": status, "durasi": durasi,
                "baru": baru,   # True hanya pada sampel saat status BARU menjadi aktif
            })

        for kunci in [k for k, r in self.riwayat.items() if t - r.terakhir > self.cfg.lupa_setelah]:
            del self.riwayat[kunci]
        return hasil


def tangan_baru(hasil):
    """ID siswa yang baru saja mengangkat tangan (hanya sekali per angkatan tangan)."""
    return [h["id"] for h in hasil if h["baru"].get("tangan_naik")]


def ringkas(hasil, pakai="status"):
    """Jumlah orang terbaca dan jumlah yang aktif untuk tiap kondisi."""
    ringkasan = {"jumlah_terbaca": len(hasil)}
    for nama in NAMA_STATUS:
        ringkasan[nama] = sum(1 for h in hasil if h[pakai].get(nama))
    return ringkasan


def gambar_hasil(frame, hasil, pakai="status"):
    """Tulis ID dan kondisi aktif di atas kotak tiap orang. pakai: 'status' (video) atau 'kondisi' (foto)."""
    for h in hasil:
        x1, y1 = int(h["box"][0]), int(h["box"][1])
        aktif = [n for n in NAMA_STATUS if h[pakai].get(n)]
        teks = f"#{h['id']} " + (", ".join(aktif) if aktif else "ok")
        warna = (0, 0, 255) if aktif else (0, 180, 0)
        cv2.putText(frame, teks, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 1, cv2.LINE_AA)
    return frame