"""Pelacakan pose dari berkas video (bukan kamera langsung)."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2

from src import (
    AnalisisPostur,
    Konfigurasi,
    bunyikan,
    detect_pose,
    gambar_hasil,
    load_model,
    open_cam,
    read_frame,
    release_camera,
    ringkas,
    tangan_baru,
)

# ── Konstanta ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
SUMBER_VIDEO = BASE_DIR / "data" / "sample_video.mp4"
SIMPAN_VIDEO = BASE_DIR / "output" / "hasil_tracking.mp4"
SIMPAN_CSV = BASE_DIR / "output" / "hasil_tracking.csv"

JENDELA = "Prapatan Telkom - Video Tracking"
INTERVAL = 0.5       # detik antar analisis; 0.5 sudah cukup untuk postur kelas
IMGSZ = 960          # naikkan ke 1280 kalau siswa di belakang tidak terbaca
FPS_CADANGAN = 25.0  # dipakai bila metadata video tidak punya fps
TAMPILKAN = True     # False untuk mode headless (server/CI)


# ── Utilitas ─────────────────────────────────────────────────────────────────
def baca_fps(cap: object) -> float:
    """Ambil fps dari capture; pakai cadangan bila tidak tersedia."""
    dapat = getattr(cap, "get", None)
    if dapat is None:
        return FPS_CADANGAN
    fps = float(dapat(cv2.CAP_PROP_FPS) or 0.0)
    return fps if fps > 0 else FPS_CADANGAN


def buat_penulis(path: Path, fps: float, lebar: int, tinggi: int) -> cv2.VideoWriter:
    """VideoWriter yang jalan di OpenCV lama (VideoWriter_fourcc) maupun baru."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(cv2, "VideoWriter_fourcc"):
        kode = cv2.VideoWriter.fourcc(*"mp4v")
    else:
        kode = cv2.VideoWriter.fourcc(*"mp4v")

    penulis = cv2.VideoWriter(str(path), kode, max(1.0, fps), (lebar, tinggi))
    if not penulis.isOpened():
        raise RuntimeError(f"Tidak bisa membuat berkas video: {path}")
    return penulis


# ── Program utama ────────────────────────────────────────────────────────────
def main() -> None:
    if not SUMBER_VIDEO.is_file():
        raise FileNotFoundError(f"Video tidak ditemukan: {SUMBER_VIDEO}")

    SIMPAN_CSV.parent.mkdir(parents=True, exist_ok=True)

    model = load_model()
    analisis = AnalisisPostur(Konfigurasi())   # riwayat per siswa disimpan di dalam objek ini

    video = open_cam(str(SUMBER_VIDEO))
    fps = baca_fps(video)
    langkah = max(1, round(fps * INTERVAL))    # analisis 1 frame tiap `langkah` frame
    penulis: cv2.VideoWriter | None = None
    indeks = -1                                # nomor frame, mulai dari 0

    try:
        with SIMPAN_CSV.open("w", newline="", encoding="utf-8") as berkas_csv:
            tulis = csv.writer(berkas_csv)
            tulis.writerow([
                "frame", "waktu_detik", "terbaca",
                "menunduk", "bahu_miring", "tangan_naik", "tangan_baru_id",
            ])

            while True:
                frame = read_frame(video)
                if frame is None:          # akhir berkas video
                    break

                indeks += 1
                if indeks % langkah != 0:
                    continue

                t = indeks / fps           # waktu di dalam video (detik)

                # 1) deteksi: daftar semua orang di frame, lengkap dengan ID tracking
                annotated, orang = detect_pose(model, frame, imgsz=IMGSZ)

                # 2) analisis: metrik, durasi, dan status per siswa
                hasil = analisis.update(orang, t)

                # 3) gambar label dan kumpulkan ringkasan
                tampil = gambar_hasil(annotated, hasil)
                info = ringkas(hasil)

                # 4) raise hand: hanya muncul pada saat tangan BARU dianggap terangkat
                baru = tangan_baru(hasil)
                if baru:
                    print(f"[{t:6.1f}s] Siswa #{', #'.join(map(str, baru))} mengangkat tangan")
                    bunyikan()             # jeda antar bunyi diatur di alert.bunyikan

                if penulis is None:
                    tinggi, lebar = tampil.shape[:2]
                    penulis = buat_penulis(SIMPAN_VIDEO, fps / langkah, lebar, tinggi)
                penulis.write(tampil)

                tulis.writerow([
                    indeks,
                    round(t, 3),
                    info["jumlah_terbaca"],
                    info["menunduk"],
                    info["bahu_miring"],
                    info["tangan_naik"],
                    " ".join(map(str, baru)),
                ])

                if TAMPILKAN:
                    cv2.imshow(JENDELA, tampil)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        release_camera(video)
        if penulis is not None:
            penulis.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()