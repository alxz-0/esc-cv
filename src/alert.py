import platform
import subprocess
import threading
import time

_terakhir = 0.0 

def bunyi():
    try:
        sistem = platform.system()
        if sistem == "Windows":
            import winsound
            winsound.Beep(880, 150)
            winsound.Beep(1175, 250)
        elif sistem == "Darwin":
            subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)
        else:
            print("\a", end="", flush=True)
    except Exception:
        print("\a", end="", flush=True)

def bunyikan(jeda_min=2.0):
    global _terakhir
    sekarang = time.time()
    if sekarang - _terakhir < jeda_min:
        return False
    _terakhir = sekarang
    threading.Thread(target=bunyi, daemon=True).start()
    return True