"""
SafeTech Masaustu OpenCV Istemcisi (Orijinal gemini-code-1797780101728.py'nin duzeltilmis & guclendirilmis surumu)
Web arayuzu olmadan dogrudan masaustu OpenCV penceresinde calistirmak icin:
    python legacy_client.py
Klavye Kisayollari:
    [Q] Cikis   [1] SafeTech Pro (YOLO11n KKD)   [2] Repo TFLite   [N] Gece Gorusu   [M] Ayna
"""

import os
import time
import cv2

from backend.serial_driver import DeneyapStreamManager
from backend.vision_engine import SafeTechVisionEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def main():
    stream = DeneyapStreamManager(preferred_port=None, baud=921600)
    vision = SafeTechVisionEngine(MODELS_DIR)
    stream.start()

    print("SafeTech Masaustu Istemcisi baslatildi. Port:", stream.preferred_port)
    print("Kisayollar: [Q]=Cikis | [1]=YOLO11n KKD | [2]=Repo TFLite | [N]=Gece Gorusu | [M]=Yatay Ayna")

    mirror = False
    last_fid = -1
    try:
        while True:
            frame, fid, tel = stream.get_latest()
            if frame is None or fid == last_fid:
                time.sleep(0.01)
                continue
            last_fid = fid

            res, rendered = vision.analyze(frame)
            mode_map = {"hardhat": 3, "vest": 2, "mask": 1}
            stream.set_buzzer_mode(mode_map.get(res.primary_violation, 0))

            hdr = f"{tel.port} {tel.fps:.1f}FPS | {res.headline_tr} | Uyum:%{res.compliance_score}"
            cv2.rectangle(rendered, (0, 0), (rendered.shape[1], 32), (12, 16, 24), -1)
            cv2.putText(rendered, hdr, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 230, 255), 1, cv2.LINE_AA)

            cv2.imshow("SafeTech Edge OS - Deneyap Kamera Kontrol", rendered)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("1"):
                vision.update_config({"ai_mode": "safetech_pro"})
            elif key == ord("2"):
                vision.update_config({"ai_mode": "repo_tflite"})
            elif key == ord("n"):
                nxt = "night_clahe" if vision.visual_filter == "normal" else "normal"
                vision.update_config({"visual_filter": nxt})
            elif key == ord("m"):
                mirror = not mirror
                stream.configure_camera(hmirror=mirror)
    finally:
        stream.set_buzzer_mode(0)
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
