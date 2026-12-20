import struct
import time
import cv2
import numpy as np
import serial
import tensorflow as tf

PORT = "COM3"           # Deneyap Kart COM portunu yazın
BAUD = 921600
MODEL_YOLU = "baret_model.tflite"
ESIK_DEGERI = 0.70

interpreter = tf.lite.Interpreter(model_path=MODEL_YOLU)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

_, yukseklik, genislik, _ = input_details[0]["shape"]
giris_tipi = input_details[0]["dtype"]

ser = serial.Serial(PORT, BAUD, timeout=3)
time.sleep(2)
ser.reset_input_buffer()


def tam_oku(n):
    veri = bytearray()
    while len(veri) < n:
        parca = ser.read(n - len(veri))
        if not parca:
            break
        veri.extend(parca)
    return bytes(veri)


try:
    while True:
        ser.write(b"C")

        boyut_ham = tam_oku(4)
        if len(boyut_ham) < 4:
            continue

        boyut = struct.unpack("<I", boyut_ham)[0]
        if boyut == 0 or boyut > 200_000:
            continue

        jpeg_veri = tam_oku(boyut)
        if len(jpeg_veri) != boyut:
            continue

        np_arr = np.frombuffer(jpeg_veri, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (genislik, yukseklik))

        if giris_tipi == np.float32:
            girdi = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
        else:
            girdi = np.expand_dims(resized.astype(giris_tipi), axis=0)

        interpreter.set_tensor(input_details[0]["index"], girdi)
        interpreter.invoke()
        cikti = interpreter.get_tensor(output_details[0]["index"])

        skor = float(np.max(cikti))

        if skor >= ESIK_DEGERI:
            ser.write(b"1")
            etiket = f"BARET VAR ({skor:.2f})"
        else:
            ser.write(b"0")
            etiket = f"BARET YOK ({skor:.2f})"

        cv2.putText(frame, etiket, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("OV2640 Baret Kontrol", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            ser.write(b"0")
            break

finally:
    try:
        ser.write(b"0")
        ser.close()
    except Exception:
        pass
    cv2.destroyAllWindows()