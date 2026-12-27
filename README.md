# SafeTech Edge OS v2.0 — Deneyap Kart Yerel İSG & KKD Yapay Zeka Komuta Merkezi

[Kerem-6714/SafeTech](https://github.com/Kerem-6714/SafeTech) projesi temel alınarak geliştirilmiş; **Deneyap Kart + Deneyap Kamera (OV2640) + Dahili 6-Eksen IMU (LSM6DSM) + Fiziksel Buzzer (`D12`)** donanımı ile **%100 lokalde (bulutsuz / internetsiz)** çalışan gerçek zamanlı İş Sağlığı ve Güvenliği (İSG) Yapay Zeka Komuta Merkezi.

---

## Neler Yapıldı ve Geliştirildi?

1. **Deneyap Kart Çift Tamponlu (PSRAM) Yüksek Hızlı Kamera & Sensör Yazılımı (`firmware/safetech_deneyap/safetech_deneyap.ino`)**
   - **ESP32-WROVER-E 8MB PSRAM** üzerinde `fb_count = 2` ve `CAMERA_GRAB_LATEST` ile sıfır kare gecikmeli (0.0 ms bekleme) **640×480 VGA** / **QVGA 25+ FPS** görüntü akışı.
   - Deneyap Kart üzerindeki dahili **LSM6DSM 6-eksen IMU** (`SDA=4, SCL=15`) okunarak kartın eğimi (`Roll` / `Pitch`), sıcaklığı ve **Sarsıntı / Sabotaj (Darbe)** durumu gerçek zamanlı paketlendi (`STF2` 34-bayt ikili telemetri başlığı).
   - `D12` pinindeki fiziksel Buzzer için bloklamayan darbe/siren desen motoru, PC bağlantı kopma koruması (3.5 sn Watchdog) ve kart üzerindeki fiziksel **`BOOT` (`GPKEY`)** tuşuyla **15 saniye donanımsal alarm susturma** eklendi.
   - Orijinal repodaki `'C'`, `'1'`, `'0'` seri komutlarıyla da **%100 geriye dönük uyumlu** tutuldu.

2. **Orijinal Repo Modeli (`baret_model.tflite`) Hata Tespiti + Çoklu Yerel Yapay Zeka Motoru (`backend/vision_engine.py`)**
   - **Tespit Edilen & Giderilen 2 Kritik Hata:**
     1. `baret_model.tflite` içinde zaten `layers.Rescaling(1./255)` katmanı varken orijinal Python kodunda tekrar `/ 255.0` yapıldığı için modele sürekli `~0` (simsiyah görüntü) gidiyor ve sabit `0.89 BARET VAR` çıktısı üretiyordu — düzeltildi.
     2. `Baret_model.ipynb` içinde `image_dataset_from_directory('dataset')` kök klasöre çağrıldığı için model Roboflow'un `test / train / valid` klasörlerini 3 sınıf olarak öğrenmişti (`%70` sabit doğruluk). Düzeltilmiş eğitim defteri `notebooks/Baret_model_Fixed.ipynb` olarak eklendi.
   - **3 Seçilebilir %100 Yerel AI Modu:**
     - **SafeTech Pro (YOLO11n KKD ONNX + Füzyon):** `onnxruntime` üzerinde lokal çalışan 10 sınıflı (`Baret Var`, `Baret Yok!`, `Maske Var/Yok`, `İkaz Yeleği Var/Yok`, `Personel`, `Güvenlik Dubası`, `İş Makinesi`, `Araç`) gerçek zamanlı nesne tespiti ve konum kutuları (Bounding Box).
     - **Kameradan Canlı Öğret (Anında Few-Shot Kalibrasyon):** Masanızdaki herhangi bir bareti/şapkayı veya baretsiz durumu Deneyap Kamera'dan tek tıkla örnekleyip **<100 ms** içinde kişiselleştirilmiş sınıflandırıcı eğitme.
     - **Repo `baret_model.tflite` Modu:** `ai-edge-litert` XNNPACK üzerinde `<1 ms` hızında çalışan canlı nöral çıktı izleyici.

3. **3B Dijital İkiz & Taktik Web Komuta Merkezi (`frontend/`)**
   - Repodaki **`white_mesh.glb`** 3B modeli Three.js ile sahneye yüklenerek Deneyap Kart'ın fiziksel **IMU eğim verisiyle eşzamanlı 3 boyutlu hareket eden Dijital İkiz** haline getirildi!
   - Canlı video üzerinde fare ile **İSG Yasaklı Bölge (ROI)** çizimi, **Gece Görüşü (CLAHE)** / **Termal İSG** / **Siber Kenar** görüntü işleme modları, **OV2640 Donanım Sensör Kontrolleri** (Çözünürlük, Ayna, Dikey Çevir, Parlaklık) ve **Otomatik İhlal Kanıt Galerisi**.

---

## Hızlı Çalıştırma

### 1. Web Komuta Merkezi (Önerilen)
`baslat.bat` dosyasına çift tıklayın veya terminalden çalıştırın:
```powershell
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```
Tarayıcıda **`http://127.0.0.1:8000`** adresini açın.

### 2. Klasik Masaüstü OpenCV Penceresi
```powershell
python legacy_client.py
```

---

## Donanım Bağlantı Özeti (Deneyap Kart)
| Bileşen | Deneyap Kart Bağlantısı | Açıklama |
|---|---|---|
| **Deneyap Kamera (OV2640)** | 24-Pin FPC Kamera Soketi | Çift tamponlu PSRAM JPEG akışı |
| **Aktif Buzzer / Alarm** | **`D12`** (+) ve **`GND`** (-) | Akıllı İSG darbe/siren çıkışı |
| **Kapı Servosu** | **`D13`** (sinyal), harici **5V** ve ortak **`GND`** | 0° kilitli, tüm seçili KKD tamamsa 90° açık |
| **Dahili 6-Eksen IMU** | Dahili `LSM6DSM` (`I2C 4/15`) | 3B Dijital İkiz eğim + Sarsıntı/Sabotaj |
| **Donanım Susturma Tuşu** | Dahili **`BOOT` (`GPKEY`)** | Fiziksel 15 sn alarm susturma |
