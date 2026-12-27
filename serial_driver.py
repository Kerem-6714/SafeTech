import json
import math
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import serial
import serial.tools.list_ports

HEADER_MAGIC = b"STF2"
HEADER_FMT = "<4sIhhhhhhhIIHBB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 34 bayt


@dataclass
class BoardTelemetry:
    connected: bool = False
    source_mode: str = "deneyap"       # Kullanicinin sectigi mod: "deneyap" | "webcam" | "demo"
    active_source: str = "deneyap"     # Su an gercekte akan kaynak: "deneyap" | "webcam" | "demo" | "waiting"
    auto_failover: bool = True         # Deneyap koparsa gecici webcam'e gec, gelince aninda Deneyap'a don!
    port: str = "COM5"
    baud: int = 921600
    protocol: str = "STF2"
    stream_epoch: int = 1              # Kaynak veya baglanti yenilendiginde artar -> arayuz MJPEG'i aninda tazeler
    reconnect_count: int = 0
    fps: float = 0.0
    kbps: float = 0.0
    frame_bytes: int = 0
    frame_width: int = 0
    frame_height: int = 0
    capture_ms: float = 0.0
    cam_ready: bool = False
    imu_ready: bool = False
    psram_active: bool = False
    free_psram_kb: float = 0.0
    free_heap_kb: float = 0.0
    temp_c: float = 25.0
    ax_g: float = 0.0
    ay_g: float = 0.0
    az_g: float = 1.0
    gx_dps: float = 0.0
    gy_dps: float = 0.0
    gz_dps: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    vibration_g: float = 0.0
    shock_alert: bool = False
    buzzer_pin_active: bool = False
    buzzer_mode: int = 0
    muted_by_button: bool = False
    gate_open_hw: bool = False
    gate_angle_cmd: int = 0
    total_frames: int = 0
    dropped_frames: int = 0
    last_error: str = ""
    last_event: str = ""
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "connected": self.connected,
            "source_mode": self.source_mode,
            "active_source": self.active_source,
            "auto_failover": self.auto_failover,
            "port": self.port,
            "baud": self.baud,
            "protocol": self.protocol,
            "stream_epoch": self.stream_epoch,
            "reconnect_count": self.reconnect_count,
            "fps": round(self.fps, 1),
            "kbps": round(self.kbps, 1),
            "frame_bytes": self.frame_bytes,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "capture_ms": round(self.capture_ms, 1),
            "cam_ready": self.cam_ready,
            "imu_ready": self.imu_ready,
            "psram_active": self.psram_active,
            "free_psram_kb": round(self.free_psram_kb, 1),
            "free_heap_kb": round(self.free_heap_kb, 1),
            "temp_c": round(self.temp_c, 1),
            "ax_g": round(self.ax_g, 3),
            "ay_g": round(self.ay_g, 3),
            "az_g": round(self.az_g, 3),
            "gx_dps": round(self.gx_dps, 1),
            "gy_dps": round(self.gy_dps, 1),
            "gz_dps": round(self.gz_dps, 1),
            "roll_deg": round(self.roll_deg, 1),
            "pitch_deg": round(self.pitch_deg, 1),
            "vibration_g": round(self.vibration_g, 3),
            "shock_alert": self.shock_alert,
            "buzzer_pin_active": self.buzzer_pin_active,
            "buzzer_mode": self.buzzer_mode,
            "muted_by_button": self.muted_by_button,
            "gate_open_hw": self.gate_open_hw,
            "gate_angle_cmd": self.gate_angle_cmd,
            "total_frames": self.total_frames,
            "dropped_frames": self.dropped_frames,
            "last_error": self.last_error,
            "last_event": self.last_event,
        }


def list_available_ports() -> List[Dict[str, str]]:
    ports = []
    for p in serial.tools.list_ports.comports():
        desc = p.description or ""
        hwid = p.hwid or ""
        combo = f"{desc} {hwid}".lower()
        is_deneyap = any(k in combo for k in ("cp210", "10c4:ea60", "ch340", "1a86:7523", "esp32", "silicon labs", "usb serial"))
        ports.append({
            "device": p.device,
            "description": desc,
            "hwid": hwid,
            "likely_deneyap": is_deneyap,
        })
    ports.sort(key=lambda x: (not x["likely_deneyap"], x["device"]))
    return ports


def find_deneyap_port(preferred: Optional[str] = None) -> Optional[str]:
    ports = list_available_ports()
    if not ports:
        return None
    if preferred:
        for p in ports:
            if p["device"].upper() == preferred.upper():
                return p["device"]
    # Tercih edilen port takili degilse ama baska bir Deneyap/CP210x portu geldiyse onu yakala
    for p in ports:
        if p["likely_deneyap"]:
            return p["device"]
    return ports[0]["device"]


class DeneyapStreamManager:
    """
    Thread-safe, hot-plug (tak-calistir) destekli Deneyap Kart & PC Webcam akis yoneticisi.
    Tum seri port ve webcam acma/kapama islemleri YALNIZCA worker thread icinde yapilir;
    boylece Windows serialwin32 overlapped I/O yarisi (TypeError) asla olusmaz.
    """

    def __init__(self, preferred_port: Optional[str] = None, baud: int = 921600):
        detected = find_deneyap_port(preferred_port)
        self.preferred_port = detected or preferred_port or "COM5"
        self.baud = baud
        self.source_mode = "deneyap"  # "deneyap" | "webcam" | "demo"
        self.auto_failover = False    # Kullanici istegiyle acilabilen oto-yedek; varsayilan net Deneyap/Webcam kontrolu

        self.telemetry = BoardTelemetry(
            port=self.preferred_port,
            baud=self.baud,
            source_mode=self.source_mode,
            active_source="waiting",
            auto_failover=self.auto_failover,
        )
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_id: int = 0
        self._cmd_queue: "queue.Queue[bytes]" = queue.Queue(maxsize=64)

        # Thread-safe kaynak degistirme / yeniden baglanma sinyalleri (HTTP thread -> Worker thread)
        self._control_lock = threading.Lock()
        self._requested_mode: Optional[str] = None
        self._requested_port: Optional[str] = None
        self._force_reconnect: bool = False

        self._running = False
        self._paused_for_flash = False
        self._thread: Optional[threading.Thread] = None
        self._ser: Optional[serial.Serial] = None
        self._webcam: Optional[cv2.VideoCapture] = None

        self._smooth_roll = 0.0
        self._smooth_pitch = 0.0
        self._shock_hold_until = 0.0
        self._desired_buzzer_mode = 0
        self._last_sent_buzzer_mode = -1
        self._last_buzzer_refresh = 0.0
        self._board_protocol = "STF2"  # Webcam/simulasyonda telemetry.protocol kartinkini gostermez
        # D13 Kapi Servosu (0 = Kilitli, 90 = Acik)
        self._desired_gate_angle = 0
        self._last_sent_gate_angle = -1
        self._last_gate_refresh = 0.0
        self._consecutive_serial_misses = 0
        self._last_port_probe_ts = 0.0

        self.camera_settings = {
            "resolution": "3",  # '0'=QVGA, '1'=CIF, '2'=HVGA, '3'=VGA
            "quality": 12,
            "hmirror": False,
            "vflip": False,
            "brightness": 0,
            "rotation": 180,
        }

    def _bump_epoch(self, event_msg: str = ""):
        with self._lock:
            self.telemetry.stream_epoch += 1
            if event_msg:
                self.telemetry.last_event = event_msg

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, name="DeneyapSerialWorker", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._close_serial_internal()
        self._close_webcam_internal()

    def set_source(self, mode: str, port: Optional[str] = None, auto_failover: Optional[bool] = None):
        """HTTP thread'inden guvenle cagrilir; cihaz kapatma/acmayi worker thread'e devreder."""
        with self._control_lock:
            if auto_failover is not None:
                self.auto_failover = bool(auto_failover)
                self.telemetry.auto_failover = self.auto_failover
            if port:
                self.preferred_port = port
            if mode in ("deneyap", "webcam", "demo"):
                self._requested_mode = mode
                self._requested_port = port
            self._force_reconnect = True

    def force_reconnect(self, port: Optional[str] = None):
        """Deneyap Kart veya aktif kaynagi aninda sifirlayip yeniden baglar."""
        with self._control_lock:
            if port:
                self.preferred_port = port
                self._requested_port = port
            self._force_reconnect = True

    def set_buzzer_mode(self, mode: int):
        self._desired_buzzer_mode = max(0, min(4, int(mode)))

    def toggle_hardware_mute(self):
        self._enqueue_cmd(b"S")

    def trigger_chirp(self):
        self._enqueue_cmd(b"B4")

    def play_melody_packet(self, packet_bytes: bytes):
        """Deneyap Kart D12 uzerinde 'N' ikili melodi paketini calar."""
        self._desired_buzzer_mode = 0  # Onceki ihlalin gomulu alarmi melodinin ustune binmesin
        self._enqueue_cmd(packet_bytes)

    def play_single_tone(self, freq_hz: int, dur_ms: int = 220):
        """Canli piyano tusu icin 'T' tek nota komutu gonderir."""
        f = max(0, min(6500, int(freq_hz)))
        d = max(25, min(3000, int(dur_ms)))
        self._enqueue_cmd(struct.pack("<cHH", b"T", f, d))

    def stop_melody(self):
        """Calmakta olan melodiyi aninda durdurur ('X')."""
        self._desired_buzzer_mode = 0
        self._enqueue_cmd(b"X")

    def set_buzzer_hardware_type(self, active_dc: bool):
        """True = Aktif DC Buzzer (cizirtisiz saf DC darbe), False = Pasif PWM Piezo Buzzer."""
        self.camera_settings["active_buzzer_hw"] = bool(active_dc)
        self._enqueue_cmd(b"H1" if active_dc else b"H0")

    def configure_camera(
        self,
        resolution: Optional[str] = None,
        quality: Optional[int] = None,
        hmirror: Optional[bool] = None,
        vflip: Optional[bool] = None,
        brightness: Optional[int] = None,
        rotation: Optional[int] = None,
    ):
        if rotation is not None and int(rotation) in (0, 90, 180, 270):
            self.camera_settings["rotation"] = int(rotation)
        if resolution is not None and str(resolution) in ("0", "1", "2", "3"):
            self.camera_settings["resolution"] = str(resolution)
            self._enqueue_cmd(b"R" + str(resolution).encode("ascii"))
        if quality is not None:
            q = max(6, min(40, int(quality)))
            self.camera_settings["quality"] = q
            self._enqueue_cmd(bytes([ord("Q"), q]))
        if hmirror is not None:
            self.camera_settings["hmirror"] = bool(hmirror)
            self._enqueue_cmd(b"M1" if hmirror else b"M0")
        if vflip is not None:
            self.camera_settings["vflip"] = bool(vflip)
            self._enqueue_cmd(b"V1" if vflip else b"V0")
        if brightness is not None:
            br = max(-2, min(2, int(brightness)))
            self.camera_settings["brightness"] = br
            self._enqueue_cmd(struct.pack("<cb", b"L", br))

    def _reapply_camera_settings_to_board(self, ser: serial.Serial):
        """Deneyap Kart takilip yeniden baglandiginda kullanicinin OV2640 ayarlarini karta geri yukler."""
        try:
            res = self.camera_settings.get("resolution", "3")
            if res != "3":
                ser.write(b"R" + str(res).encode("ascii"))
            if self.camera_settings.get("hmirror"):
                ser.write(b"M1")
            if self.camera_settings.get("vflip"):
                ser.write(b"V1")
            br = int(self.camera_settings.get("brightness", 0))
            if br != 0:
                ser.write(struct.pack("<cb", b"L", br))
        except Exception:
            pass

    def _enqueue_cmd(self, data: bytes):
        try:
            self._cmd_queue.put_nowait(data)
        except queue.Full:
            pass

    def get_latest(self) -> Tuple[Optional[np.ndarray], int, BoardTelemetry]:
        with self._lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            fid = self._latest_frame_id
            tel = self.telemetry
        return frame, fid, tel

    # ---- YALNIZCA WORKER THREAD TARAFINDAN CAGRILAN CIHAZ FONKSIYONLARI ----
    def _close_serial_internal(self):
        if self._ser is not None:
            try:
                if self._ser.is_open:
                    try:
                        self._ser.write(b"0")
                    except Exception:
                        pass
                    self._ser.close()
            except Exception:
                pass
            self._ser = None

    def _close_webcam_internal(self):
        if self._webcam is not None:
            try:
                self._webcam.release()
            except Exception:
                pass
            self._webcam = None

    def _open_webcam_internal(self) -> bool:
        self._close_webcam_internal()
        # Windows'ta DirectShow (CAP_DSHOW) 150ms icinde aninda acilir; yedek olarak CAP_ANY denenir
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            try:
                cap = cv2.VideoCapture(0, backend)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None:
                        self._webcam = cap
                        self.telemetry.connected = True
                        self.telemetry.active_source = "webcam"
                        self.telemetry.protocol = "PC_WEBCAM"
                        self.telemetry.cam_ready = True
                        self.telemetry.last_error = ""
                        self._publish_frame(test_frame, test_frame.nbytes // 10, source_tag="webcam")
                        self._bump_epoch("PC Webcam aktif")
                        return True
                if cap is not None:
                    cap.release()
            except Exception:
                pass

        self.telemetry.connected = False
        self.telemetry.last_error = "PC Webcam acilamadi ( baska bir uygulama kullaniyor olabilir )"
        return False

    def _open_serial_internal(self, background_only: bool = False) -> bool:
        self._close_serial_internal()
        port = find_deneyap_port(self.preferred_port)
        if not port:
            if not background_only:
                self.telemetry.connected = False
                self.telemetry.cam_ready = False
                self.telemetry.last_error = f"Deneyap Kart USB bekleniyor ({self.preferred_port} takili degil)"
            return False

        try:
            ser = serial.Serial()
            ser.port = port
            ser.baudrate = self.baud
            ser.timeout = 0.65
            ser.write_timeout = 0.65
            ser.dtr = False
            ser.rts = False
            ser.open()

            # Kart yeni takildiysa ESP32 boot + OV2640 baslatma suresi icin kisa bekleme ve tampon temizligi
            time.sleep(0.30)
            ser.reset_input_buffer()

            protocol = None
            # En fazla 2 deneme ile kartin hazir oldugunu dogrula (yeni takilan kartlarda ilk 200ms boot mesaji gelebilir)
            for _attempt in range(2):
                ser.reset_input_buffer()
                ser.write(b"P")
                line = ser.readline()
                if b"SAFETECH_DENEYAP_V2" in line:
                    protocol = "STF2"
                    try:
                        raw_txt = line.decode("utf-8", errors="ignore")
                        j_start = raw_txt.find("{")
                        if j_start >= 0:
                            info = json.loads(raw_txt[j_start:].strip())
                            self.telemetry.cam_ready = bool(info.get("cam", True))
                            self.telemetry.imu_ready = bool(info.get("imu", False))
                    except Exception:
                        pass
                    break

                # 'F' ikili baslik testi
                ser.reset_input_buffer()
                ser.write(b"F")
                if self._sync_magic(ser, max_scan=256):
                    rest = self._read_exact(ser, HEADER_SIZE - 4)
                    if len(rest) == HEADER_SIZE - 4:
                        vals = struct.unpack(HEADER_FMT, HEADER_MAGIC + rest)
                        jlen = vals[1]
                        if 0 < jlen < 250000:
                            _ = self._read_exact(ser, jlen)
                    protocol = "STF2"
                    break
                time.sleep(0.20)

            if protocol is None:
                # Klasik 'C' protokolu testi
                ser.reset_input_buffer()
                ser.write(b"C")
                hdr4 = self._read_exact(ser, 4)
                if len(hdr4) == 4:
                    sz = struct.unpack("<I", hdr4)[0]
                    if 0 < sz < 250000:
                        _ = self._read_exact(ser, sz)
                        protocol = "CLASSIC_C"

            if protocol is None:
                ser.close()
                self.telemetry.connected = False
                self.telemetry.last_error = f"{port} acildi ancak Deneyap Kamera yanit vermiyor (yeniden deneniyor...)"
                return False

            # Karta mevcut cozunurluk/ayna ayarlarini geri yukle
            self._reapply_camera_settings_to_board(ser)
            while not self._cmd_queue.empty():
                try:
                    self._cmd_queue.get_nowait()
                except queue.Empty:
                    break

            self._ser = ser
            self._board_protocol = protocol
            self.preferred_port = port
            self.telemetry.port = port
            self.telemetry.protocol = protocol if not background_only else self.telemetry.protocol
            if not background_only:
                self.telemetry.connected = True
                self.telemetry.active_source = "deneyap"
                self.telemetry.last_error = ""
                self.telemetry.reconnect_count += 1
                self._bump_epoch(f"Deneyap Kart baglandi ({port} • {protocol})")
            self._consecutive_serial_misses = 0
            self._last_sent_buzzer_mode = -1
            self._last_sent_gate_angle = -1
            return True
        except Exception as e:
            self.telemetry.connected = False
            self.telemetry.last_error = f"{port} baglanti bekleniyor: {e}"
            return False

    @staticmethod
    def _read_exact(ser: serial.Serial, n: int) -> bytes:
        buf = bytearray()
        t_deadline = time.perf_counter() + 0.85
        while len(buf) < n:
            chunk = ser.read(n - len(buf))
            if chunk:
                buf.extend(chunk)
            elif time.perf_counter() > t_deadline:
                break
        return bytes(buf)

    def _sync_magic(self, ser: serial.Serial, max_scan: int = 512) -> bool:
        window = bytearray()
        for _ in range(max_scan):
            b = ser.read(1)
            if not b:
                return False
            window.extend(b)
            if len(window) > 4:
                del window[0]
            if bytes(window) == HEADER_MAGIC:
                return True
        return False

    def _read_frame_stf2(self, ser: serial.Serial) -> Optional[Tuple[np.ndarray, int]]:
        ser.write(b"F")
        first4 = self._read_exact(ser, 4)
        if first4 != HEADER_MAGIC:
            if not self._sync_magic(ser):
                return None
            first4 = HEADER_MAGIC

        rest = self._read_exact(ser, HEADER_SIZE - 4)
        if len(rest) != (HEADER_SIZE - 4):
            return None

        (
            _magic,
            jpeg_len,
            ax,
            ay,
            az,
            gx,
            gy,
            gz,
            temp_c100,
            free_psram,
            free_heap,
            capture_dt100,
            flags,
            buzzer_mode,
        ) = struct.unpack(HEADER_FMT, first4 + rest)

        tel = self.telemetry
        tel.cam_ready = bool(flags & 0x01)
        tel.imu_ready = bool(flags & 0x02)
        tel.buzzer_pin_active = bool(flags & 0x04)
        tel.muted_by_button = bool(flags & 0x08)
        tel.psram_active = bool(flags & 0x10)
        tel.gate_open_hw = bool(flags & 0x20)
        tel.buzzer_mode = int(buzzer_mode)
        tel.free_psram_kb = free_psram / 1024.0
        tel.free_heap_kb = free_heap / 1024.0
        tel.capture_ms = capture_dt100 * 0.1

        if tel.imu_ready:
            tel.temp_c = temp_c100 / 100.0
            tel.ax_g = ax / 16384.0
            tel.ay_g = ay / 16384.0
            tel.az_g = az / 16384.0
            tel.gx_dps = gx / 114.28
            tel.gy_dps = gy / 114.28
            tel.gz_dps = gz / 114.28

            roll = math.degrees(math.atan2(tel.ay_g, max(1e-4, math.hypot(tel.ax_g, tel.az_g))))
            pitch = math.degrees(math.atan2(-tel.ax_g, max(1e-4, math.hypot(tel.ay_g, tel.az_g))))
            self._smooth_roll = 0.72 * self._smooth_roll + 0.28 * roll
            self._smooth_pitch = 0.72 * self._smooth_pitch + 0.28 * pitch
            tel.roll_deg = self._smooth_roll
            tel.pitch_deg = self._smooth_pitch

            norm_g = math.sqrt(tel.ax_g ** 2 + tel.ay_g ** 2 + tel.az_g ** 2)
            vib = abs(norm_g - 1.0)
            tel.vibration_g = vib
            now = time.time()
            if vib > 0.38:
                self._shock_hold_until = now + 2.5
            tel.shock_alert = now < self._shock_hold_until

        if jpeg_len == 0 or jpeg_len > 300_000:
            if jpeg_len > 300_000:
                ser.reset_input_buffer()
            return None

        jpg_bytes = self._read_exact(ser, jpeg_len)
        if len(jpg_bytes) != jpeg_len:
            return None

        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        return frame, jpeg_len + HEADER_SIZE

    def _read_frame_classic(self, ser: serial.Serial) -> Optional[Tuple[np.ndarray, int]]:
        ser.write(b"C")
        raw_sz = self._read_exact(ser, 4)
        if len(raw_sz) < 4:
            return None
        sz = struct.unpack("<I", raw_sz)[0]
        if sz == 0 or sz > 250_000:
            if sz > 250_000:
                ser.reset_input_buffer()
            return None
        jpg_bytes = self._read_exact(ser, sz)
        if len(jpg_bytes) != sz:
            return None
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        self.telemetry.cam_ready = True
        return frame, sz + 4

    def _generate_status_frame(self, title: str, subtitle: str) -> np.ndarray:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (18, 16, 14)
        for x in range(0, 640, 40):
            cv2.line(img, (x, 0), (x, 480), (30, 28, 24), 1)
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (30, 28, 24), 1)
        pulse = int(120 + 100 * abs(math.sin(time.time() * 3.2)))
        cv2.circle(img, (320, 185), 34, (40, pulse, 255), 3, cv2.LINE_AA)
        cv2.putText(img, title[:46], (65, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (60, 215, 255), 2, cv2.LINE_AA)
        cv2.putText(img, subtitle[:64], (65, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (175, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(
            img,
            "USB kablosu takildiginda yayin aninda otomatik baslar",
            (95, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (110, 220, 160),
            1,
            cv2.LINE_AA,
        )
        return img

    def _generate_demo_frame(self, t: float) -> np.ndarray:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (26, 22, 18)
        for x in range(0, 640, 40):
            cv2.line(img, (x, 0), (x, 480), (42, 36, 30), 1)
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (42, 36, 30), 1)
        cx = int(320 + 90 * math.sin(t * 0.9))
        cy = 230
        cv2.rectangle(img, (cx - 65, cy + 45), (cx + 65, 460), (40, 140, 235), -1)
        cv2.circle(img, (cx, cy), 44, (150, 175, 210), -1)
        wearing = (int(t / 4.0) % 2) == 0
        if wearing:
            cv2.ellipse(img, (cx, cy - 18), (50, 34), 0, 180, 360, (0, 215, 255), -1)
            cv2.rectangle(img, (cx - 56, cy - 22), (cx + 56, cy - 12), (0, 195, 240), -1)
        cv2.putText(
            img,
            "SIMULASYON MODU AKTIF",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (180, 200, 220),
            2,
        )
        return img

    def _handle_pending_switch(self):
        with self._control_lock:
            req_mode = self._requested_mode
            req_port = self._requested_port
            do_reconnect = self._force_reconnect
            self._requested_mode = None
            self._requested_port = None
            self._force_reconnect = False

        if not do_reconnect and req_mode is None:
            return

        if req_port:
            self.preferred_port = req_port
            self.telemetry.port = req_port

        if req_mode is not None:
            self.source_mode = req_mode
            self.telemetry.source_mode = req_mode

        # Yalnizca gecis yapilan karsi cihazi kapat; Deneyap seri baglantisini webcam modunda bile
        # acik tutabiliriz ki kullanici PC Webcam izlerken bile Deneyap D12 Buzzer'dan muzik/alarm calabilsin!
        if self.source_mode == "deneyap" or do_reconnect:
            self._close_webcam_internal()
        if do_reconnect and req_mode in (None, "deneyap"):
            self._close_serial_internal()
        if self.source_mode == "demo":
            self._close_webcam_internal()
        self.telemetry.fps = 0.0
        self.telemetry.kbps = 0.0
        self._consecutive_serial_misses = 0
        self._bump_epoch(f"Kaynak yenileniyor: {self.source_mode}")

    def _worker_loop(self):
        fps_counter = 0
        bytes_counter = 0
        t_window = time.perf_counter()

        while self._running:
            try:
                self._handle_pending_switch()

                if self._paused_for_flash:
                    self._close_serial_internal()
                    self.telemetry.connected = False
                    self.telemetry.active_source = "waiting"
                    self.telemetry.last_error = "Firmware yukleme icin port serbest birakildi..."
                    time.sleep(0.2)
                    continue

                # ---------------- 1) PC WEBCAM MODU ----------------
                if self.source_mode == "webcam":
                    # Deneyap Kart takiliysa D12 Buzzer muzik/alarm komutlarini gondermeye devam et!
                    self._flush_hardware_commands_only()
                    if self._webcam is None or not self._webcam.isOpened():
                        if not self._open_webcam_internal():
                            status_frm = self._generate_status_frame(
                                "PC WEBCAM ACILAMADI",
                                self.telemetry.last_error,
                            )
                            self._publish_frame(status_frm, 8000, source_tag="waiting")
                            time.sleep(0.8)
                            continue

                    ok, frame = self._webcam.read()
                    if ok and frame is not None:
                        self.telemetry.connected = True
                        self.telemetry.active_source = "webcam"
                        self.telemetry.protocol = "PC_WEBCAM"
                        self.telemetry.cam_ready = True
                        self._publish_frame(frame, frame.nbytes // 10, source_tag="webcam")
                        fps_counter += 1
                        bytes_counter += frame.nbytes // 12
                    else:
                        self._close_webcam_internal()
                        self.telemetry.connected = False
                        self.telemetry.last_error = "Webcam karesi alinamadi, yeniden aciliyor..."
                        time.sleep(0.3)

                # ---------------- 2) SIMULASYON MODU ----------------
                elif self.source_mode == "demo":
                    self._close_webcam_internal()
                    self._flush_hardware_commands_only()
                    was_demo = self.telemetry.active_source == "demo"
                    frame = self._generate_demo_frame(time.time())
                    self.telemetry.connected = True
                    self.telemetry.active_source = "demo"
                    self.telemetry.protocol = "SIM_ENGINE"
                    self.telemetry.cam_ready = True
                    self.telemetry.last_error = ""
                    self._publish_frame(frame, 18000, source_tag="demo")
                    if not was_demo:
                        self._bump_epoch("Simulasyon modu aktif")
                    fps_counter += 1
                    bytes_counter += 18000
                    time.sleep(0.05)

                # ---------------- 3) DENEYAP KART (USB-SERIAL + HOT-PLUG + OTO-YEDEK) ----------------
                else:
                    if self._ser is None or not self._ser.is_open:
                        now = time.perf_counter()
                        # Her 0.45 saniyede bir Deneyap USB portunu yokla
                        if (now - self._last_port_probe_ts) >= 0.45:
                            self._last_port_probe_ts = now
                            if self._open_serial_internal():
                                # Deneyap geri geldi! Yedek webcam aciksa kapat ve aninda Deneyap'a don!
                                self._close_webcam_internal()
                                fps_counter = 0
                                bytes_counter = 0
                                t_window = time.perf_counter()

                        # Hala bagli degilse: Oto-yedek aciksa gecici olarak PC Webcam akit, kapaliysa canli bekleme ekrani goster
                        if self._ser is None:
                            if self.auto_failover:
                                if self._webcam is None or not self._webcam.isOpened():
                                    self._open_webcam_internal()
                                if self._webcam is not None and self._webcam.isOpened():
                                    ok, wframe = self._webcam.read()
                                    if ok and wframe is not None:
                                        self.telemetry.active_source = "webcam"
                                        self.telemetry.protocol = "OTO_YEDEK_WEBCAM"
                                        self._publish_frame(wframe, wframe.nbytes // 10, source_tag="webcam")
                                        fps_counter += 1
                                        bytes_counter += wframe.nbytes // 12
                                        continue
                            # Oto-yedek kapaliysa canli animasyonlu "Deneyap Bekleniyor" karesi yayinla (goruntu asla donmaz!)
                            wait_frm = self._generate_status_frame(
                                "DENEYAP KART BAGLANTISI BEKLENIYOR...",
                                self.telemetry.last_error or f"{self.preferred_port} portu taranıyor...",
                            )
                            self.telemetry.active_source = "waiting"
                            self._publish_frame(wait_frm, 6000, source_tag="waiting")
                            time.sleep(0.25)
                            continue

                    # Seri port acik: Deneyap Kameradan kare oku
                    ser = self._ser
                    while not self._cmd_queue.empty():
                        cmd = self._cmd_queue.get_nowait()
                        ser.write(cmd)

                    self._sync_buzzer(ser)
                    self._sync_gate(ser)

                    if self.telemetry.protocol == "STF2":
                        res = self._read_frame_stf2(ser)
                    else:
                        res = self._read_frame_classic(ser)

                    if res is not None:
                        frame, nbytes = res
                        self._consecutive_serial_misses = 0
                        self.telemetry.connected = True
                        self.telemetry.active_source = "deneyap"
                        self._publish_frame(frame, nbytes, source_tag="deneyap")
                        fps_counter += 1
                        bytes_counter += nbytes
                    else:
                        self._consecutive_serial_misses += 1
                        self.telemetry.dropped_frames += 1
                        # Ust uste 3 kez kare gelmezse (kablo cekildi / kart resetlendi) portu derhal sifirla!
                        if self._consecutive_serial_misses >= 3:
                            self.telemetry.connected = False
                            self.telemetry.last_error = f"{self.telemetry.port} baglantisi koptu, otomatik araniyor..."
                            self._close_serial_internal()
                            self._bump_epoch("Deneyap baglantisi koptu")
                        else:
                            time.sleep(0.02)

                dt = time.perf_counter() - t_window
                if dt >= 0.6:
                    self.telemetry.fps = fps_counter / dt
                    self.telemetry.kbps = (bytes_counter * 8.0 / 1000.0) / dt
                    fps_counter = 0
                    bytes_counter = 0
                    t_window = time.perf_counter()

            except Exception as e:
                # Hicbir istisna worker thread'i olduremez! Portu temizle ve otomatik devam et.
                self.telemetry.connected = False
                self.telemetry.last_error = f"Akis yenileniyor: {e}"
                self._close_serial_internal()
                self._close_webcam_internal()
                self._bump_epoch("Baglanti sifirlandi")
                time.sleep(0.4)

    def set_gate_angle(self, angle: int):
        """D13 kapi servosu hedef acisi (0 = kilitli, 90 = acik)."""
        self._desired_gate_angle = max(0, min(90, int(angle)))
        self.telemetry.gate_angle_cmd = self._desired_gate_angle

    def _buzzer_needs_sync(self) -> bool:
        return self._desired_buzzer_mode != self._last_sent_buzzer_mode or (
            self._desired_buzzer_mode != 0 and (time.perf_counter() - self._last_buzzer_refresh) > 1.2
        )

    def _sync_buzzer(self, ser: serial.Serial):
        """Alarm modunu degistiyse gonder; calarken her 1.2 sn'de yenile (kart watchdog'u 3.5 sn'de susturur)."""
        if not self._buzzer_needs_sync():
            return
        mode = self._desired_buzzer_mode
        if self._board_protocol == "STF2":
            ser.write(f"B{mode}".encode("ascii"))
        else:
            ser.write(b"1" if mode > 0 else b"0")
        self._last_sent_buzzer_mode = mode
        self._last_buzzer_refresh = time.perf_counter()

    def _gate_needs_sync(self) -> bool:
        return self._desired_gate_angle != self._last_sent_gate_angle or (
            self._desired_gate_angle > 0 and (time.perf_counter() - self._last_gate_refresh) > 1.5
        )

    def _sync_gate(self, ser: serial.Serial):
        """Servo acisini degistiyse gonder; acikken her 1.5 sn'de yenile (kart watchdog'u 5 sn'de kilitler)."""
        if self._board_protocol != "STF2" or not self._gate_needs_sync():
            return
        angle = self._desired_gate_angle
        ser.write(bytes([ord("G"), angle]))
        self._last_sent_gate_angle = angle
        self._last_gate_refresh = time.perf_counter()

    def _flush_hardware_commands_only(self):
        """Webcam veya Simulasyon modundayken bile Deneyap Kart takiliysa D12 buzzer ve D13 kapi komutlarini iletir."""
        if self._cmd_queue.empty() and not self._buzzer_needs_sync() and not self._gate_needs_sync():
            return
        try:
            if self._ser is None or not self._ser.is_open:
                now = time.perf_counter()
                if (now - self._last_port_probe_ts) >= 1.2:
                    self._last_port_probe_ts = now
                    self._open_serial_internal(background_only=True)
            if self._ser is not None and self._ser.is_open:
                while not self._cmd_queue.empty():
                    self._ser.write(self._cmd_queue.get_nowait())
                self._sync_buzzer(self._ser)
                self._sync_gate(self._ser)
        except Exception:
            self._close_serial_internal()

    def _publish_frame(self, frame: np.ndarray, packet_bytes: int, source_tag: str = "deneyap"):
        if source_tag == "deneyap":
            rot = self.camera_settings.get("rotation", 0)
            if rot == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rot == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = frame.shape[:2]
        with self._lock:
            self._latest_frame = frame
            self._latest_frame_id += 1
            self.telemetry.frame_bytes = packet_bytes
            self.telemetry.frame_width = w
            self.telemetry.frame_height = h
            self.telemetry.total_frames += 1
            self.telemetry.updated_at = time.time()
