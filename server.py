import asyncio
import base64
import json
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.melody_engine import (
    INDUSTRIAL_SOUND_PROFILES,
    build_deneyap_melody_packet,
    extract_melody_from_audio_bytes,
    get_sound_profiles_list,
)
from backend.serial_driver import DeneyapStreamManager, list_available_ports
from backend.vision_engine import SafeTechVisionEngine, VisionResult

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")
CUSTOM_SOUNDS_DIR = os.path.join(BASE_DIR, "snapshots", "custom_sounds")
INCIDENTS_FILE = os.path.join(SNAPSHOTS_DIR, "incidents.json")

os.makedirs(SNAPSHOTS_DIR, exist_ok=True)
os.makedirs(CUSTOM_SOUNDS_DIR, exist_ok=True)


class SourceUpdateReq(BaseModel):
    mode: str
    port: Optional[str] = None
    auto_failover: Optional[bool] = None


class ReconnectReq(BaseModel):
    port: Optional[str] = None


class CameraConfigReq(BaseModel):
    resolution: Optional[str] = None
    quality: Optional[int] = None
    hmirror: Optional[bool] = None
    vflip: Optional[bool] = None
    brightness: Optional[int] = None
    rotation: Optional[int] = None


class VisionConfigReq(BaseModel):
    ai_mode: Optional[str] = None
    visual_filter: Optional[str] = None
    auto_clahe: Optional[bool] = None
    conf_threshold: Optional[float] = None
    roi_enabled: Optional[bool] = None
    roi_norm: Optional[List[float]] = None
    enforced_rules: Optional[Dict[str, bool]] = None


class AutoRecordReq(BaseModel):
    enabled: bool


class BuzzerHwReq(BaseModel):
    active_dc: bool  # True = Aktif DC Buzzer, False = Pasif PWM Piezo


class SoundAssignReq(BaseModel):
    violation_type: str  # "hardhat" | "vest" | "mask"
    profile_id: str


class SoundTestReq(BaseModel):
    violation_type: str  # "hardhat" | "vest" | "mask"


class FewShotReq(BaseModel):
    label: str  # "safe" | "danger"


class GateModeReq(BaseModel):
    mode: str  # "auto" | "force_open" | "force_closed"


class GateConfigReq(BaseModel):
    open_angle: Optional[int] = None
    confirm_sec: Optional[float] = None
    hold_sec: Optional[float] = None


class SafeTechOrchestrator:
    def __init__(self):
        self.stream = DeneyapStreamManager(preferred_port=None, baud=921600)
        self.vision = SafeTechVisionEngine(MODELS_DIR)

        self._lock = threading.Lock()
        self._running = False
        self._worker: Optional[threading.Thread] = None

        self._latest_jpeg: Optional[bytes] = None
        self._latest_jpeg_seq: int = 0
        self._latest_rendered: Optional[np.ndarray] = None
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_vision = VisionResult()
        self._ai_fps: float = 0.0

        # Goruntu otomatik kayit salteri (Kullanici istegiyle varsayilan KAPALI — surekli fotograf cekmez!)
        self.auto_record_enabled: bool = False
        self.active_dc_buzzer: bool = False

        # Her ihlal turu icin AYRI ses atamasi (Baret / Yelek / Maske birbirinden farkli!)
        self.violation_sounds: Dict[str, Dict] = {
            "hardhat": {
                "profile_id": "hw_baret_kritik",
                "custom_name": "",
                "custom_audio_url": "",
                "custom_notes": [],
            },
            "vest": {
                "profile_id": "hw_yelek_ikaz",
                "custom_name": "",
                "custom_audio_url": "",
                "custom_notes": [],
            },
            "mask": {
                "profile_id": "hw_maske_uyari",
                "custom_name": "",
                "custom_audio_url": "",
                "custom_notes": [],
            },
        }

        self._active_alarm_target: Optional[str] = None
        self._preview_until: float = 0.0

        # Olay bazli gercekci sayaclar (ayni kisi dururken saniyede 10 kez artmaz, yeni ihlal olayinda +1 artar!)
        self._prev_violating: Dict[str, bool] = {"hardhat": False, "vest": False, "mask": False}
        self._last_count_ts: Dict[str, float] = {"hardhat": 0.0, "vest": 0.0, "mask": 0.0}
        self._last_auto_snap_ts: float = 0.0
        self._last_shock_snap_ts: float = 0.0

        self.incidents: List[Dict] = self._load_incidents()
        self.session_stats = self._fresh_stats()

        # ---------------- D13 KAPI / TURNIKE SERVO KONTROLU ----------------
        self.gate_mode: str = "auto"          # "auto" | "force_open" | "force_closed"
        self.gate_open_angle: int = 90
        self.gate_closed_angle: int = 0
        self.gate_confirm_sec: float = 1.2    # Tum ekipman bu sure boyunca kesintisiz dogrulanmali
        self.gate_hold_sec: float = 4.0       # Gecis icin kapi acik kalma suresi
        self._gate_open: bool = False
        self._gate_votes: deque = deque()     # (zaman, {ekipman: (tamam, eksik)})
        self._gate_last_ok_ts: float = 0.0
        self._gate_missing: List[str] = []
        self._gate_reason: str = "Kapı kilitli — personel bekleniyor"
        self._gate_progress: float = 0.0
        self.stream.set_gate_angle(self.gate_closed_angle)

    @staticmethod
    def _fresh_stats() -> Dict:
        return {
            "started_at": datetime.now().strftime("%H:%M:%S"),
            "hardhat_violations": 0,
            "vest_violations": 0,
            "mask_violations": 0,
            "total_violations": 0,
            "shock_events": 0,
            "gate_openings": 0,
        }

    def reset_stats(self):
        with self._lock:
            self.session_stats = self._fresh_stats()
            self._prev_violating = {"hardhat": False, "vest": False, "mask": False}

    def clear_incidents(self):
        with self._lock:
            for item in self.incidents:
                url = item.get("image_url", "")
                if url.startswith("/snapshots/"):
                    fp = os.path.join(SNAPSHOTS_DIR, os.path.basename(url))
                    if os.path.exists(fp):
                        try:
                            os.remove(fp)
                        except Exception:
                            pass
            self.incidents = []
            self._save_incidents()

    def _load_incidents(self) -> List[Dict]:
        if os.path.exists(INCIDENTS_FILE):
            try:
                with open(INCIDENTS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data[:30]
            except Exception:
                pass
        return []

    def _save_incidents(self):
        try:
            with open(INCIDENTS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.incidents[:30], f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def record_incident(self, frame_bgr: np.ndarray, kind: str, title: str, score: int) -> Dict:
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"{kind}_{ts_str}.jpg"
        fpath = os.path.join(SNAPSHOTS_DIR, fname)
        cv2.imwrite(fpath, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        entry = {
            "id": ts_str,
            "time": datetime.now().strftime("%H:%M:%S"),
            "kind": kind,
            "title": title,
            "compliance_score": score,
            "image_url": f"/snapshots/{fname}",
        }
        with self._lock:
            self.incidents.insert(0, entry)
            self.incidents = self.incidents[:30]
            self._save_incidents()
        return entry

    # ---------------- IHLAL TURUNE GORE AKUSTIK YONLENDIRICI ----------------
    def _dispatch_violation_sound(self, vtype: Optional[str], loop: bool = True):
        if vtype is None or vtype not in self.violation_sounds:
            if self._active_alarm_target is not None:
                self.stream.stop_melody()
                self.stream.set_buzzer_mode(0)
                self._active_alarm_target = None
            return

        cfg = self.violation_sounds[vtype]
        pid = cfg["profile_id"]

        if pid == "silent":
            self.stream.stop_melody()
            self.stream.set_buzzer_mode(0)
            self._active_alarm_target = vtype
            return

        if pid == "custom" and cfg["custom_notes"]:
            if self._active_alarm_target != vtype or not loop:
                pkt = build_deneyap_melody_packet(cfg["custom_notes"], loop=loop)
                self.stream.play_melody_packet(pkt)
                self._active_alarm_target = vtype
            return

        prof = INDUSTRIAL_SOUND_PROFILES.get(pid, INDUSTRIAL_SOUND_PROFILES["hw_baret_kritik"])
        hw_mode = prof.get("hw_mode", 0)
        notes = prof.get("notes", [])

        if hw_mode > 0 and loop:
            if self._active_alarm_target not in (None, vtype):
                self.stream.stop_melody()
            self.stream.set_buzzer_mode(hw_mode)
            self._active_alarm_target = vtype
        elif notes:
            if self._active_alarm_target != vtype or not loop:
                pkt = build_deneyap_melody_packet(notes, loop=loop)
                self.stream.play_melody_packet(pkt)
                self._active_alarm_target = vtype

    def test_violation_sound_once(self, vtype: str) -> Dict:
        if vtype not in self.violation_sounds:
            raise ValueError("Gecersiz ihlal tipi")
        cfg = self.violation_sounds[vtype]
        pid = cfg["profile_id"]
        if pid == "silent":
            return {"notes": [], "audio_url": ""}

        if pid == "custom" and cfg["custom_notes"]:
            notes = cfg["custom_notes"][:120]
            audio_url = cfg["custom_audio_url"]
        else:
            prof = INDUSTRIAL_SOUND_PROFILES.get(pid, INDUSTRIAL_SOUND_PROFILES["hw_baret_kritik"])
            notes = prof.get("notes", [])
            audio_url = ""

        if notes:
            dur_s = sum(d for _, d in notes) / 1000.0
            self._preview_until = time.time() + min(12.0, dur_s + 0.25)
            pkt = build_deneyap_melody_packet(notes, loop=False)
            self.stream.play_melody_packet(pkt)
            self._active_alarm_target = None  # Onizleme alarmin yerini aldi; ihlal suruyorsa bitince yeniden baslasin
        return {"notes": notes, "audio_url": audio_url}

    def silence_all_audio(self):
        self._preview_until = 0.0
        self._active_alarm_target = None
        self.stream.stop_melody()
        self.stream.set_buzzer_mode(0)

    # ---------------- D13 KAPI KARAR MOTORU ----------------
    def _evaluate_gate(self, res: VisionResult, active_source: str, now: float):
        rules = self.vision.enforced_rules
        names_tr = {"hardhat": "Baret", "vest": "Yelek", "mask": "Maske"}
        # Kadrajdaki HERKES donanimli olmali: tek kisinin ekipmani yanindakine kapi actirmasin
        need = max(1, res.persons_count)
        frame = {
            "hardhat": (res.hardhat_ok >= need, res.hardhat_missing > 0),
            "vest": (res.vest_ok >= need, res.vest_missing > 0),
            "mask": (res.mask_ok >= need, res.mask_missing > 0),
        }
        # YOLO kutulari tek tek karelerde kaybolur: kesintisiz kare yerine son karelerin oylamasina bak
        history = self._gate_votes  # HTTP thread'i mod degisiminde listeyi yenileyebilir
        history.append((now, frame))
        while now - history[0][0] > self.gate_confirm_sec + 0.3:
            history.popleft()
        votes = [f for _, f in history]
        recent = [f for t, f in history if now - t <= 0.5]

        def ratio(frames, key, idx):
            return sum(f[key][idx] for f in frames) / len(frames)

        ok_map = {k: ratio(votes, k, 0) >= 0.6 and ratio(votes, k, 1) <= 0.25 for k in frame}
        required = [k for k in ("hardhat", "vest", "mask") if rules.get(k, False)]
        missing = [k for k in required if not ok_map[k]]
        person_present = res.persons_count > 0 or res.hardhat_ok > 0 or res.vest_ok > 0 or res.mask_ok > 0
        explicit_violation = any(ratio(recent, k, 1) >= 0.5 for k in required)
        source_ok = active_source not in ("waiting",)

        all_ok = source_ok and person_present and not missing and not explicit_violation
        self._gate_missing = missing

        if self.gate_mode == "force_open":
            target_open = True
            self._gate_reason = "MANUEL: Kapı zorla açık tutuluyor"
            self._gate_progress = 1.0
        elif self.gate_mode == "force_closed":
            target_open = False
            self._gate_reason = "MANUEL: Kapı zorla kilitli"
            self._gate_progress = 0.0
        else:
            target_open = self._gate_open
            if all_ok:
                held = now - history[0][0]
                self._gate_progress = min(1.0, held / max(0.1, self.gate_confirm_sec))
                self._gate_last_ok_ts = now
                if held >= self.gate_confirm_sec:
                    target_open = True
                    self._gate_reason = "TÜM EKİPMAN TAMAM — GEÇİŞ SERBEST"
                else:
                    self._gate_reason = f"Ekipman doğrulanıyor... %{int(self._gate_progress * 100)}"
            else:
                self._gate_progress = 0.0
                if explicit_violation:
                    # Acik bir ihlal goruldugu an kapi derhal kilitlenir
                    target_open = False
                elif self._gate_open and (now - self._gate_last_ok_ts) > self.gate_hold_sec:
                    target_open = False

                if target_open:
                    remain = max(0.0, self.gate_hold_sec - (now - self._gate_last_ok_ts))
                    self._gate_reason = f"Geçiş süresi: {remain:.1f} sn sonra kilitlenecek"
                elif not source_ok:
                    self._gate_reason = "Kamera bağlantısı yok — kapı kilitli"
                elif not person_present:
                    self._gate_reason = "Kapı kilitli — personel bekleniyor"
                elif missing:
                    self._gate_reason = "EKSİK: " + ", ".join(names_tr[m] for m in missing)
                else:
                    self._gate_reason = "İhlal var — kapı kilitli"

        if target_open and not self._gate_open:
            self.session_stats["gate_openings"] += 1
            self.stream.trigger_chirp()
        self._gate_open = target_open
        self.stream.set_gate_angle(self.gate_open_angle if target_open else self.gate_closed_angle)

    def get_gate_payload(self) -> Dict:
        return {
            "mode": self.gate_mode,
            "open": self._gate_open,
            "angle": self.gate_open_angle if self._gate_open else self.gate_closed_angle,
            "open_angle": self.gate_open_angle,
            "confirm_sec": self.gate_confirm_sec,
            "hold_sec": self.gate_hold_sec,
            "missing": self._gate_missing,
            "reason": self._gate_reason,
            "progress": round(self._gate_progress, 2),
            "required": [k for k in ("hardhat", "vest", "mask") if self.vision.enforced_rules.get(k, False)],
        }

    def start(self):
        self.stream.start()
        self._running = True
        self._worker = threading.Thread(target=self._loop, name="SafeTechAIWorker", daemon=True)
        self._worker.start()

    def stop(self):
        self._running = False
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.stream.stop()

    def _build_waiting_placeholder(self, msg: str) -> bytes:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (18, 18, 22)
        cv2.putText(img, "SAFETECH EDGE OS // DENEYAP KART", (95, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 210, 255), 2)
        cv2.putText(img, msg[:56], (85, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 180, 195), 1)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf.tobytes() if ok else b""

    def _loop(self):
        last_fid = -1
        ai_count = 0
        t_win = time.perf_counter()

        while self._running:
            frame, fid, tel = self.stream.get_latest()
            if frame is None or fid == last_fid:
                if self._latest_jpeg is None:
                    ph = self._build_waiting_placeholder(tel.last_error or "Kamera akisi baslatiliyor...")
                    with self._lock:
                        self._latest_jpeg = ph
                        self._latest_jpeg_seq += 1
                time.sleep(0.012)
                continue

            last_fid = fid
            if tel.active_source == "waiting":
                res = VisionResult(status="IDLE", headline_tr="DENEYAP KART USB BAGLANTISI BEKLENIYOR...")
                rendered = frame
            else:
                res, rendered = self.vision.analyze(frame)

            now = time.time()

            # 0) D13 Kapi karari (tum secili ekipman tamamsa 90 derece, degilse 0 derece)
            self._evaluate_gate(res, tel.active_source, now)

            # 1) Ihlal turune gore ses cal (Test onizlemesi aktif degilse)
            if now >= self._preview_until:
                if tel.active_source == "waiting":
                    self._dispatch_violation_sound(None)
                else:
                    self._dispatch_violation_sound(res.primary_violation, loop=True)

            # 2) Olay Bazli KKD Ihlal Sayaclari & Istege Bagli Otomatik Goruntu Kaydi
            if tel.active_source != "waiting":
                new_violation_triggered = False
                for key, stat_field in (
                    ("hardhat", "hardhat_violations"),
                    ("vest", "vest_violations"),
                    ("mask", "mask_violations"),
                ):
                    is_now = key in res.active_violations
                    was_before = self._prev_violating[key]
                    if is_now and not was_before and (now - self._last_count_ts[key]) > 2.5:
                        self.session_stats[stat_field] += 1
                        self.session_stats["total_violations"] += 1
                        self._last_count_ts[key] = now
                        new_violation_triggered = True
                    self._prev_violating[key] = is_now

                # YALNIZCA kullanici Oto-Kayit'i actiysa ve yeni bir ihlal basladiysa fotograf kaydet!
                if self.auto_record_enabled:
                    if new_violation_triggered and (now - self._last_auto_snap_ts) > 10.0:
                        self._last_auto_snap_ts = now
                        self.record_incident(rendered, "violation", res.headline_tr, res.compliance_score)
                    if tel.shock_alert and (now - self._last_shock_snap_ts) > 10.0:
                        self._last_shock_snap_ts = now
                        self.session_stats["shock_events"] += 1
                        self.record_incident(rendered, "shock", f"SARSINTI UYARISI ({tel.vibration_g:.2f}g)", res.compliance_score)

            ok, jpg_buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            if ok:
                with self._lock:
                    self._latest_raw = frame
                    self._latest_rendered = rendered
                    self._latest_jpeg = jpg_buf.tobytes()
                    self._latest_jpeg_seq += 1
                    self._latest_vision = res

            ai_count += 1
            dt = time.perf_counter() - t_win
            if dt >= 0.7:
                self._ai_fps = ai_count / dt
                ai_count = 0
                t_win = time.perf_counter()

    def get_jpeg_with_seq(self) -> Tuple[bytes, int]:
        with self._lock:
            return (self._latest_jpeg or b""), self._latest_jpeg_seq

    def get_sounds_summary(self) -> Dict:
        out = {}
        for k, v in self.violation_sounds.items():
            pid = v["profile_id"]
            if pid == "custom" and v["custom_notes"]:
                notes = v["custom_notes"][:100]
            else:
                notes = INDUSTRIAL_SOUND_PROFILES.get(pid, {}).get("notes", [])
            out[k] = {
                "profile_id": pid,
                "custom_name": v["custom_name"],
                "custom_audio_url": v["custom_audio_url"],
                "has_custom": bool(v["custom_notes"]),
                "notes": notes,
            }
        return out

    def get_state_payload(self) -> Dict:
        _, _, tel = self.stream.get_latest()
        with self._lock:
            vis = self._latest_vision.to_dict()
            inc = list(self.incidents[:16])
            stats = dict(self.session_stats)
        return {
            "board": tel.to_dict(),
            "camera_settings": self.stream.camera_settings,
            "vision": vis,
            "ai_fps": round(self._ai_fps, 1),
            "config": self.vision.get_config(),
            "auto_record_enabled": self.auto_record_enabled,
            "active_dc_buzzer": self.active_dc_buzzer,
            "active_alarm_target": self._active_alarm_target,
            "violation_sounds": self.get_sounds_summary(),
            "gate": self.get_gate_payload(),
            "session_stats": stats,
            "incidents": inc,
        }


orchestrator = SafeTechOrchestrator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    orchestrator.start()
    yield
    orchestrator.stop()


app = FastAPI(title="SafeTech Edge OS v3.0 - Deneyap ISG AI Center", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")
app.mount("/snapshots", StaticFiles(directory=SNAPSHOTS_DIR), name="snapshots")


@app.get("/api/status")
def api_status():
    data = orchestrator.get_state_payload()
    data["ports"] = list_available_ports()
    data["sound_profiles"] = get_sound_profiles_list()
    return data


@app.post("/api/source")
def api_set_source(req: SourceUpdateReq):
    orchestrator.stream.set_source(req.mode, req.port, req.auto_failover)
    return {"ok": True, "mode": req.mode, "port": orchestrator.stream.preferred_port}


@app.post("/api/reconnect")
def api_reconnect(req: ReconnectReq):
    orchestrator.stream.force_reconnect(req.port)
    return {"ok": True, "port": orchestrator.stream.preferred_port}


@app.post("/api/camera")
def api_camera_cfg(req: CameraConfigReq):
    orchestrator.stream.configure_camera(
        resolution=req.resolution,
        quality=req.quality,
        hmirror=req.hmirror,
        vflip=req.vflip,
        brightness=req.brightness,
        rotation=req.rotation,
    )
    return {"ok": True, "camera_settings": orchestrator.stream.camera_settings}


@app.post("/api/vision/config")
def api_vision_cfg(req: VisionConfigReq):
    payload = {k: v for k, v in req.model_dump().items() if v is not None}
    orchestrator.vision.update_config(payload)
    # Kapatilan bir kural o an caliyorsa derhal sustur
    if orchestrator._active_alarm_target and not orchestrator.vision.enforced_rules.get(orchestrator._active_alarm_target, True):
        orchestrator.silence_all_audio()
    return {"ok": True, "config": orchestrator.vision.get_config()}


@app.post("/api/auto-record")
def api_auto_record(req: AutoRecordReq):
    orchestrator.auto_record_enabled = bool(req.enabled)
    return {"ok": True, "auto_record_enabled": orchestrator.auto_record_enabled}


@app.post("/api/stats/reset")
def api_reset_stats():
    orchestrator.reset_stats()
    return {"ok": True, "session_stats": orchestrator.session_stats}


@app.post("/api/incidents/clear")
def api_clear_incidents():
    orchestrator.clear_incidents()
    return {"ok": True}


# ---------------- AKUSTIK PROFIL & OZEL SES DOSYASI ATAMA ENDPOINTLERI ----------------
@app.get("/api/sound/profiles")
def api_sound_profiles():
    return {
        "profiles": get_sound_profiles_list(),
        "violation_sounds": orchestrator.get_sounds_summary(),
    }


@app.post("/api/sound/assign")
def api_sound_assign(req: SoundAssignReq):
    if req.violation_type not in orchestrator.violation_sounds:
        raise HTTPException(status_code=400, detail="Gecersiz ihlal tipi")
    if req.profile_id != "custom" and req.profile_id not in INDUSTRIAL_SOUND_PROFILES:
        raise HTTPException(status_code=400, detail="Gecersiz ses profili")
    orchestrator.violation_sounds[req.violation_type]["profile_id"] = req.profile_id
    orchestrator.silence_all_audio()  # Eski ses dongude kalmasin; ihlal suruyorsa yenisi hemen baslar
    return {"ok": True, "violation_sounds": orchestrator.get_sounds_summary()}


@app.post("/api/sound/upload")
async def api_sound_upload(
    violation_type: str = Form(...),
    file: UploadFile = File(...),
):
    if violation_type not in orchestrator.violation_sounds:
        raise HTTPException(status_code=400, detail="Gecersiz ihlal tipi")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Dosya bos")
    fname = file.filename or "ozel_ses.wav"
    try:
        _, notes = extract_melody_from_audio_bytes(raw_bytes, filename=fname, max_notes=320)
        ext = os.path.splitext(fname)[1].lower() or ".wav"
        saved_name = f"{violation_type}_custom_{int(time.time())}{ext}"
        saved_path = os.path.join(CUSTOM_SOUNDS_DIR, saved_name)
        with open(saved_path, "wb") as f:
            f.write(raw_bytes)

        slot = orchestrator.violation_sounds[violation_type]
        slot["profile_id"] = "custom"
        slot["custom_name"] = os.path.basename(fname)
        slot["custom_audio_url"] = f"/snapshots/custom_sounds/{saved_name}"
        slot["custom_notes"] = notes
        orchestrator.silence_all_audio()

        preview = orchestrator.test_violation_sound_once(violation_type)
        return {
            "ok": True,
            "violation_type": violation_type,
            "custom_name": slot["custom_name"],
            "note_count": len(notes),
            "preview": preview,
            "violation_sounds": orchestrator.get_sounds_summary(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ses dosyasi islenemedi: {e}")


@app.post("/api/sound/test")
def api_sound_test(req: SoundTestReq):
    preview = orchestrator.test_violation_sound_once(req.violation_type)
    return {"ok": True, "preview": preview}


@app.post("/api/sound/buzzer-hw")
def api_buzzer_hw(req: BuzzerHwReq):
    orchestrator.active_dc_buzzer = bool(req.active_dc)
    orchestrator.stream.set_buzzer_hardware_type(orchestrator.active_dc_buzzer)
    return {"ok": True, "active_dc_buzzer": orchestrator.active_dc_buzzer}


@app.post("/api/sound/stop")
def api_sound_stop():
    orchestrator.silence_all_audio()
    return {"ok": True}


@app.post("/api/sound/mute")
def api_sound_mute():
    orchestrator.silence_all_audio()
    orchestrator.stream.toggle_hardware_mute()
    return {"ok": True}


@app.post("/api/gate/mode")
def api_gate_mode(req: GateModeReq):
    if req.mode not in ("auto", "force_open", "force_closed"):
        raise HTTPException(status_code=400, detail="Gecersiz kapi modu")
    orchestrator.gate_mode = req.mode
    orchestrator._gate_votes = deque()
    if req.mode == "force_closed":
        orchestrator._gate_open = False
        orchestrator.stream.set_gate_angle(orchestrator.gate_closed_angle)
    elif req.mode == "force_open":
        orchestrator._gate_open = True
        orchestrator.stream.set_gate_angle(orchestrator.gate_open_angle)
    return {"ok": True, "gate": orchestrator.get_gate_payload()}


@app.post("/api/gate/config")
def api_gate_config(req: GateConfigReq):
    if req.open_angle is not None:
        orchestrator.gate_open_angle = max(30, min(90, int(req.open_angle)))
    if req.confirm_sec is not None:
        orchestrator.gate_confirm_sec = max(0.3, min(10.0, float(req.confirm_sec)))
    if req.hold_sec is not None:
        orchestrator.gate_hold_sec = max(1.0, min(30.0, float(req.hold_sec)))
    return {"ok": True, "gate": orchestrator.get_gate_payload()}


@app.post("/api/fewshot/sample")
def api_fewshot_sample(req: FewShotReq):
    with orchestrator._lock:
        raw = orchestrator._latest_raw.copy() if orchestrator._latest_raw is not None else None
    if raw is None:
        raise HTTPException(status_code=400, detail="Henuz kameradan goruntu alinmadi")
    counts = orchestrator.vision.fewshot.add_sample(raw, is_safe=(req.label == "safe"))
    orchestrator.stream.trigger_chirp()
    return {"ok": True, "counts": counts}


@app.post("/api/fewshot/clear")
def api_fewshot_clear():
    counts = orchestrator.vision.fewshot.clear()
    return {"ok": True, "counts": counts}


@app.post("/api/snapshot")
def api_snapshot():
    with orchestrator._lock:
        rendered = orchestrator._latest_rendered.copy() if orchestrator._latest_rendered is not None else None
        vis = orchestrator._latest_vision
    if rendered is None:
        raise HTTPException(status_code=400, detail="Kaydedilecek aktif kare yok")
    entry = orchestrator.record_incident(rendered, "manual", f"MANUEL KAYIT — {vis.headline_tr}", vis.compliance_score)
    orchestrator.stream.trigger_chirp()
    return {"ok": True, "incident": entry}


@app.post("/api/test-image")
async def api_test_image(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Gecersiz gorsel dosyasi")
    res, rendered = orchestrator.vision.analyze(img)
    ok, buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""
    return {
        "ok": True,
        "vision": res.to_dict(),
        "annotated_image": f"data:image/jpeg;base64,{b64}",
    }


@app.get("/api/stream.mjpg")
async def api_mjpeg_stream():
    async def frame_generator():
        last_sent_seq = -1
        last_keepalive = 0.0
        while True:
            jpg, seq = orchestrator.get_jpeg_with_seq()
            now = time.perf_counter()
            if jpg and (seq != last_sent_seq or (now - last_keepalive) > 0.35):
                last_sent_seq = seq
                last_keepalive = now
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n" + jpg + b"\r\n"
                )
            await asyncio.sleep(0.025)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Accel-Buffering": "no",
        },
    )


@app.websocket("/ws")
async def ws_telemetry(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = orchestrator.get_state_payload()
            await ws.send_json(payload)
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
