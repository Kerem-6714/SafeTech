"""Kart gerektirmez: python -m tests.test_gate_and_sound"""
from backend.melody_engine import INDUSTRIAL_SOUND_PROFILES
from backend.serial_driver import DeneyapStreamManager
from backend.server import SafeTechOrchestrator
from backend.vision_engine import VisionResult


def full(n=1, **kw):
    return VisionResult(**{**dict(persons_count=n, hardhat_ok=n, vest_ok=n, mask_ok=n), **kw})


class FakeSerial:
    def __init__(self):
        self.out = []

    def write(self, data):
        self.out.append(bytes(data))


o = SafeTechOrchestrator()  # start() cagrilmaz: port acilmaz
angle = lambda: o.stream._desired_gate_angle
step = lambda res, t, src="deneyap": o._evaluate_gate(res, src, t)

# Kapi: baslangic 0, tam ekipman onay suresinden sonra 90, ihlalde aninda 0
assert angle() == 0
step(full(), 100.0); assert angle() == 0
step(full(), 101.3); assert angle() == 90
NO_HAT = full(hardhat_ok=0, hardhat_missing=1, active_violations=["hardhat"])
run = lambda res, t0, sec: [step(res(i) if callable(res) else res, t0 + i * 0.15) for i in range(int(sec / 0.15) + 1)]
run(NO_HAT, 101.4, 0.8); assert angle() == 0

# Eksik ekipman, bos kadraj, kopuk kamera ve donanimsiz ikinci kisi kapiyi acamaz
for bad, src in (
    (full(mask_ok=0), "deneyap"),
    (VisionResult(), "deneyap"),
    (full(), "waiting"),
    (full(persons_count=2), "deneyap"),
):
    for t in (200.0, 202.0, 204.0):
        step(bad, t, src)
        assert angle() == 0, (bad, src)

# Kisi kadrajdan cikinca bekleme suresi dolunca kilitlenir
step(full(), 300.0); step(full(), 301.5); assert angle() == 90
step(VisionResult(), 303.0); assert angle() == 90
step(VisionResult(), 306.0); assert angle() == 0

# Titrek tespit (her 4 karede bir ekipman kaybolur) kapiyi actirir; tek hatali kare acik kapiyi kapatmaz
flicker = lambda i: full(**({0: {"vest_ok": 0}, 1: {"mask_ok": 0}, 2: {"hardhat_ok": 0}}.get(i % 12 // 4, {}) if i % 4 == 0 else {}))
run(flicker, 400.0, 2.5); assert angle() == 90
step(NO_HAT, 402.6); assert angle() == 90
run(NO_HAT, 402.7, 0.6); assert angle() == 0

# Cogunlukla gorulmeyen veya cogunlukla "YOK" denen ekipman acamaz
for bad in (lambda i: full(mask_ok=int(i % 2 == 0)), lambda i: NO_HAT if i % 3 else full()):
    run(bad, 500.0, 5); assert angle() == 0

# Uc ihlalin varsayilan sesi farkli
modes = [INDUSTRIAL_SOUND_PROFILES[v["profile_id"]]["hw_mode"] for v in o.violation_sounds.values()]
assert sorted(modes) == [1, 2, 3]

# Gomulu alarmdan melodiye geciste eski alarm yenilenmez
o.violation_sounds["vest"]["profile_id"] = "synth_hi_lo"
o._dispatch_violation_sound("hardhat"); assert o.stream._desired_buzzer_mode == 3
o._dispatch_violation_sound("vest"); assert o.stream._desired_buzzer_mode == 0

# Onizleme bitince suren alarm yeniden gonderilir
o.test_violation_sound_once("vest"); assert o._active_alarm_target is None

# Webcam modunda da kart kendi protokoluyle surulur (yelek sesi baret alarmina donusmez)
s, ser = DeneyapStreamManager(), FakeSerial()
s.telemetry.protocol = "PC_WEBCAM"
s.set_buzzer_mode(2); s.set_gate_angle(180)
s._sync_buzzer(ser); s._sync_gate(ser)
assert ser.out == [b"B2", b"G\x5a"], ser.out
print("OK")
