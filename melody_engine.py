import io
import math
import re
import struct
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import av
    HAS_PYAV = True
except Exception:
    HAS_PYAV = False


NOTE_BASE_SEMITONES = {
    "c": 0, "c#": 1, "d": 2, "d#": 3, "e": 4, "f": 5,
    "f#": 6, "g": 7, "g#": 8, "a": 9, "a#": 10, "b": 11, "h": 11,
}
NOTE_NAMES_TR = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]


def midi_to_freq(midi_note: int) -> int:
    return int(round(440.0 * (2.0 ** ((midi_note - 69) / 12.0))))


def freq_to_note_name(freq: int) -> str:
    if freq <= 0:
        return "Sus"
    midi = int(round(69 + 12 * math.log2(max(20.0, float(freq)) / 440.0)))
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES_TR[midi % 12]}{octave}"


# ---------------- CIDDI ENDUSTRIYEL ISG AKUSTIK PROFILLERI ----------------
# hw_mode > 0 olanlar dogrudan FreeRTOS gomulu keskin donanim sinyalini kullanir;
# notes icerenler ise ozel sentezlenmis kristal netliginde akustik dizilerdir.
INDUSTRIAL_SOUND_PROFILES: Dict[str, Dict] = {
    "hw_baret_kritik": {
        "name": "Kritik Üçlü Taktik Alarm (Yüksek Öncelik)",
        "hw_mode": 3,
        "notes": [(2349, 85), (0, 45), (2349, 85), (0, 45), (1976, 110), (0, 260)],
    },
    "hw_yelek_ikaz": {
        "name": "Çift Darbeli Saha İkaz Sinyali (Orta Öncelik)",
        "hw_mode": 2,
        "notes": [(1568, 150), (0, 80), (1397, 150), (0, 420)],
    },
    "hw_maske_uyari": {
        "name": "Yumuşak İkili Hijyen / KKD Uyarısı",
        "hw_mode": 1,
        "notes": [(1047, 100), (0, 60), (1319, 110), (0, 650)],
    },
    "synth_hi_lo": {
        "name": "Endüstriyel Hi-Lo Acil İkaz Sireni",
        "hw_mode": 0,
        "notes": [(1976, 190), (1480, 190), (1976, 190), (1480, 190), (0, 240)],
    },
    "synth_rising_triad": {
        "name": "Yükselen KKD Kontrol Sinyali",
        "hw_mode": 0,
        "notes": [(1047, 110), (1319, 110), (1568, 110), (2093, 210), (0, 380)],
    },
    "synth_radar_beacon": {
        "name": "Hızlı Radar İkaz Darbesi",
        "hw_mode": 0,
        "notes": [(2093, 75), (0, 55), (2093, 75), (0, 55), (2093, 75), (0, 55), (2093, 75), (0, 420)],
    },
    "silent": {
        "name": "Sessiz (Yalnızca Görsel Uyarı)",
        "hw_mode": 0,
        "notes": [],
    },
}


def get_sound_profiles_list() -> List[Dict]:
    return [
        {"id": k, "name": v["name"]}
        for k, v in INDUSTRIAL_SOUND_PROFILES.items()
    ]


def parse_rtttl(rtttl_str: str, max_notes: int = 400) -> Tuple[str, List[Tuple[int, int]]]:
    parts = rtttl_str.strip().split(":")
    if len(parts) == 3:
        title, defaults_str, notes_str = parts
    elif len(parts) == 2:
        title, defaults_str, notes_str = "Özel Ton", parts[0], parts[1]
    else:
        title, defaults_str, notes_str = "Özel Ton", "d=4,o=6,b=120", parts[0]

    def_d, def_o, bpm = 4, 6, 120
    for kv in defaults_str.split(","):
        kv = kv.strip().lower()
        if kv.startswith("d="):
            def_d = max(1, int(kv[2:]))
        elif kv.startswith("o="):
            def_o = max(4, min(7, int(kv[2:])))
        elif kv.startswith("b="):
            bpm = max(40, min(360, int(kv[2:])))

    whole_ms = (60000.0 / bpm) * 4.0
    pattern = re.compile(r"^(\d+)?([a-hp]#?)(\.)?(\d+)?(\.)?$", re.IGNORECASE)
    notes: List[Tuple[int, int]] = []
    for raw_token in notes_str.split(","):
        tok = raw_token.strip().lower()
        if not tok:
            continue
        m = pattern.match(tok)
        if not m:
            continue
        dur_div = int(m.group(1)) if m.group(1) else def_d
        pitch_str = m.group(2)
        dotted = bool(m.group(3) or m.group(5))
        octave = int(m.group(4)) if m.group(4) else def_o
        dur_ms = whole_ms / max(1, dur_div)
        if dotted:
            dur_ms *= 1.5
        dur_int = max(45, min(3000, int(round(dur_ms))))
        if pitch_str == "p":
            freq = 0
        else:
            semi = NOTE_BASE_SEMITONES.get(pitch_str, 0)
            midi = (octave + 1) * 12 + semi
            while midi < 67:
                midi += 12
            while midi > 98:
                midi -= 12
            freq = midi_to_freq(midi)
        notes.append((freq, dur_int))
        if len(notes) >= max_notes:
            break
    return title.strip(), notes


def _extract_midi_notes(raw_bytes: bytes, max_notes: int = 400) -> List[Tuple[int, int]]:
    if not raw_bytes.startswith(b"MThd") or len(raw_bytes) < 22:
        return []
    _, hdr_len, _fmt, ntrks, division = struct.unpack(">4sIHHH", raw_bytes[:14])
    ticks_per_beat = max(1, division & 0x7FFF)
    tempo_us = 500000
    pos = 8 + hdr_len
    best_notes: List[Tuple[int, int]] = []

    for _ in range(ntrks):
        if pos + 8 > len(raw_bytes) or raw_bytes[pos:pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw_bytes[pos + 4:pos + 8])[0]
        end = min(len(raw_bytes), pos + 8 + trk_len)
        p = pos + 8
        cur_tick = 0
        running_status = 0
        active_note: Optional[int] = None
        active_start_tick = 0
        trk_events: List[Tuple[int, int, int]] = []

        while p < end:
            delta = 0
            for _ in range(4):
                if p >= end:
                    break
                b = raw_bytes[p]
                p += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            cur_tick += delta
            if p >= end:
                break
            status = raw_bytes[p]
            if status & 0x80:
                p += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            cmd = status & 0xF0
            if cmd in (0x80, 0x90):
                if p + 2 > end:
                    break
                note_num, vel = raw_bytes[p], raw_bytes[p + 1]
                p += 2
                if cmd == 0x90 and vel > 0:
                    if active_note is not None and cur_tick > active_start_tick:
                        trk_events.append((active_start_tick, cur_tick, active_note))
                    active_note = note_num
                    active_start_tick = cur_tick
                elif active_note == note_num and cur_tick > active_start_tick:
                    trk_events.append((active_start_tick, cur_tick, active_note))
                    active_note = None
            elif cmd in (0xA0, 0xB0, 0xE0):
                p += 2
            elif cmd in (0xC0, 0xD0):
                p += 1
            elif status == 0xFF:
                if p + 2 > end:
                    break
                meta_type = raw_bytes[p]
                p += 1
                mlen = 0
                for _ in range(4):
                    if p >= end:
                        break
                    b = raw_bytes[p]
                    p += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                if meta_type == 0x51 and mlen == 3 and p + 3 <= end:
                    tempo_us = (raw_bytes[p] << 16) | (raw_bytes[p + 1] << 8) | raw_bytes[p + 2]
                p += mlen
            elif status in (0xF0, 0xF7):
                slen = 0
                for _ in range(4):
                    if p >= end:
                        break
                    b = raw_bytes[p]
                    p += 1
                    slen = (slen << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                p += slen
            else:
                break

        if len(trk_events) > len(best_notes):
            conv: List[Tuple[int, int]] = []
            prev_end = trk_events[0][0] if trk_events else 0
            for st, en, mnote in trk_events:
                gap_ms = int(((st - prev_end) * tempo_us) / (ticks_per_beat * 1000.0))
                if gap_ms >= 45:
                    conv.append((0, min(1500, gap_ms)))
                dur_ms = max(55, min(2500, int(((en - st) * tempo_us) / (ticks_per_beat * 1000.0))))
                adj = mnote
                while adj < 67:
                    adj += 12
                while adj > 96:
                    adj -= 12
                conv.append((midi_to_freq(adj), dur_ms))
                prev_end = en
                if len(conv) >= max_notes:
                    break
            best_notes = conv
        pos = end

    return best_notes[:max_notes]


def _decode_audio_mono_22k(raw_bytes: bytes, max_seconds: float = 25.0) -> Tuple[np.ndarray, int]:
    sr_target = 22050
    max_samples = int(sr_target * max_seconds)

    if HAS_PYAV:
        container = av.open(io.BytesIO(raw_bytes))
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("Dosyada ses kanali bulunamadi")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr_target)
        chunks: List[np.ndarray] = []
        total = 0
        for frame in container.decode(audio_streams[0]):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                chunks.append(arr)
                total += arr.size
            if total >= max_samples:
                break
        container.close()
        if not chunks:
            raise ValueError("Ses verisi okunamadi")
        return np.concatenate(chunks)[:max_samples], sr_target

    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = min(wf.getnframes(), int(sr * max_seconds))
        data = wf.readframes(nframes)
        if sw == 2:
            arr = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError("Desteklenmeyen WAV bit derinligi")
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        return arr, sr


def extract_melody_from_audio_bytes(
    raw_bytes: bytes,
    filename: str = "ses.mp3",
    max_notes: int = 360,
) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Yuklenen ses dosyasindan (.mp3 / .wav / .ogg / .m4a / .mid) parazitsiz,
    minimum 100ms nota filtreli ve Piezo Buzzer rezonans bandina (680-2200 Hz)
    otomatik odaklanmis net melodi/uyari dizisi cikarir.
    """
    lower = filename.lower()
    if lower.endswith((".rtttl", ".txt")):
        return parse_rtttl(raw_bytes.decode("utf-8", errors="ignore").strip(), max_notes=max_notes)

    if lower.endswith((".mid", ".midi")) or raw_bytes.startswith(b"MThd"):
        mnotes = _extract_midi_notes(raw_bytes, max_notes=max_notes)
        if mnotes:
            return filename, mnotes

    pcm, sr = _decode_audio_mono_22k(raw_bytes, max_seconds=25.0)
    if pcm.size < 1024:
        raise ValueError("Ses dosyasi cok kisa")

    pcm = pcm - float(np.mean(pcm))
    pcm = pcm / (float(np.max(np.abs(pcm))) + 1e-7)

    hop_ms = 35
    hop = int(sr * hop_ms / 1000)
    n_fft = 2048
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    min_bin = int(np.searchsorted(freqs, 160.0))
    max_bin = int(np.searchsorted(freqs, 2200.0))

    raw_floats: List[float] = []
    frame_rms: List[float] = []

    for start in range(0, len(pcm) - n_fft, hop):
        seg = pcm[start:start + n_fft]
        frame_rms.append(float(np.sqrt(np.mean(seg * seg))))

        spec = np.abs(np.fft.rfft(seg * win))
        spec[:min_bin] = 0.0

        hps = spec.copy()
        half = len(spec) // 2
        third = len(spec) // 3
        hps[:half] *= (spec[0:2 * half:2] ** 0.68)
        hps[:third] *= (spec[0:3 * third:3] ** 0.45)

        band = hps[min_bin:max_bin]
        if band.size == 0 or float(np.max(band)) <= 1e-6:
            raw_floats.append(0.0)
            continue

        k = min_bin + int(np.argmax(band))
        if 1 <= k < len(hps) - 1:
            a, b, c = float(hps[k - 1]), float(hps[k]), float(hps[k + 1])
            denom = (a - 2.0 * b + c)
            delta = max(-0.5, min(0.5, 0.5 * (a - c) / denom)) if abs(denom) > 1e-9 else 0.0
            f0 = (k + delta) * (sr / n_fft)
        else:
            f0 = float(freqs[k])

        midi_f = 69.0 + 12.0 * math.log2(max(60.0, f0) / 440.0)
        raw_floats.append(midi_f)

    if not raw_floats:
        raise ValueError("Sesten nota cikarilamadi")

    rms_arr = np.array(frame_rms, dtype=np.float32)
    rms_gate = max(0.03, float(np.percentile(rms_arr, 88)) * 0.16)

    # Vibrato sabitleyici (histerezis ile yarim-ton titremesini onle)
    stabilized: List[int] = []
    prev_midi = 0
    for mf, r in zip(raw_floats, frame_rms):
        if r < rms_gate or mf <= 0.0:
            stabilized.append(0)
            prev_midi = 0
            continue
        cand = int(round(mf))
        if prev_midi > 0 and abs(mf - prev_midi) < 0.68:
            cand = prev_midi
        stabilized.append(cand)
        prev_midi = cand

    # 5-kare medyan filtre (vurmali parazitleri tamamen temizler)
    smoothed: List[int] = []
    for i in range(len(stabilized)):
        w5 = stabilized[max(0, i - 2):min(len(stabilized), i + 3)]
        smoothed.append(int(np.median(w5)))

    # Piezo buzzer'in en net ve yuksek ses verdigi oktava (medyan ~G5-D6, MIDI 79-86) hizala!
    pitched_vals = [m for m in smoothed if m > 0]
    octave_shift = 0
    if pitched_vals:
        med_midi = float(np.median(pitched_vals))
        while med_midi + octave_shift < 76:
            octave_shift += 12
        while med_midi + octave_shift > 88:
            octave_shift -= 12

    # Ardisik ayni notalari birlestir ve <95ms parazit gecisleri temizle
    raw_segments: List[List[int]] = []
    for m in smoothed:
        adj = 0 if m == 0 else max(64, min(98, m + octave_shift))
        if raw_segments and raw_segments[-1][0] == adj and raw_segments[-1][1] < 1400:
            raw_segments[-1][1] += hop_ms
        else:
            raw_segments.append([adj, hop_ms])

    # Cok kisa (<95ms) ses kirintilarini komsu notaya yedir
    cleaned: List[Tuple[int, int]] = []
    for m, dur in raw_segments:
        if m != 0 and dur < 95:
            if cleaned:
                pf, pd = cleaned[-1]
                cleaned[-1] = (pf, pd + dur)
            continue
        if m == 0 and dur < 65:
            continue
        freq = 0 if m == 0 else midi_to_freq(m)
        if cleaned and cleaned[-1][0] == freq and (cleaned[-1][1] + dur) <= 1500:
            cleaned[-1] = (freq, cleaned[-1][1] + dur)
        else:
            cleaned.append((freq, dur))

    while cleaned and cleaned[0][0] == 0:
        cleaned.pop(0)
    while cleaned and cleaned[-1][0] == 0:
        cleaned.pop()

    if not cleaned:
        raise ValueError("Ses dosyasinda net bir ton dizisi bulunamadi")

    return filename, cleaned[:max_notes]


def build_deneyap_melody_packet(notes: List[Tuple[int, int]], loop: bool = False) -> bytes:
    trimmed = notes[:512]
    out = bytearray(struct.pack("<cHB", b"N", len(trimmed), 1 if loop else 0))
    for freq, dur in trimmed:
        f = max(0, min(5000, int(freq)))
        d = max(25, min(4000, int(dur)))
        out.extend(struct.pack("<HH", f, d))
    return bytes(out)
