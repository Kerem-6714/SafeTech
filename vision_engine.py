import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

# YOLO11n PPE sinif sozlugu
PPE_CLASSES_TR = {
    0: ("BARET VAR", "safe", "hardhat", (80, 220, 100)),
    1: ("MASKE VAR", "safe", "mask", (220, 200, 40)),
    2: ("BARET YOK!", "danger", "hardhat", (55, 55, 245)),
    3: ("MASKE YOK!", "warning", "mask", (40, 165, 245)),
    4: ("YELEK YOK!", "warning", "vest", (35, 115, 250)),
    5: ("PERSONEL", "person", "person", (245, 155, 55)),
    6: ("GUVENLIK DUBASI", "info", "other", (40, 220, 245)),
    7: ("YELEK VAR", "safe", "vest", (95, 230, 140)),
    8: ("IS MAKINESI", "info", "other", (220, 110, 190)),
    9: ("ARAC", "info", "other", (230, 130, 110)),
}


@dataclass
class DetectionBox:
    cls_id: int
    label: str
    category: str       # "safe" | "danger" | "warning" | "person" | "info"
    ppe_group: str      # "hardhat" | "vest" | "mask" | "person" | "other"
    confidence: float
    bbox: Tuple[int, int, int, int]
    in_roi: bool = True

    def to_dict(self) -> Dict:
        return {
            "cls_id": self.cls_id,
            "label": self.label,
            "category": self.category,
            "ppe_group": self.ppe_group,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "in_roi": self.in_roi,
        }


@dataclass
class VisionResult:
    status: str = "IDLE"  # "SAFE" | "DANGER" | "WARNING" | "IDLE"
    headline_tr: str = "SAHA IZLENIYOR"
    compliance_score: int = 100
    persons_count: int = 0

    # Secilebilir her KKD grubu icin anlik kadraj sayilari
    hardhat_ok: int = 0
    hardhat_missing: int = 0
    vest_ok: int = 0
    vest_missing: int = 0
    mask_ok: int = 0
    mask_missing: int = 0

    # Aktif olan ihlaller (oncelik sirasina gore: ["hardhat", "vest", "mask"])
    active_violations: List[str] = field(default_factory=list)
    primary_violation: Optional[str] = None  # O an ses calinmasi gereken en yuksek oncelikli ihlal

    inference_ms: float = 0.0
    tflite_ms: float = 0.0
    tflite_probs: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    fewshot_active: bool = False
    fewshot_prob_safe: Optional[float] = None
    fewshot_counts: Dict[str, int] = field(default_factory=lambda: {"safe": 0, "danger": 0})
    detections: List[DetectionBox] = field(default_factory=list)
    mean_luma: float = 128.0
    lens_covered: bool = False

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "headline_tr": self.headline_tr,
            "compliance_score": self.compliance_score,
            "persons_count": self.persons_count,
            "hardhat_ok": self.hardhat_ok,
            "hardhat_missing": self.hardhat_missing,
            "vest_ok": self.vest_ok,
            "vest_missing": self.vest_missing,
            "mask_ok": self.mask_ok,
            "mask_missing": self.mask_missing,
            "active_violations": self.active_violations,
            "primary_violation": self.primary_violation,
            "inference_ms": round(self.inference_ms, 1),
            "tflite_ms": round(self.tflite_ms, 2),
            "tflite_probs": [round(x, 4) for x in self.tflite_probs],
            "fewshot_active": self.fewshot_active,
            "fewshot_prob_safe": round(self.fewshot_prob_safe, 3) if self.fewshot_prob_safe is not None else None,
            "fewshot_counts": self.fewshot_counts,
            "detections": [d.to_dict() for d in self.detections],
            "mean_luma": round(self.mean_luma, 1),
            "lens_covered": self.lens_covered,
        }


class FewShotCalibrator:
    def __init__(self, save_path: str):
        self.save_path = save_path
        self.safe_vecs: List[np.ndarray] = []
        self.danger_vecs: List[np.ndarray] = []
        self._load()

    def _load(self):
        if os.path.exists(self.save_path):
            try:
                data = np.load(self.save_path)
                self.safe_vecs = [v for v in data.get("safe", [])]
                self.danger_vecs = [v for v in data.get("danger", [])]
            except Exception:
                pass

    def _save(self):
        try:
            np.savez(
                self.save_path,
                safe=np.array(self.safe_vecs, dtype=np.float32) if self.safe_vecs else np.empty((0, 288), dtype=np.float32),
                danger=np.array(self.danger_vecs, dtype=np.float32) if self.danger_vecs else np.empty((0, 288), dtype=np.float32),
            )
        except Exception:
            pass

    def extract_head_patch(
        self,
        frame_bgr: np.ndarray,
        hint_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w = frame_bgr.shape[:2]
        if hint_box is not None:
            bx1, by1, bx2, by2 = hint_box
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            x1 = max(0, int(bx1 - 0.12 * bw))
            x2 = min(w, int(bx2 + 0.12 * bw))
            y1 = max(0, int(by1 - 0.15 * bh))
            y2 = min(h, int(by1 + min(bh, max(48, int(0.55 * bh)))))
            if (x2 - x1) > 24 and (y2 - y1) > 24:
                return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

        x1, x2 = int(w * 0.22), int(w * 0.78)
        y1, y2 = int(h * 0.06), int(h * 0.74)
        return frame_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    def embed(
        self,
        frame_bgr: np.ndarray,
        hint_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        patch, box = self.extract_head_patch(frame_bgr, hint_box=hint_box)
        patch64 = cv2.resize(patch, (64, 64))
        hsv = cv2.cvtColor(patch64, cv2.COLOR_BGR2HSV)
        top_half = hsv[:34, :, :]
        bot_half = hsv[30:, :, :]

        h_top = cv2.calcHist([top_half], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
        v_top = cv2.calcHist([top_half], [2], None, [16], [0, 256]).flatten()
        h_bot = cv2.calcHist([bot_half], [0, 1], None, [10, 6], [0, 180, 0, 256]).flatten()

        gray = cv2.cvtColor(patch64, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.resize(np.hypot(gx, gy), (10, 12)).flatten()

        vec = np.concatenate([
            h_top / (np.sum(h_top) + 1e-6),
            v_top / (np.sum(v_top) + 1e-6),
            h_bot / (np.sum(h_bot) + 1e-6),
            mag[:116] / (np.linalg.norm(mag[:116]) + 1e-6),
        ]).astype(np.float32)
        vec /= (np.linalg.norm(vec) + 1e-6)
        return vec, box

    def add_sample(self, frame_bgr: np.ndarray, is_safe: bool) -> Dict[str, int]:
        vec, _ = self.embed(frame_bgr)
        if is_safe:
            self.safe_vecs.append(vec)
        else:
            self.danger_vecs.append(vec)
        self._save()
        return self.counts()

    def clear(self) -> Dict[str, int]:
        self.safe_vecs.clear()
        self.danger_vecs.clear()
        if os.path.exists(self.save_path):
            try:
                os.remove(self.save_path)
            except Exception:
                pass
        return self.counts()

    def counts(self) -> Dict[str, int]:
        return {"safe": len(self.safe_vecs), "danger": len(self.danger_vecs)}

    def is_ready(self) -> bool:
        return len(self.safe_vecs) >= 1 and len(self.danger_vecs) >= 1

    def predict(self, frame_bgr: np.ndarray) -> Tuple[float, Tuple[int, int, int, int]]:
        vec, box = self.embed(frame_bgr)
        s_mat = np.stack(self.safe_vecs, axis=0)
        d_mat = np.stack(self.danger_vecs, axis=0)
        s_score = float(np.mean(np.sort(s_mat @ vec)[-3:]))
        d_score = float(np.mean(np.sort(d_mat @ vec)[-3:]))
        es = np.exp((s_score - max(s_score, d_score)) * 14.0)
        ed = np.exp((d_score - max(s_score, d_score)) * 14.0)
        return float(es / (es + ed + 1e-8)), box


class SafeTechVisionEngine:
    """
    Secilebilir KKD Kural Matrisi (Baret / Yelek / Maske) ile calisan yerel goruntu isleme ve AI motoru.
    Yalnizca kullanicinin aktif ettigi ihlal turleri denetlenir, sayilir ve kendi ozel sesini tetikler.
    """

    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self._lock = threading.Lock()

        self.ai_mode = "safetech_pro"
        self.visual_filter = "normal"
        self.auto_clahe = True
        self.conf_threshold = 0.36
        self.roi_norm = [0.04, 0.04, 0.96, 0.96]
        self.roi_enabled = False

        # Kullanicinin sectigi zorunlu KKD kurallari
        self.enforced_rules: Dict[str, bool] = {
            "hardhat": True,   # Baret kontrolu
            "vest": True,      # Ikaz yelegi kontrolu
            "mask": True,      # Maske kontrolu
        }

        # Titreme onleyici ardisik kare sayaclari (her ihlal turu icin ayri)
        self._streaks: Dict[str, int] = {"hardhat": 0, "vest": 0, "mask": 0}

        self.tflite_path = os.path.join(models_dir, "baret_model.tflite")
        self.tflite_interp: Optional[Interpreter] = None
        self._init_tflite()

        self.onnx_path = os.path.join(models_dir, "yolo11n_ppe.onnx")
        self.ort_sess: Optional[ort.InferenceSession] = None
        self._init_onnx()

        self.fewshot = FewShotCalibrator(os.path.join(models_dir, "live_custom_samples.npz"))
        self._clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))

    def _init_tflite(self):
        if os.path.exists(self.tflite_path):
            self.tflite_interp = Interpreter(model_path=self.tflite_path, num_threads=2)
            self.tflite_interp.allocate_tensors()
            self._tf_in = self.tflite_interp.get_input_details()[0]
            self._tf_out = self.tflite_interp.get_output_details()[0]

    def _init_onnx(self):
        if os.path.exists(self.onnx_path):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(2, min(6, (os.cpu_count() or 4) // 2))
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_sess = ort.InferenceSession(
                self.onnx_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._ort_in_name = self.ort_sess.get_inputs()[0].name

    def update_config(self, cfg: Dict):
        with self._lock:
            if "ai_mode" in cfg and cfg["ai_mode"] in ("safetech_pro", "repo_tflite", "fewshot_only"):
                self.ai_mode = cfg["ai_mode"]
            if "visual_filter" in cfg and cfg["visual_filter"] in ("normal", "night_clahe", "thermal", "blueprint"):
                self.visual_filter = cfg["visual_filter"]
            if "auto_clahe" in cfg:
                self.auto_clahe = bool(cfg["auto_clahe"])
            if "conf_threshold" in cfg:
                self.conf_threshold = max(0.15, min(0.90, float(cfg["conf_threshold"])))
            if "roi_enabled" in cfg:
                self.roi_enabled = bool(cfg["roi_enabled"])
            if "roi_norm" in cfg and isinstance(cfg["roi_norm"], list) and len(cfg["roi_norm"]) == 4:
                vals = [max(0.0, min(1.0, float(v))) for v in cfg["roi_norm"]]
                if vals[2] - vals[0] > 0.1 and vals[3] - vals[1] > 0.1:
                    self.roi_norm = vals
            if "enforced_rules" in cfg and isinstance(cfg["enforced_rules"], dict):
                for k in ("hardhat", "vest", "mask"):
                    if k in cfg["enforced_rules"]:
                        self.enforced_rules[k] = bool(cfg["enforced_rules"][k])
                        if not self.enforced_rules[k]:
                            self._streaks[k] = 0

    def get_config(self) -> Dict:
        return {
            "ai_mode": self.ai_mode,
            "visual_filter": self.visual_filter,
            "auto_clahe": self.auto_clahe,
            "conf_threshold": self.conf_threshold,
            "roi_enabled": self.roi_enabled,
            "roi_norm": self.roi_norm,
            "enforced_rules": dict(self.enforced_rules),
            "fewshot_counts": self.fewshot.counts(),
        }

    def preprocess_lighting(self, frame_bgr: np.ndarray) -> np.ndarray:
        if not self.auto_clahe:
            return frame_bgr
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        if float(np.mean(l_ch)) < 135.0:
            l_ch = self._clahe.apply(l_ch)
            return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return frame_bgr

    def _run_tflite(self, frame_bgr: np.ndarray) -> Tuple[List[float], float]:
        if self.tflite_interp is None:
            return [0.0, 0.0, 0.0], 0.0
        t0 = time.perf_counter()
        _, th, tw, _ = self._tf_in["shape"]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (int(tw), int(th)))
        inp_tensor = np.expand_dims(resized.astype(np.float32), axis=0)
        self.tflite_interp.set_tensor(self._tf_in["index"], inp_tensor)
        self.tflite_interp.invoke()
        probs = self.tflite_interp.get_tensor(self._tf_out["index"])[0].tolist()
        return [float(p) for p in probs], (time.perf_counter() - t0) * 1000.0

    def _run_yolo_onnx(
        self,
        frame_bgr: np.ndarray,
        conf_thres: float,
        rules: Dict[str, bool],
    ) -> Tuple[List[DetectionBox], float]:
        if self.ort_sess is None:
            return [], 0.0
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        scale = min(640.0 / w, 640.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dw, dh = (640 - nw) // 2, (640 - nh) // 2

        resized = cv2.resize(frame_bgr, (nw, nh))
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        pred = self.ort_sess.run(None, {self._ort_in_name: blob})[0][0].T
        scores_all = pred[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        max_scores = scores_all[np.arange(scores_all.shape[0]), cls_ids]

        mask = max_scores >= conf_thres
        if not np.any(mask):
            return [], (time.perf_counter() - t0) * 1000.0

        boxes_xywh = pred[mask, :4]
        scores = max_scores[mask]
        cids = cls_ids[mask]

        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = np.clip((cx - bw * 0.5 - dw) / scale, 0, w - 1)
        y1 = np.clip((cy - bh * 0.5 - dh) / scale, 0, h - 1)
        x2 = np.clip((cx + bw * 0.5 - dw) / scale, 0, w - 1)
        y2 = np.clip((cy + bh * 0.5 - dh) / scale, 0, h - 1)

        nms_boxes = np.stack([x1, y1, np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thres, 0.45)

        rx1, ry1, rx2, ry2 = (
            int(self.roi_norm[0] * w),
            int(self.roi_norm[1] * h),
            int(self.roi_norm[2] * w),
            int(self.roi_norm[3] * h),
        )

        detections: List[DetectionBox] = []
        if len(indices) > 0:
            flat_idx = indices.flatten() if hasattr(indices, "flatten") else [int(i) for i in indices]
            for idx in flat_idx:
                cid = int(cids[idx])
                label, category, ppe_group, _ = PPE_CLASSES_TR.get(
                    cid, (f"SINIF-{cid}", "info", "other", (200, 200, 200))
                )
                # Kullanicinin kapattigi kurala ait ihlal kutularini eliyoruz ki gereksiz uyari cikmasin!
                if ppe_group in ("hardhat", "vest", "mask") and not rules.get(ppe_group, True):
                    if cid in (2, 3, 4):
                        continue

                bx1, by1, bx2, by2 = int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])
                bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2
                in_roi = True
                if self.roi_enabled:
                    in_roi = (rx1 <= bcx <= rx2) and (ry1 <= bcy <= ry2)

                # Aktif secili ihlalleri net kirmizi/turuncu tehlike kategorisinde isaretle
                if cid in (2, 3, 4) and rules.get(ppe_group, True):
                    category = "danger" if cid == 2 else "warning"

                detections.append(
                    DetectionBox(
                        cls_id=cid,
                        label=label,
                        category=category,
                        ppe_group=ppe_group,
                        confidence=float(scores[idx]),
                        bbox=(bx1, by1, bx2, by2),
                        in_roi=in_roi,
                    )
                )

        return detections, (time.perf_counter() - t0) * 1000.0

    def apply_visual_filter(self, frame_bgr: np.ndarray) -> np.ndarray:
        mode = self.visual_filter
        if mode == "normal":
            return frame_bgr
        if mode == "night_clahe":
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            enh = self._clahe.apply(gray)
            nv = np.zeros_like(frame_bgr)
            nv[:, :, 1] = enh
            nv[:, :, 0] = (enh * 0.32).astype(np.uint8)
            nv[:, :, 2] = (enh * 0.18).astype(np.uint8)
            return nv
        if mode == "thermal":
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            return cv2.applyColorMap(self._clahe.apply(gray), cv2.COLORMAP_INFERNO)
        if mode == "blueprint":
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 55, 135)
            bp = (frame_bgr * 0.25).astype(np.uint8)
            bp[:, :, 0] = np.clip(bp[:, :, 0].astype(np.int32) + 45, 0, 255).astype(np.uint8)
            bp[edges > 0] = (255, 225, 60)
            return bp
        return frame_bgr

    def render_overlay(self, frame_bgr: np.ndarray, res: VisionResult) -> np.ndarray:
        out = self.apply_visual_filter(frame_bgr.copy())
        h, w = out.shape[:2]

        if self.roi_enabled:
            rx1, ry1 = int(self.roi_norm[0] * w), int(self.roi_norm[1] * h)
            rx2, ry2 = int(self.roi_norm[2] * w), int(self.roi_norm[3] * h)
            roi_color = (50, 60, 250) if res.status == "DANGER" else (240, 200, 40)
            cv2.rectangle(out, (rx1, ry1), (rx2, ry2), roi_color, 2)
            cv2.putText(
                out,
                "AKTIF DENETIM BOLGESI (ROI)",
                (rx1 + 8, max(20, ry1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                roi_color,
                1,
                cv2.LINE_AA,
            )

        for det in res.detections:
            x1, y1, x2, y2 = det.bbox
            _, _, _, color = PPE_CLASSES_TR.get(det.cls_id, ("", "info", "other", (200, 200, 200)))
            if det.cls_id == 2:
                color = (50, 50, 250)     # Baret Yok -> Kirmizi
            elif det.cls_id == 4:
                color = (30, 130, 255)    # Yelek Yok -> Turuncu
            elif det.cls_id == 3:
                color = (30, 195, 250)    # Maske Yok -> Kehribar
            elif det.category == "safe":
                color = (95, 225, 100)
            if not det.in_roi:
                color = (140, 140, 140)

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
            clen = max(8, min(20, (x2 - x1) // 4, (y2 - y1) // 4))
            for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                cv2.line(out, (cx, cy), (cx + dx * clen, cy), color, 3)
                cv2.line(out, (cx, cy), (cx, cy + dy * clen), color, 3)

            tag = f"{det.label} %{int(det.confidence * 100)}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty1 = max(0, y1 - th - 10)
            cv2.rectangle(out, (x1, ty1), (min(w - 1, x1 + tw + 12), ty1 + th + 8), color, -1)
            cv2.putText(out, tag, (x1 + 6, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 18), 1, cv2.LINE_AA)

        if res.status == "DANGER":
            cv2.rectangle(out, (2, 2), (w - 3, h - 3), (45, 45, 250), 4)
        elif res.status == "WARNING":
            cv2.rectangle(out, (2, 2), (w - 3, h - 3), (35, 165, 250), 3)

        return out

    def analyze(self, frame_bgr: np.ndarray) -> Tuple[VisionResult, np.ndarray]:
        with self._lock:
            ai_mode = self.ai_mode
            conf_thres = self.conf_threshold
            rules = dict(self.enforced_rules)

        raw_luma = float(np.mean(frame_bgr))
        enhanced = self.preprocess_lighting(frame_bgr)
        res = VisionResult()
        res.mean_luma = raw_luma
        res.lens_covered = raw_luma < 14.5
        res.fewshot_counts = self.fewshot.counts()
        res.fewshot_active = self.fewshot.is_ready()

        tf_probs, tf_ms = self._run_tflite(enhanced)
        res.tflite_probs = tf_probs
        res.tflite_ms = tf_ms
        tf_max = max(tf_probs) if tf_probs else 0.0

        fs_box = None
        if res.fewshot_active:
            prob_safe, fs_box = self.fewshot.predict(enhanced)
            res.fewshot_prob_safe = prob_safe

        if ai_mode == "repo_tflite":
            res.inference_ms = tf_ms
            if tf_max >= conf_thres:
                res.status = "SAFE"
                res.hardhat_ok = 1
                res.headline_tr = f"REPO TFLITE: BARET DOGRULANDI (%{int(tf_max * 100)})"
                res.compliance_score = 100
            else:
                res.status = "DANGER"
                if rules.get("hardhat", True):
                    res.hardhat_missing = 1
                    res.active_violations = ["hardhat"]
                    res.primary_violation = "hardhat"
                    res.compliance_score = 0
                    res.headline_tr = f"REPO TFLITE: BARET IHLALI (%{int(tf_max * 100)})"

        elif ai_mode == "fewshot_only":
            t0 = time.perf_counter()
            if not res.fewshot_active:
                res.status = "IDLE"
                res.headline_tr = "KALIBRASYON ICIN BARETLI & BARETSIZ ORNEK EKLEYIN"
            else:
                p_safe = res.fewshot_prob_safe or 0.5
                is_safe = p_safe >= 0.52
                conf = p_safe if is_safe else (1.0 - p_safe)
                res.detections.append(
                    DetectionBox(
                        cls_id=0 if is_safe else 2,
                        label="BARET VAR (OZEL)" if is_safe else "BARET YOK! (OZEL)",
                        category="safe" if is_safe else "danger",
                        ppe_group="hardhat",
                        confidence=conf,
                        bbox=fs_box,
                        in_roi=True,
                    )
                )
                res.persons_count = 1
                if is_safe:
                    res.status = "SAFE"
                    res.hardhat_ok = 1
                    res.compliance_score = 100
                    res.headline_tr = f"OZEL MODEL: BARET TAKILI (%{int(conf * 100)})"
                elif rules.get("hardhat", True):
                    res.status = "DANGER"
                    res.hardhat_missing = 1
                    res.active_violations = ["hardhat"]
                    res.primary_violation = "hardhat"
                    res.compliance_score = 0
                    res.headline_tr = f"OZEL MODEL: BARET IHLALI! (%{int(conf * 100)})"
            res.inference_ms = (time.perf_counter() - t0) * 1000.0 + tf_ms

        else:
            dets, yolo_ms = self._run_yolo_onnx(enhanced, conf_thres, rules)
            res.detections = dets
            res.inference_ms = yolo_ms

            active = [d for d in dets if d.in_roi]
            res.persons_count = sum(1 for d in active if d.cls_id == 5)
            res.hardhat_ok = sum(1 for d in active if d.cls_id == 0)
            res.hardhat_missing = sum(1 for d in active if d.cls_id == 2) if rules["hardhat"] else 0
            res.vest_ok = sum(1 for d in active if d.cls_id == 7)
            res.vest_missing = sum(1 for d in active if d.cls_id == 4) if rules["vest"] else 0
            res.mask_ok = sum(1 for d in active if d.cls_id == 1)
            res.mask_missing = sum(1 for d in active if d.cls_id == 3) if rules["mask"] else 0

            # Few-Shot kalibrasyon destegi (Baret denetimi aktifse ve YOLO kafa bulamadiysa)
            if rules["hardhat"] and res.hardhat_ok == 0 and res.hardhat_missing == 0 and res.fewshot_active and fs_box is not None:
                p_safe = res.fewshot_prob_safe or 0.5
                if p_safe >= 0.68:
                    res.hardhat_ok = 1
                    res.detections.append(DetectionBox(0, "BARET VAR (KALIBRE)", "safe", "hardhat", p_safe, fs_box, True))
                elif p_safe <= 0.32:
                    res.hardhat_missing = 1
                    res.detections.append(DetectionBox(2, "BARET YOK! (KALIBRE)", "danger", "hardhat", 1.0 - p_safe, fs_box, True))

            # Her aktif kural icin titreme onleyici (streak) guncellemesi
            raw_missing = {
                "hardhat": res.hardhat_missing > 0,
                "vest": res.vest_missing > 0,
                "mask": res.mask_missing > 0,
            }
            confirmed_violations: List[str] = []
            for key in ("hardhat", "vest", "mask"):
                if not rules.get(key, True):
                    self._streaks[key] = 0
                    continue
                if raw_missing[key]:
                    self._streaks[key] = min(8, self._streaks[key] + 2)
                else:
                    self._streaks[key] = max(0, self._streaks[key] - 1)
                if self._streaks[key] >= 2:
                    confirmed_violations.append(key)

            res.active_violations = confirmed_violations
            res.primary_violation = confirmed_violations[0] if confirmed_violations else None

            # Adil Uyumluluk Skoru (Yalnizca secili aktif KKD kurallarina gore!)
            checked_items = 0
            compliant_items = 0
            if rules["hardhat"] and (res.hardhat_ok + res.hardhat_missing) > 0:
                checked_items += res.hardhat_ok + res.hardhat_missing
                compliant_items += res.hardhat_ok
            if rules["vest"] and (res.vest_ok + res.vest_missing) > 0:
                checked_items += res.vest_ok + res.vest_missing
                compliant_items += res.vest_ok
            if rules["mask"] and (res.mask_ok + res.mask_missing) > 0:
                checked_items += res.mask_ok + res.mask_missing
                compliant_items += res.mask_ok

            if checked_items > 0:
                res.compliance_score = int(round((compliant_items / checked_items) * 100))
            else:
                res.compliance_score = 100

            # Baslik ve Durum Belirleme
            names_map = {"hardhat": "BARET", "vest": "İKAZ YELEĞİ", "mask": "MASKE"}
            if confirmed_violations:
                missing_labels = " + ".join(names_map[v] for v in confirmed_violations)
                res.status = "DANGER" if "hardhat" in confirmed_violations else "WARNING"
                res.headline_tr = f"İHLAL TESPİTİ: {missing_labels} EKSİK!"
            elif (res.hardhat_ok + res.vest_ok + res.mask_ok) > 0 and (
                unseen := [names_map[k] for k in names_map if rules[k] and getattr(res, f"{k}_ok") == 0]
            ):
                res.status = "IDLE"
                res.headline_tr = f"HENÜZ GÖRÜLMEDİ: {' + '.join(unseen)}"
            elif (res.hardhat_ok + res.vest_ok + res.mask_ok) > 0:
                res.status = "SAFE"
                res.headline_tr = "TÜM SEÇİLİ KKD KURALLARINA UYGUN — ALAN GÜVENLİ"
            elif res.persons_count > 0:
                res.status = "IDLE"
                res.headline_tr = f"SAHADA {res.persons_count} PERSONEL İZLENİYOR — AKTİF İHLAL YOK"
            else:
                res.status = "IDLE"
                res.headline_tr = "SAHA İZLENİYOR — AKTİF İHLAL YOK"

        rendered = self.render_overlay(enhanced, res)
        return res, rendered
