"""
vision/object_detector.py
Pure ONNX Runtime object detector & IoU+EMA tracker running directly on GPU (DirectML device 0).
Supports COCO (yolov8n 384/640) and Open-Vocab World (yolov8s-worldv2 384), zero PyTorch imports,
mild low-light luminance boost on detector input, and lowered person threshold so people aren't missed.
"""

import ast
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.models import ObjectDetection
from vision.runtime import MODELS_DIR, ROOT_DIR, create_ort_session


def _xyxy_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


class _TrackEntry:
    def __init__(self, tid: int, cls_name: str, bbox: Tuple[int, int, int, int], conf: float, now: float):
        self.track_id = tid
        self.cls_name = cls_name
        self.smooth_box = [float(v) for v in bbox]
        self.conf = conf
        self.hits = 1
        self.last_seen = now


class ObjectDetector:
    """Direct ONNX Runtime YOLOv8 detector with session caching and multi-object tracking."""

    def __init__(self):
        self._sessions: Dict[Tuple[str, bool], dict] = {}
        self._tracks: Dict[int, _TrackEntry] = {}
        self._next_tid = 1
        self._gamma_lut = np.array(
            [min(255, int(((i / 255.0) ** (1.0 / 1.35)) * 255.0)) for i in range(256)],
            dtype=np.uint8,
        )
        self.last_error: str = ""

    def _resolve_model(self, backend: str, det_res: int) -> Tuple[str, int]:
        b = (backend or "coco").lower()
        if b == "world":
            p = ROOT_DIR / "yolov8s-worldv2.onnx"
            if p.exists():
                return str(p), 384
        if int(det_res) >= 640:
            p640 = MODELS_DIR / "yolov8n_640.onnx"
            if p640.exists():
                return str(p640), 640
        p384 = ROOT_DIR / "yolov8n.onnx"
        return str(p384), 384

    def _get_session_bundle(self, backend: str, det_res: int, use_gpu: bool) -> Optional[dict]:
        model_path, actual_sz = self._resolve_model(backend, det_res)
        key = (model_path, bool(use_gpu))
        if key in self._sessions:
            return self._sessions[key]

        try:
            sess = create_ort_session(model_path, use_gpu=use_gpu, intra_threads=2)
            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            in_shape = inp.shape
            if len(in_shape) == 4 and isinstance(in_shape[2], int):
                actual_sz = int(in_shape[2])

            meta = sess.get_modelmeta().custom_metadata_map
            names_raw = meta.get("names", "{}")
            names = ast.literal_eval(names_raw) if names_raw else {}
            bundle = {
                "sess": sess,
                "inp_name": inp.name,
                "out_name": out.name,
                "imgsz": actual_sz,
                "names": names,
                "blob_buf": np.empty((1, 3, actual_sz, actual_sz), dtype=np.float32),
            }
            self._sessions[key] = bundle
            return bundle
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[OBJECT WARN] Failed loading {model_path}: {self.last_error}")
            return None

    def _preprocess(self, frame_bgr: np.ndarray, imgsz: int, blob_buf: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = frame_bgr.shape[:2]
        # Low-light boost strictly on detector input copy if scene is dark
        mean_luma = float(np.mean(frame_bgr[::8, ::8]))
        src = cv2.LUT(frame_bgr, self._gamma_lut) if mean_luma < 65.0 else frame_bgr

        scale = min(imgsz / float(w), imgsz / float(h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_x = (imgsz - nw) // 2
        pad_y = (imgsz - nh) // 2
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        # BGR -> RGB NCHW float32 [0..1]
        rgb = canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        blob_buf[0] = np.transpose(rgb, (2, 0, 1))
        return blob_buf, scale, pad_x, pad_y

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        backend: str = "coco",
        det_res: int = 384,
        conf_threshold: float = 0.38,
        use_gpu: bool = True,
        hand_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[ObjectDetection]:
        if frame_bgr is None:
            return []

        bundle = self._get_session_bundle(backend, det_res, use_gpu)
        if bundle is None:
            return []

        fh, fw = frame_bgr.shape[:2]
        imgsz = bundle["imgsz"]
        blob, scale, pad_x, pad_y = self._preprocess(frame_bgr, imgsz, bundle["blob_buf"])

        try:
            raw_out = bundle["sess"].run([bundle["out_name"]], {bundle["inp_name"]: blob})[0]
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []

        # raw_out shape: (1, 4+C, N)
        preds = raw_out[0].T  # (N, 4+C)
        if preds.shape[0] == 0:
            return []

        boxes_cxcywh = preds[:, :4]
        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        max_scores = scores_mat[np.arange(len(cls_ids)), cls_ids]

        # Allow lower threshold for 'person' so people are never dropped
        person_thresh = min(conf_threshold, 0.28)
        names = bundle["names"]
        person_ids = {k for k, v in names.items() if str(v).lower() == "person"}

        keep_mask = max_scores >= conf_threshold
        if person_ids:
            is_person = np.isin(cls_ids, list(person_ids))
            keep_mask = keep_mask | (is_person & (max_scores >= person_thresh))

        idxs = np.where(keep_mask)[0]
        raw_dets = []
        if len(idxs) > 0:
            sub_boxes = boxes_cxcywh[idxs]
            sub_scores = max_scores[idxs]
            sub_cls = cls_ids[idxs]

            xywh_nms = []
            for cx, cy, bw, bh in sub_boxes:
                x1 = ((cx - 0.5 * bw) - pad_x) / scale
                y1 = ((cy - 0.5 * bh) - pad_y) / scale
                ww = bw / scale
                hh = bh / scale
                xywh_nms.append([int(x1), int(y1), int(ww), int(hh)])

            nms_idx = cv2.dnn.NMSBoxes(xywh_nms, sub_scores.tolist(), 0.0, 0.45)
            if len(nms_idx) > 0:
                for ni in np.array(nms_idx).flatten():
                    rx, ry, rw, rh = xywh_nms[ni]
                    x1 = max(0, min(fw - 1, rx))
                    y1 = max(0, min(fh - 1, ry))
                    x2 = max(0, min(fw, rx + rw))
                    y2 = max(0, min(fh, ry + rh))
                    if x2 - x1 < 14 or y2 - y1 < 14:
                        continue
                    cid = int(sub_cls[ni])
                    cname = str(names.get(cid, f"object_{cid}"))
                    if cname.lower() == "toothbrush":
                        continue
                    conf = float(sub_scores[ni])
                    det_box = (x1, y1, x2, y2)

                    # Reject obvious hand/face false-positive hallucination unless person
                    if cname.lower() != "person":
                        d_area = max(1, (x2 - x1) * (y2 - y1))
                        skip = False
                        for hb in (hand_boxes or []):
                            if _xyxy_iou(det_box, hb) > 0.62:
                                ha = max(1, (hb[2] - hb[0]) * (hb[3] - hb[1]))
                                if 0.65 < (d_area / ha) < 1.45:
                                    skip = True
                                    break
                        if not skip:
                            for fb in (face_boxes or []):
                                if _xyxy_iou(det_box, fb) > 0.65:
                                    fa = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
                                    if 0.60 < (d_area / fa) < 1.45:
                                        skip = True
                                        break
                        if skip:
                            continue

                    raw_dets.append((cname, det_box, conf))

        # Simple persistent IoU tracker + EMA smoothing
        now = time.perf_counter()
        matched_tids = set()
        for cname, dbox, conf in raw_dets:
            best_tid = None
            best_iou = 0.25
            for tid, tr in self._tracks.items():
                if tid in matched_tids or tr.cls_name != cname:
                    continue
                tbox = tuple(int(v) for v in tr.smooth_box)
                iou = _xyxy_iou(dbox, tbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_tid
                self._next_tid += 1
                self._tracks[best_tid] = _TrackEntry(best_tid, cname, dbox, conf, now)
            else:
                tr = self._tracks[best_tid]
                tr.hits += 1
                tr.conf = 0.6 * conf + 0.4 * tr.conf
                tr.last_seen = now
                a = 0.65
                tr.smooth_box = [a * n + (1.0 - a) * o for n, o in zip(dbox, tr.smooth_box)]
            matched_tids.add(best_tid)

        # Evict expired tracks
        stale = [tid for tid, tr in self._tracks.items() if tid not in matched_tids and (now - tr.last_seen) > 0.45]
        for tid in stale:
            del self._tracks[tid]

        out: List[ObjectDetection] = []
        for tid, tr in self._tracks.items():
            req_hits = 1 if tr.cls_name.lower() == "person" else 2
            if tr.hits < req_hits and (now - tr.last_seen) > 0.1:
                continue
            if (now - tr.last_seen) > 0.35:
                continue
            bx = tuple(int(v) for v in tr.smooth_box)
            out.append(ObjectDetection(
                track_id=tid,
                label=tr.cls_name,
                category=tr.cls_name,
                confidence=round(float(tr.conf), 2),
                bbox_px=bx,
                is_custom=False,
                is_unknown=False,
            ))
        return out
