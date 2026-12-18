"""Player tracking.

Primary: Meta SAM 2.1 video predictor (click a player once, it follows the player's
whole silhouette through the clip, keeps a memory so it can recover after occlusion).
Fallback: OpenCV CSRT box tracker (used only when SAM 2 / its weights are unavailable).
"""
import os
import numpy as np
import cv2
from scipy.signal import savgol_filter

CKPT_DIR = os.path.join(os.path.expanduser("~"), ".footballmotion", "checkpoints")
SAM2_MODELS = {
    # name: (config, checkpoint file)
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
}


# ---------------------------------------------------------------- records
def mask_to_record(mask, scale=1.0):
    """Turn a boolean mask (frame size) into a compact per-frame record."""
    mask = _main_blob(mask)
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    hgt = max(1, y1 - y0)
    top = ys <= y0 + 0.15 * hgt
    bot = ys >= y1 - 0.08 * hgt
    head = (float(np.median(xs[top])), float(y0))
    foot = (float(np.median(xs[bot])), float(y1))
    crop = mask[y0:y1 + 1, x0:x1 + 1]
    return {
        "head": head, "foot": foot,
        "center": (float(xs.mean()), float(ys.mean())),
        "box": (int(x0), int(y0), int(x1), int(y1)),
        "area": int(len(xs)),
        "mask": np.packbits(crop, axis=None), "mask_shape": crop.shape,
        "lost": False,
    }


def _main_blob(mask):
    """Keep the largest blob plus pieces right next to it (e.g. a leg split off by the ball);
    drops stray specks elsewhere on the pitch so head/foot points stay exact."""
    m = mask.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[big, :4]
    pad = max(6, int(0.25 * h))
    keep = np.zeros(n, bool)
    keep[big] = True
    for i in range(1, n):
        xi, yi, wi, hi = st[i, :4]
        if xi < x + w + pad and xi + wi > x - pad and yi < y + h + pad and yi + hi > y - pad:
            keep[i] = True
    return keep[lab]


def record_mask(rec, h, w):
    """Full-size boolean mask from a record (None if the record has no mask)."""
    if rec is None or rec.get("mask") is None:
        return None
    x0, y0, x1, y1 = rec["box"]
    sh = rec["mask_shape"]
    crop = np.unpackbits(rec["mask"], count=sh[0] * sh[1]).reshape(sh).astype(bool)
    m = np.zeros((h, w), bool)
    m[y0:y0 + sh[0], x0:x0 + sh[1]] = crop
    return m


def finalize_track(raw, start, end, frame_h):
    """Fill gaps, flag suspicious frames, add smoothed head/foot positions."""
    frames = list(range(start, end + 1))
    known = [f for f in frames if raw.get(f) is not None]
    out = {}
    if not known:
        return out, frames
    review = []
    for f in frames:
        r = raw.get(f)
        if r is None:
            # interpolate between nearest known frames
            prev = max([k for k in known if k < f], default=None)
            nxt = min([k for k in known if k > f], default=None)
            a = raw[prev] if prev is not None else raw[nxt]
            b = raw[nxt] if nxt is not None else raw[prev]
            t = 0.0 if prev is None or nxt is None else (f - prev) / (nxt - prev)
            lerp = lambda p, q: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
            r = {"head": lerp(a["head"], b["head"]), "foot": lerp(a["foot"], b["foot"]),
                 "center": lerp(a["center"], b["center"]), "box": a["box"], "area": 0,
                 "mask": None, "mask_shape": None, "lost": True}
            review.append(f)
        out[f] = dict(r)
    # jump / area-change checks
    lim = 0.08 * frame_h
    for f in frames[1:]:
        p, c = out[f - 1], out[f]
        d = np.hypot(c["foot"][0] - p["foot"][0], c["foot"][1] - p["foot"][1])
        if d > lim and f not in review:
            review.append(f)
        if p["area"] and c["area"] and (c["area"] > 2.5 * p["area"] or c["area"] < 0.4 * p["area"]) and f not in review:
            review.append(f)
    # smoothing (Savitzky-Golay, keeps quick direction changes better than a moving average)
    n = len(frames)
    if n >= 7:
        win = min(9, n if n % 2 == 1 else n - 1)
        for key in ("head", "foot", "center"):
            arr = np.array([out[f][key] for f in frames], np.float64)
            sm = savgol_filter(arr, win, 2, axis=0)
            for i, f in enumerate(frames):
                out[f][key + "_s"] = (float(sm[i, 0]), float(sm[i, 1]))
    else:
        for f in frames:
            for key in ("head", "foot", "center"):
                out[f][key + "_s"] = out[f][key]
    return out, sorted(review)


# ---------------------------------------------------------------- SAM 2
class SAM2Tracker:
    name = "SAM 2.1"

    def __init__(self, model="auto"):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model == "auto":
            model = "small"
            if self.device == "cuda":
                vram = torch.cuda.get_device_properties(0).total_memory / 1e9
                model = "large" if vram >= 7 else "base_plus"
        for m in [model, "large", "base_plus", "small"]:
            cfg, ck = SAM2_MODELS[m]
            ckpt = os.path.join(CKPT_DIR, ck)
            if os.path.exists(ckpt):
                model = m
                break
        else:
            raise FileNotFoundError("SAM 2 가중치 파일이 없어요. 설치하기.bat을 다시 실행해 주세요.")
        self.model_name = model
        self.predictor = build_sam2_video_predictor(cfg, ckpt, device=self.device)

    def track(self, video, start, end, prompts, progress=None):
        """prompts: {obj_id: [(frame, x, y, label), ...]} with label 1=player, 0=not this.
        Returns {obj_id: {frame: record}}."""
        torch = self.torch
        frames_dir = video.export_jpegs(start, end)
        raw = {oid: {} for oid in prompts}
        try:
            ctx = torch.autocast(self.device, dtype=torch.bfloat16)  # SAM 2 keeps its memory in bfloat16
            with torch.inference_mode(), ctx:
                state = self.predictor.init_state(video_path=frames_dir, offload_video_to_cpu=True,
                                                  offload_state_to_cpu=(end - start) > 600)
                first = end
                for oid, pts in prompts.items():
                    by_frame = {}
                    for (f, x, y, lab) in pts:
                        if start <= f <= end:
                            by_frame.setdefault(f, []).append((x, y, lab))
                    for f, lst in sorted(by_frame.items()):
                        self.predictor.add_new_points_or_box(
                            state, frame_idx=f - start, obj_id=int(oid),
                            points=np.array([[p[0], p[1]] for p in lst], np.float32),
                            labels=np.array([p[2] for p in lst], np.int32))
                        first = min(first, f)
                total = (end - start + 1)
                done = 0
                for reverse in (False, True):
                    if reverse and first == start:
                        break
                    for fidx, obj_ids, logits in self.predictor.propagate_in_video(
                            state, start_frame_idx=first - start, reverse=reverse):
                        for k, oid in enumerate(obj_ids):
                            m = (logits[k, 0] > 0.0).cpu().numpy()
                            raw[oid][fidx + start] = mask_to_record(m)
                        done += 1
                        if progress:
                            progress(min(1.0, done / total), desc=f"SAM 2 추적 중 ({self.model_name})")
                self.predictor.reset_state(state)
        finally:
            video.cleanup(frames_dir)
        return raw


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- fallback
class CSRTTracker:
    name = "OpenCV CSRT (예비)"
    model_name = "csrt"

    def track(self, video, start, end, prompts, progress=None):
        raw = {}
        for oid, pts in prompts.items():
            pos = [p for p in pts if p[3] == 1]
            if not pos:
                continue
            f0, x, y, _ = sorted(pos)[0]
            raw[oid] = {}
            bw, bh = 0.035 * video.h, 0.085 * video.h
            box = (int(x - bw / 2), int(y - 0.15 * bh), int(bw), int(bh))
            tr = cv2.legacy.TrackerCSRT_create() if hasattr(cv2, "legacy") else cv2.TrackerCSRT_create()
            seq = list(video.iter_frames(f0, end))
            tr.init(cv2.cvtColor(seq[0][1], cv2.COLOR_RGB2BGR), box)
            for i, fr in seq:
                ok, b = tr.update(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)) if i > f0 else (True, box)
                if ok:
                    bx, by, bw2, bh2 = [float(v) for v in b]
                    raw[oid][i] = {"head": (bx + bw2 / 2, by), "foot": (bx + bw2 / 2, by + bh2),
                                   "center": (bx + bw2 / 2, by + bh2 / 2),
                                   "box": (int(bx), int(by), int(bx + bw2), int(by + bh2)),
                                   "area": int(bw2 * bh2), "mask": None, "mask_shape": None, "lost": False}
                if progress:
                    progress((i - f0) / max(1, end - f0), desc="추적 중 (CSRT)")
        return raw


def make_tracker(prefer="auto"):
    """Return (tracker, message)."""
    if prefer != "csrt":
        try:
            t = SAM2Tracker()
            return t, f"SAM 2.1 ({t.model_name}, {'GPU' if t.device == 'cuda' else 'CPU'})"
        except Exception as e:  # noqa: BLE001
            return CSRTTracker(), f"SAM 2를 쓸 수 없어 예비 추적기를 써요: {e}"
    return CSRTTracker(), "예비 추적기 (CSRT)"
