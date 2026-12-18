"""Video reading helpers."""
import os
import shutil
import tempfile
import cv2
import numpy as np


class Video:
    def __init__(self, path):
        self.path = path
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("영상을 열 수 없어요. mp4 또는 mov 파일인지 확인해 주세요.")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self._cache = {}

    def frame(self, idx):
        """RGB uint8 frame (small LRU cache)."""
        idx = int(max(0, min(self.n - 1, idx)))
        if idx in self._cache:
            return self._cache[idx].copy()
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            fr = np.zeros((self.h, self.w, 3), np.uint8)
        else:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if len(self._cache) > 32:
            self._cache.pop(next(iter(self._cache)))
        self._cache[idx] = fr
        return fr.copy()

    def iter_frames(self, start, end):
        """Yield (index, RGB frame) for start..end inclusive."""
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for i in range(start, end + 1):
            ok, fr = cap.read()
            if not ok:
                break
            yield i, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        cap.release()

    def export_jpegs(self, start, end, quality=95):
        """Write the clip as a JPEG folder (the format SAM 2's video predictor reads)."""
        d = tempfile.mkdtemp(prefix="fm_frames_")
        for i, fr in self.iter_frames(start, end):
            cv2.imwrite(os.path.join(d, f"{i - start:05d}.jpg"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, quality])
        return d

    @staticmethod
    def cleanup(d):
        shutil.rmtree(d, ignore_errors=True)
