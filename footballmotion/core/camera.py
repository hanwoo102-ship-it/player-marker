"""Camera-motion estimation so ground graphics stay glued to the pitch while the
broadcast camera pans / zooms.

H[t] maps pixel coordinates of frame t into the coordinate system of the clip's first
frame (the reference). A point drawn at frame k is shown at frame t at
inv(H[t]) @ H[k] @ p.
"""
import numpy as np
import cv2


def estimate(video, start, end, exclude_boxes=None, progress=None, scale=0.5):
    """exclude_boxes: {frame: [(x0,y0,x1,y1), ...]} regions (players) ignored for matching.

    Frame-to-frame: corner features + pyramidal Lucas-Kanade optical flow (sub-pixel), then a
    RANSAC similarity (pan/zoom/roll) fit; upgraded to a full homography only when it is
    clearly better supported. This is the standard, very stable video-stabilisation approach.
    """
    H = {start: np.eye(3)}
    prev = None
    S = np.diag([scale, scale, 1.0])
    Si = np.linalg.inv(S)
    total = max(1, end - start)
    for i, fr in video.iter_frames(start, end):
        g = cv2.cvtColor(cv2.resize(fr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        h, w = g.shape
        mask = np.full(g.shape, 255, np.uint8)
        mask[: int(0.10 * h)] = 0          # scoreboard / logos
        mask[int(0.86 * h):] = 0           # captions / lower thirds
        for (x0, y0, x1, y1) in (exclude_boxes or {}).get(i, []):
            pad = 8
            mask[max(0, int(y0 * scale) - pad): int(y1 * scale) + pad,
                 max(0, int(x0 * scale) - pad): int(x1 * scale) + pad] = 0
        if prev is not None:
            pg, pmask = prev
            Hi = np.eye(3)
            p0 = cv2.goodFeaturesToTrack(pg, 1500, 0.005, 6, mask=pmask, blockSize=5)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(pg, g, p0, None, winSize=(25, 25), maxLevel=4,
                                                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
                pb, _, _ = cv2.calcOpticalFlowPyrLK(g, pg, p1, None, winSize=(25, 25), maxLevel=4)
                ok = (st[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 0.7)   # forward-backward check
                a, b = p1[ok], p0[ok]          # current -> previous
                if len(a) >= 12:
                    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.0,
                                                         maxIters=4000, confidence=0.999)
                    if A is not None and inl.sum() >= 10:
                        Hs = np.vstack([A, [0, 0, 1]])
                        Hh, inh = cv2.findHomography(a, b, cv2.RANSAC, 1.0)
                        if Hh is not None and inh.sum() > inl.sum() * 1.15 and inh.sum() > 60:
                            Hs = Hh
                        Hi = Si @ Hs @ S        # frame i -> frame i-1 (full resolution)
            H[i] = H[i - 1] @ Hi
        prev = (g, mask)
        if progress and (i - start) % 10 == 0:
            progress((i - start) / total, desc="카메라 움직임 계산 중")
    return H


def transfer(H, pts, from_frame, to_frame):
    """Move points drawn at from_frame to where the same pitch spot appears at to_frame."""
    if H is None or from_frame not in H or to_frame not in H:
        return np.asarray(pts, np.float64)
    M = np.linalg.inv(H[to_frame]) @ H[from_frame]
    p = np.hstack([np.asarray(pts, np.float64), np.ones((len(pts), 1))])
    q = p @ M.T
    return q[:, :2] / q[:, 2:3]
