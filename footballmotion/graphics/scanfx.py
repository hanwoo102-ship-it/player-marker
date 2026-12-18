"""Scan-fan motion graphic (white fan whose light pulses spread outward, then retracts).

Timing was measured frame by frame (29.97 fps) and is stored as key tables below.
Everything here is drawn procedurally; no external images are used.
"""
import numpy as np

SRC_FPS = 29.97
N_SRC = 49  # length of the effect in source frames (~1.6 s)


def _table(keys, n=N_SRC):
    ks = sorted(keys)
    out = []
    for f in range(n):
        if f <= ks[0]:
            out.append(keys[ks[0]]); continue
        if f >= ks[-1]:
            out.append(keys[ks[-1]]); continue
        for a, b in zip(ks, ks[1:]):
            if a <= f <= b:
                out.append(keys[a] + (keys[b] - keys[a]) * (f - a) / (b - a)); break
    return np.array(out, np.float32)


# --- per-frame animation tables ---------------------------------------------
R1 = _table({0: .04, 1: .10, 2: .19, 3: .28, 4: .38, 5: .38, 6: .47, 7: .57, 8: .68, 9: .78, 10: .85, 11: .85,
             12: .90, 13: .96, 14: 1.02, 48: 1.02})
A1 = _table({0: .5, 1: .89, 2: .85, 3: .92, 4: .9, 5: .9, 6: .94, 7: .98, 8: .94, 9: .9, 10: .79, 11: .79,
             12: .57, 13: .10, 14: 0, 48: 0})
R2 = _table({0: 0, 11: 0, 12: .06, 13: .12, 14: .17, 15: .23, 16: .30, 18: .36, 19: .40, 20: .46, 21: .53,
             22: .59, 23: .59, 24: .65, 25: .71, 26: .78, 27: .82, 28: .90, 29: .90, 30: .97, 31: 1.03,
             32: 1.09, 48: 1.09})
A2 = _table({0: 0, 11: 0, 12: .40, 13: .82, 14: .86, 15: .90, 16: .96, 18: .91, 19: 1, 29: .91, 30: .95,
             31: .88, 32: .49, 33: 0, 48: 0})
G = _table({0: .25, 1: .18, 2: .34, 3: .55, 6: .54, 10: .52, 13: .53, 14: .58, 18: .68, 22: .72, 28: .68,
            32: .6, 33: .62, 36: .75, 38: .82, 43: .80, 44: .75, 45: .48, 46: .26, 47: .17, 48: 0})
RV = _table({0: .06, 1: .24, 2: .27, 3: .30, 4: .44, 5: .44, 6: .57, 7: .68, 8: .79, 9: .88, 10: .95, 11: 1.0,
             12: 1.15, 32: 1.15, 33: .85, 34: .72, 35: .68, 36: .58, 37: .50, 38: .27, 39: .24, 40: .22,
             41: .22, 42: .18, 43: .14, 44: .12, 45: .09, 46: .06, 47: .05, 48: 0.0})
C0, C1, WO, WI, RS = 0.27, 1.0, 0.10, 0.24, 0.05


def _sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def duration_seconds():
    return N_SRC / SRC_FPS


def fan_alpha(t, X, Y, length=528.0, spread=28.0, direction=180.0, flip=False):
    """Alpha (0..1) of the scan fan at time t seconds after it starts.

    X, Y: pixel offsets from the apex (x right, y down).
    length: edge length in pixels. spread: opening angle in degrees.
    direction: screen angle of the first edge in degrees (0 = right, 90 = down, 180 = left).
    With direction=180 the fan points left and opens downward; flip=True opens it upward.
    """
    f = int(round(t * SRC_FPS))
    if f < 0 or f >= N_SRC:
        return np.zeros_like(X, dtype=np.float32)
    p = np.sqrt(X * X + Y * Y) / length
    phi = np.degrees(np.arctan2(Y, X))
    a = (direction - phi + 540.0) % 360.0 - 180.0   # angle measured from the first edge
    if flip:
        a = -a
    fan = _sm(-0.6, 0.2, a) * (1 - _sm(spread - 0.2, spread + 0.6, a)) * (1 - _sm(1.0 - WO * 0.35, 1.0 + WO * 0.1, p))
    base = G[f] * (1 - _sm(C0, C1, p)) * (1 - _sm(RV[f] - RS, RV[f] + RS, p))

    def ring(r, amp, wi):
        return amp * _sm(r - wi, r, p) * (1 - _sm(r, r + WO * 0.4, p))

    out = 1 - (1 - base) * (1 - ring(R1[f], A1[f], WI)) * (1 - ring(R2[f], A2[f], 0.32))
    return np.clip(out * fan, 0, 1).astype(np.float32)
