"""All motion-graphic tools. Each tool is drawn per frame from a 'layer' dict:

layer = {id, type, enabled, targets:[player ids], start, end, color, size, text, opts:{...}}
"""
import numpy as np
import cv2

from .base import Patch, over, over_rgba, text_patch, hex_rgb, ease, ease_out_back, life
from . import scanfx
from ..core import camera
from ..core.tracking import record_mask


class Ctx:
    def __init__(self, f, rgb, canvas, tracks, players, H, fps):
        self.f, self.rgb, self.canvas = f, rgb, canvas
        self.h, self.w = rgb.shape[:2]
        self.s = self.h / 1080.0
        self.tracks, self.players, self.H, self.fps = tracks, players, H, fps

    def rec(self, pid, f=None):
        t = self.tracks.get(pid) or self.tracks.get(str(pid))
        if not t:
            return None
        return t.get(self.f if f is None else f)

    def pt(self, pid, key="foot", f=None):
        r = self.rec(pid, f)
        if r is None:
            return None
        return np.array(r.get(key + "_s", r[key]), np.float64)


def _targets(layer):
    return [t for t in (layer.get("targets") or []) if t not in (None, "", "없음")]


def _col(layer, default="#ffffff"):
    return hex_rgb(layer.get("color") or default)


# ============================================================ player marks
def g_marker(ctx, L):
    a = life(L, ctx.f, fade=4)
    pop = ease_out_back((ctx.f - int(L["start"]) + 1) / 8)
    for pid in _targets(L)[:1] or []:
        hd = ctx.pt(pid, "head")
        if hd is None:
            continue
        sz = 20 * ctx.s * float(L.get("size", 1)) * max(0.2, pop)
        bob = 2.5 * ctx.s * np.sin(ctx.f / ctx.fps * 2 * np.pi * 1.2) if L["opts"].get("bob", True) else 0
        tip = hd + [0, -14 * ctx.s + bob]
        tri = [tip + [-0.62 * sz, -sz], tip + [0.62 * sz, -sz], tip]
        P = Patch(tip[0] - sz, tip[1] - sz * 1.4, tip[0] + sz, tip[1] + 6 * ctx.s)
        P.poly(np.array(tri) + [0, 2.5 * ctx.s], 150)
        P.draw(ctx.canvas, (0, 0, 0), 0.5 * a, blur=2)
        P = Patch(tip[0] - sz, tip[1] - sz * 1.4, tip[0] + sz, tip[1] + 6 * ctx.s)
        P.poly(tri)
        P.draw(ctx.canvas, _col(L, "#ff2a2a"), a)
        P = Patch(tip[0] - sz, tip[1] - sz * 1.4, tip[0] + sz, tip[1] + 6 * ctx.s)
        P.lines(tri, 2 * ctx.s, closed=True)
        P.draw(ctx.canvas, (255, 255, 255), a)


def g_disc(ctx, L):
    """Flattened ground disc under the feet (ring + translucent fill)."""
    a = life(L, ctx.f, fade=5)
    grow = ease_out_back((ctx.f - int(L["start"]) + 1) / 9)
    flat = float(L["opts"].get("flat", 0.32))
    for pid in _targets(L):
        ft = ctx.pt(pid, "foot")
        if ft is None:
            continue
        r = 34 * ctx.s * float(L.get("size", 1)) * max(0.05, grow)
        col = _col(L, "#ffffff")
        P = Patch(ft[0] - r * 1.3, ft[1] - r * flat * 1.3, ft[0] + r * 1.3, ft[1] + r * flat * 1.3)
        P.ellipse(ft, (r, r * flat))
        P.draw(ctx.canvas, col, 0.35 * a, blur=int(2 * ctx.s))
        P = Patch(ft[0] - r * 1.3, ft[1] - r * flat * 1.3, ft[0] + r * 1.3, ft[1] + r * flat * 1.3)
        P.ellipse(ft, (r, r * flat), thick=3 * ctx.s)
        P.draw(ctx.canvas, col, 0.95 * a)
        if L["opts"].get("spin", True):   # rotating dashed outer ring
            P = Patch(ft[0] - r * 1.5, ft[1] - r * flat * 1.5, ft[0] + r * 1.5, ft[1] + r * flat * 1.5)
            rot = (ctx.f * 6) % 360
            for k in range(8):
                P.ellipse(ft, (r * 1.25, r * 1.25 * flat), thick=2 * ctx.s, a0=rot + k * 45, a1=rot + k * 45 + 25)
            P.draw(ctx.canvas, col, 0.7 * a)


def g_beam(ctx, L):
    """Vertical translucent spotlight column over the player."""
    a = life(L, ctx.f, fade=6)
    for pid in _targets(L):
        r = ctx.rec(pid)
        if r is None:
            continue
        hd, ft = ctx.pt(pid, "head"), ctx.pt(pid, "foot")
        x0, y0, x1, y1 = r["box"]
        bw = max(x1 - x0, 26 * ctx.s) * 1.5 * float(L.get("size", 1))
        cx = (hd[0] + ft[0]) / 2
        top = 0 if L["opts"].get("from_top", False) else hd[1] - 0.06 * ctx.h
        bot = ft[1] + 6 * ctx.s
        hgt = max(4, bot - top)
        col = _col(L, "#ffffff")
        ys = np.linspace(0, 1, int(hgt))[:, None]
        alpha = (0.10 + 0.30 * ys) * np.ones((1, int(bw)))
        xs = np.linspace(-1, 1, int(bw))[None, :]
        alpha *= np.clip((1 - np.abs(xs)) * 6, 0, 1)
        over(ctx.canvas, col, alpha * a, int(cx - bw / 2), int(top))
        P = Patch(cx - bw / 2 - 2, top, cx + bw / 2 + 2, bot)
        P.lines([[cx - bw / 2, top], [cx - bw / 2, bot]], 1.5 * ctx.s)
        P.lines([[cx + bw / 2, top], [cx + bw / 2, bot]], 1.5 * ctx.s)
        P.draw(ctx.canvas, col, 0.35 * a)


def g_tag(ctx, L):
    """Name tag that follows the player (pill with leader line)."""
    a = life(L, ctx.f, fade=5)
    for pid in _targets(L)[:1]:
        hd = ctx.pt(pid, "head")
        if hd is None:
            continue
        name = L.get("text") or ctx.players.get(pid, {}).get("name") or str(pid)
        col = _col(L, "#1e88ff")
        px = 26 * ctx.s * float(L.get("size", 1))
        patch = text_patch(name, px, fg=(255, 255, 255), bg=col + (235,), pad=0.4)
        lift = 70 * ctx.s * float(L.get("size", 1))
        bx = int(hd[0] - patch.shape[1] / 2)
        by = int(hd[1] - lift - patch.shape[0])
        P = Patch(hd[0] - 3, by + patch.shape[0], hd[0] + 3, hd[1] - 6 * ctx.s)
        P.lines([[hd[0], by + patch.shape[0]], [hd[0], hd[1] - 8 * ctx.s]], 2 * ctx.s)
        P.draw(ctx.canvas, (255, 255, 255), 0.9 * a)
        patch = patch.copy()
        patch[..., 3] = (patch[..., 3].astype(np.float32) * a).astype(np.uint8)
        over_rgba(ctx.canvas, patch, bx, by)


def g_steps(ctx, L):
    """Stacked white slanted dashes rising from the head (scan/attention cue)."""
    a = life(L, ctx.f, fade=4)
    for pid in _targets(L)[:1]:
        hd = ctx.pt(pid, "head")
        if hd is None:
            continue
        s = ctx.s * float(L.get("size", 1))
        n = int(L["opts"].get("count", 4))
        grow = (ctx.f - int(L["start"]) + 1) / 3
        for k in range(n):
            if k > grow:
                break
            c = hd + [10 * s + k * 9 * s, -14 * s - k * 13 * s]
            w2, h2 = 13 * s, 3.5 * s
            quad = [c + [-w2, h2], c + [w2 - 4 * s, h2], c + [w2, -h2], c + [-w2 + 4 * s, -h2]]
            P = Patch(c[0] - w2 - 2, c[1] - h2 - 2, c[0] + w2 + 2, c[1] + h2 + 2)
            P.poly(quad)
            P.draw(ctx.canvas, _col(L, "#ffffff"), 0.95 * a)


# ============================================================ vision / scan
def g_scan(ctx, L):
    o = L["opts"]
    t = (ctx.f - int(L["start"])) / ctx.fps
    dur = scanfx.duration_seconds()
    if o.get("repeat", False):
        t = t % dur
    if t < 0 or t >= dur or ctx.f > int(L["end"]):
        return
    for pid in _targets(L)[:1]:
        apex = ctx.pt(pid, "foot" if o.get("anchor", "발밑") == "발밑" else "head")
        if apex is None:
            continue
        length = float(o.get("length", 528)) * ctx.s * float(L.get("size", 1))
        spread = float(o.get("spread", 28))
        cdir = float(o.get("direction", 180))
        flip = bool(o.get("flip", False))
        first = cdir + (spread / 2 if not flip else -spread / 2)
        r = int(length + 8)
        x0, y0 = int(apex[0] - r), int(apex[1] - r)
        ys, xs = np.mgrid[y0:y0 + 2 * r, x0:x0 + 2 * r].astype(np.float32)
        al = scanfx.fan_alpha(t, xs - apex[0], ys - apex[1], length, spread, first, flip)
        over(ctx.canvas, _col(L, "#ffffff"), al, x0, y0)


def g_cone(ctx, L):
    """Static field-of-view cone (soft gradient) from the head in a chosen direction."""
    a = life(L, ctx.f, fade=6)
    o = L["opts"]
    for pid in _targets(L)[:1]:
        apex = ctx.pt(pid, "head")
        if apex is None:
            continue
        length = float(o.get("length", 420)) * ctx.s * float(L.get("size", 1))
        spread = np.radians(float(o.get("spread", 40)))
        d = np.radians(float(o.get("direction", 0)))
        r = int(length + 4)
        x0, y0 = int(apex[0] - r), int(apex[1] - r)
        ys, xs = np.mgrid[y0:y0 + 2 * r, x0:x0 + 2 * r].astype(np.float32)
        X, Y = xs - apex[0], ys - apex[1]
        dist = np.sqrt(X * X + Y * Y) / length
        ang = np.arctan2(Y, X) - d
        ang = (ang + np.pi) % (2 * np.pi) - np.pi
        inside = np.clip((spread / 2 - np.abs(ang)) / 0.03, 0, 1)
        al = inside * np.clip(1 - dist, 0, 1) ** 1.3 * 0.55
        over(ctx.canvas, _col(L, "#ffe14d"), al * a, x0, y0)


# ============================================================ movement
def g_trail(ctx, L):
    """Fading tail behind the player (where they ran)."""
    a = life(L, ctx.f, fade=4)
    n = int(L["opts"].get("length", 45))
    for pid in _targets(L):
        pts = []
        for k in range(max(int(L["start"]), ctx.f - n), ctx.f + 1):
            p = ctx.pt(pid, "foot", k)
            if p is not None:
                q = camera.transfer(ctx.H, [p], k, ctx.f)[0] if ctx.H is not None else p
                pts.append(q)
        if len(pts) < 2:
            continue
        pts = np.array(pts)
        col = _col(L, "#ffd400")
        P = Patch(pts[:, 0].min() - 20, pts[:, 1].min() - 20, pts[:, 0].max() + 20, pts[:, 1].max() + 20)
        m = len(pts)
        dotted = L["opts"].get("style", "solid") == "dots"
        for i in range(1, m):
            t = i / (m - 1)
            v = int(255 * t)
            if dotted:
                if i % 3 == 0:
                    P.ellipse(pts[i], (3 * ctx.s * (0.5 + t), 3 * ctx.s * (0.5 + t)), value=v)
            else:
                P.lines([pts[i - 1], pts[i]], (2 + 5 * t) * ctx.s * float(L.get("size", 1)), value=v)
        P.draw(ctx.canvas, col, 0.9 * a)


def _arrow(P, pts, thick, head, dashed=False, dash=18.0, gap=12.0):
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    total = L.sum()
    if total < 2:
        return
    # trim the line so it ends under the arrow head
    end_trim = head * 0.8
    cum = np.concatenate([[0], np.cumsum(L)])

    def at(d):
        i = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(L) - 1))
        t = (d - cum[i]) / max(L[i], 1e-6)
        return pts[i] + seg[i] * t

    body_end = max(0.0, total - end_trim)
    if dashed:
        d = 0.0
        while d < body_end:
            e = min(d + dash, body_end)
            P.lines([at(x) for x in np.linspace(d, e, 6)], thick)
            d = e + gap
    else:
        P.lines([at(x) for x in np.linspace(0, body_end, max(2, int(body_end / 4)))], thick)
    tip = pts[-1]
    back = at(max(0.0, total - head))
    v = tip - back
    nv = v / max(np.hypot(*v), 1e-6)
    perp = np.array([-nv[1], nv[0]])
    P.poly([tip, tip - nv * head + perp * head * 0.55, tip - nv * head - perp * head * 0.55])


def g_run(ctx, L):
    """Run arrow: the player's actual path from start to end, drawn ahead on the pitch."""
    a = life(L, ctx.f, fade=5)
    s, e = int(L["start"]), int(L["end"])
    draw_frames = int(L["opts"].get("draw_frames", 12))
    for pid in _targets(L)[:1]:
        pts = []
        for k in range(s, e + 1, 2):
            p = ctx.pt(pid, "foot", k)
            if p is not None:
                pts.append(camera.transfer(ctx.H, [p], k, ctx.f)[0] if ctx.H is not None else p)
        if len(pts) < 2:
            continue
        pts = np.array(pts)
        prog = ease((ctx.f - s + 1) / max(1, draw_frames))
        m = max(2, int(round(len(pts) * prog)))
        sub = pts[:m]
        sz = float(L.get("size", 1))
        P = Patch(pts[:, 0].min() - 40, pts[:, 1].min() - 40, pts[:, 0].max() + 40, pts[:, 1].max() + 40)
        _arrow(P, sub, 4 * ctx.s * sz, 18 * ctx.s * sz, dashed=L["opts"].get("dashed", True),
               dash=16 * ctx.s, gap=10 * ctx.s)
        P.draw(ctx.canvas, (0, 0, 0), 0.35 * a, blur=int(3 * ctx.s))
        P.draw(ctx.canvas, _col(L, "#ffffff"), a)


def g_link(ctx, L):
    """Pass line / connection between two players (draws on, optional arrow head)."""
    a = life(L, ctx.f, fade=4)
    tg = _targets(L)
    if len(tg) < 2:
        return
    key = L["opts"].get("anchor", "발밑")
    k = "foot" if key == "발밑" else "head"
    p1, p2 = ctx.pt(tg[0], k), ctx.pt(tg[1], k)
    if p1 is None or p2 is None:
        return
    prog = ease((ctx.f - int(L["start"]) + 1) / max(1, int(L["opts"].get("draw_frames", 8))))
    q = p1 + (p2 - p1) * prog
    sz = float(L.get("size", 1))
    P = Patch(min(p1[0], p2[0]) - 40, min(p1[1], p2[1]) - 40, max(p1[0], p2[0]) + 40, max(p1[1], p2[1]) + 40)
    if L["opts"].get("arrow", True):
        _arrow(P, [p1, q], 4 * ctx.s * sz, 18 * ctx.s * sz, dashed=L["opts"].get("dashed", False),
               dash=16 * ctx.s, gap=10 * ctx.s)
    else:
        P.lines([p1, q], 4 * ctx.s * sz)
    P.draw(ctx.canvas, (0, 0, 0), 0.35 * a, blur=int(3 * ctx.s))
    P.draw(ctx.canvas, _col(L, "#00e5ff"), a)


def g_line(ctx, L):
    """Line through several players' feet (defensive line, block line). Moves with them."""
    a = life(L, ctx.f, fade=5)
    pts = [ctx.pt(p, "foot") for p in _targets(L)]
    pts = [p for p in pts if p is not None]
    if len(pts) < 2:
        return
    pts = np.array(sorted(pts, key=lambda p: p[0]))
    ext = 40 * ctx.s
    d0 = pts[1] - pts[0]
    d1 = pts[-1] - pts[-2]
    pts = np.vstack([pts[0] - d0 / max(np.hypot(*d0), 1e-6) * ext, pts, pts[-1] + d1 / max(np.hypot(*d1), 1e-6) * ext])
    col = _col(L, "#ff3b3b")
    P = Patch(pts[:, 0].min() - 20, pts[:, 1].min() - 20, pts[:, 0].max() + 20, pts[:, 1].max() + 20)
    P.lines(pts, 10 * ctx.s * float(L.get("size", 1)))
    P.draw(ctx.canvas, col, 0.35 * a, blur=int(4 * ctx.s))
    P = Patch(pts[:, 0].min() - 20, pts[:, 1].min() - 20, pts[:, 0].max() + 20, pts[:, 1].max() + 20)
    P.lines(pts, 3 * ctx.s * float(L.get("size", 1)))
    P.draw(ctx.canvas, col, a)
    if L["opts"].get("shade", False):      # shade the area behind the line (towards the top of the screen)
        poly = np.vstack([pts, [[pts[-1][0], pts[-1][1] - 0.25 * ctx.h], [pts[0][0], pts[0][1] - 0.25 * ctx.h]]])
        P = Patch(poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max())
        P.poly(poly)
        P.draw(ctx.canvas, col, 0.18 * a)


# ============================================================ space
def g_zone(ctx, L):
    """Pitch area (click its corners on one frame). Stays glued to the pitch as the camera moves."""
    a = life(L, ctx.f, fade=6)
    pts = L["opts"].get("points") or []
    if len(pts) < 3:
        return
    k = int(L["opts"].get("frame", L["start"]))
    q = camera.transfer(ctx.H, pts, k, ctx.f) if ctx.H is not None else np.asarray(pts, np.float64)
    col = _col(L, "#ffe14d")
    P = Patch(q[:, 0].min() - 10, q[:, 1].min() - 10, q[:, 0].max() + 10, q[:, 1].max() + 10)
    P.poly(q)
    if L["opts"].get("hatch", True):
        hatch = np.zeros_like(P.a)
        step = max(6, int(16 * ctx.s))
        for x in range(-P.h, P.w, step):
            cv2.line(hatch, (x, P.h), (x + P.h, 0), 255, max(1, int(2 * ctx.s)), cv2.LINE_AA)
        fill = P.alpha() * (0.16 + 0.22 * hatch.astype(np.float32) / 255)
    else:
        fill = P.alpha() * 0.28
    over(ctx.canvas, col, fill * a, P.x0, P.y0)
    P2 = Patch(q[:, 0].min() - 10, q[:, 1].min() - 10, q[:, 0].max() + 10, q[:, 1].max() + 10)
    P2.lines(q, 3 * ctx.s, closed=True)
    P2.draw(ctx.canvas, col, a)


# ============================================================ frame effects (modify the picture)
def fx_highlight(ctx, L):
    """Darken everything except an ellipse around the player(s)."""
    a = life(L, ctx.f, fade=6)
    if a <= 0:
        return
    keep = np.zeros((ctx.h, ctx.w), np.float32)
    for pid in _targets(L):
        hd, ft = ctx.pt(pid, "head"), ctx.pt(pid, "foot")
        if hd is None:
            continue
        c = (hd + ft) / 2
        ry = max(30 * ctx.s, (ft[1] - hd[1]) * 0.9) * float(L.get("size", 1))
        cv2.ellipse(keep, (int(c[0]), int(c[1])), (int(ry * 0.75), int(ry)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    keep = cv2.GaussianBlur(keep, (0, 0), 18 * ctx.s)
    dark = float(L["opts"].get("amount", 0.6)) * a
    ctx.rgb[:] = (ctx.rgb.astype(np.float32) * (1 - dark * (1 - keep[..., None]))).astype(np.uint8)


def fx_greyboard(ctx, L):
    """Everything grey except the selected player(s) (uses SAM 2 masks when available)."""
    a = life(L, ctx.f, fade=6)
    if a <= 0:
        return
    keep = np.zeros((ctx.h, ctx.w), np.float32)
    for pid in _targets(L):
        r = ctx.rec(pid)
        m = record_mask(r, ctx.h, ctx.w)
        if m is not None:
            keep = np.maximum(keep, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32))
        elif r is not None:
            x0, y0, x1, y1 = r["box"]
            keep[max(0, y0):y1, max(0, x0):x1] = 1.0
    keep = cv2.GaussianBlur(keep, (0, 0), 2.0)[..., None]
    grey = cv2.cvtColor(cv2.cvtColor(ctx.rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
    grey = grey * (1 - 0.25 * float(L["opts"].get("darken", 1.0)))
    base = ctx.rgb.astype(np.float32)
    mix = base * keep + grey * (1 - keep)
    ctx.rgb[:] = (base * (1 - a) + mix * a).astype(np.uint8)


def fx_zoom(ctx, L):
    """Smooth zoom-in on the player (pans with them)."""
    a = life(L, ctx.f, fade=int(L["opts"].get("ease_frames", 12)))
    if a <= 0:
        return
    tg = _targets(L)
    if not tg:
        return
    c = ctx.pt(tg[0], "center")
    if c is None:
        return
    z = 1 + (float(L["opts"].get("zoom", 1.8)) - 1) * a
    cx = float(np.clip(c[0], ctx.w / (2 * z), ctx.w - ctx.w / (2 * z)))
    cy = float(np.clip(c[1], ctx.h / (2 * z), ctx.h - ctx.h / (2 * z)))
    cx = ctx.w / 2 + (cx - ctx.w / 2) * a
    cy = ctx.h / 2 + (cy - ctx.h / 2) * a
    # only record the transform; the renderer applies it to the picture AND the graphics
    ctx.zoom_M = np.array([[z, 0, ctx.w / 2 - z * cx], [0, z, ctx.h / 2 - z * cy]], np.float32)


# ============================================================ info graphics (screen space)
def g_profile(ctx, L):
    """Lower-third player profile bar. text: 'NAME | NUMBER | POSITION | info...'"""
    a = life(L, ctx.f, fade=8)
    fields = [x.strip() for x in (L.get("text") or "선수 이름 | 10 | MF").split("|")]
    col = _col(L, "#e30613")
    s = ctx.s * float(L.get("size", 1))
    slide = ease((ctx.f - int(L["start"]) + 1) / 10)
    bar_h = int(78 * s)
    x = int(40 * ctx.s - (1 - slide) * 400 * s)
    y = int(ctx.h - 40 * ctx.s - bar_h)
    name = fields[0]
    num = fields[1] if len(fields) > 1 else ""
    rest = "   ".join(fields[2:])
    num_p = text_patch(num, int(46 * s), fg=(255, 255, 255), pad=0.15) if num else None
    name_p = text_patch(name, int(34 * s), fg=(255, 255, 255), pad=0.1)
    rest_p = text_patch(rest, int(20 * s), fg=(235, 235, 235), pad=0.1) if rest else None
    box_w = int((num_p.shape[1] + 30 * s if num_p is not None else 0) + max(name_p.shape[1], rest_p.shape[1] if rest_p is not None else 0) + 60 * s)
    bg = np.zeros((bar_h, box_w, 4), np.uint8)
    bg[...] = (10, 14, 24, int(215 * a))
    stripe = int(10 * s)
    bg[:, :stripe] = col + (int(255 * a),)
    over_rgba(ctx.canvas, bg, x, y)
    cx = x + stripe + int(16 * s)
    if num_p is not None:
        num_p[..., 3] = (num_p[..., 3] * a).astype(np.uint8)
        over_rgba(ctx.canvas, num_p, cx, y + (bar_h - num_p.shape[0]) // 2)
        cx += num_p.shape[1] + int(18 * s)
    name_p[..., 3] = (name_p[..., 3] * a).astype(np.uint8)
    over_rgba(ctx.canvas, name_p, cx, y + int(8 * s))
    if rest_p is not None:
        rest_p[..., 3] = (rest_p[..., 3] * a).astype(np.uint8)
        over_rgba(ctx.canvas, rest_p, cx, y + int(8 * s) + name_p.shape[0] + int(2 * s))


def g_caption(ctx, L):
    """Scene label box (e.g. 'ATTACKING MOVEMENTS')."""
    a = life(L, ctx.f, fade=6)
    txt = L.get("text") or "SCAN"
    s = ctx.s * float(L.get("size", 1))
    p = text_patch(txt, int(30 * s), fg=(255, 255, 255), bg=_col(L, "#111827") + (225,), pad=0.45, radius=0.2)
    p[..., 3] = (p[..., 3] * a).astype(np.uint8)
    pos = L["opts"].get("position", "오른쪽 아래")
    m = int(40 * ctx.s)
    x = ctx.w - p.shape[1] - m if "오른쪽" in pos else m
    y = ctx.h - p.shape[0] - m if "아래" in pos else m
    over_rgba(ctx.canvas, p, x, y)


def g_text(ctx, L):
    """Free text that follows a player (or stays at a fixed spot when no player is chosen)."""
    a = life(L, ctx.f, fade=5)
    txt = L.get("text") or "텍스트"
    s = ctx.s * float(L.get("size", 1))
    p = text_patch(txt, int(30 * s), fg=_col(L, "#ffffff"), pad=0.1, bold_stroke=max(1, int(2 * s)))
    p[..., 3] = (p[..., 3] * a).astype(np.uint8)
    tg = _targets(L)
    if tg:
        hd = ctx.pt(tg[0], "head")
        if hd is None:
            return
        x, y = int(hd[0] + 24 * s), int(hd[1] - 40 * s - p.shape[0])
    else:
        x, y = int(L["opts"].get("x", ctx.w * 0.1)), int(L["opts"].get("y", ctx.h * 0.1))
    over_rgba(ctx.canvas, p, x, y)


# ============================================================ registry
# key: (icon, Korean name, draw fn, kind, needs players, default color, default opts, help)
TOOLS = {
    "marker":    ("🔻", "역삼각형 마커", g_marker, "overlay", 1, "#ff2a2a", {"bob": True}, "머리 위 표시"),
    "disc":      ("⭕", "바닥 원", g_disc, "overlay", 1, "#ffffff", {"flat": 0.32, "spin": True}, "발밑 원 (여러 명 가능)"),
    "beam":      ("🔦", "스포트라이트 빔", g_beam, "overlay", 1, "#ffffff", {"from_top": False}, "세로 빛기둥"),
    "tag":       ("🏷️", "이름표", g_tag, "overlay", 1, "#1e88ff", {}, "따라다니는 이름표 (텍스트 비우면 선수 이름)"),
    "steps":     ("📶", "계단 점선", g_steps, "overlay", 1, "#ffffff", {"count": 4}, "머리 옆 흰 점선"),
    "scan":      ("📡", "스캔 부채꼴", g_scan, "overlay", 1, "#ffffff",
                  {"anchor": "발밑", "direction": 180, "spread": 28, "length": 528, "flip": False, "repeat": False},
                  "측정한 원본 타이밍 (1.6초)"),
    "cone":      ("👁️", "시야 원뿔", g_cone, "overlay", 1, "#ffe14d", {"direction": 0, "spread": 40, "length": 420}, "보는 방향"),
    "trail":     ("〰️", "이동 꼬리", g_trail, "overlay", 1, "#ffd400", {"length": 45, "style": "solid"}, "지나간 길"),
    "run":       ("➰", "이동 화살표", g_run, "overlay", 1, "#ffffff", {"dashed": True, "draw_frames": 12}, "시작~끝 실제 경로"),
    "link":      ("➡️", "패스·연결선", g_link, "overlay", 2, "#00e5ff", {"arrow": True, "dashed": False, "draw_frames": 8, "anchor": "발밑"}, "선수1 → 선수2"),
    "line":      ("📏", "수비 라인", g_line, "overlay", 2, "#ff3b3b", {"shade": False}, "여러 선수를 잇는 선"),
    "zone":      ("🔲", "공간·구역", g_zone, "overlay", 0, "#ffe14d", {"points": [], "hatch": True}, "화면을 클릭해 꼭짓점 지정"),
    "highlight": ("🔆", "주변 어둡게", fx_highlight, "effect", 1, "#000000", {"amount": 0.6}, "선수만 밝게"),
    "greyboard": ("🌫️", "그레이보드", fx_greyboard, "effect", 1, "#000000", {"darken": 1.0}, "선수만 컬러"),
    "zoom":      ("🔍", "줌인", fx_zoom, "effect", 1, "#000000", {"zoom": 1.8, "ease_frames": 12}, "선수 따라 확대"),
    "profile":   ("🪪", "선수 프로필 바", g_profile, "screen", 0, "#e30613", {}, "텍스트: 이름 | 번호 | 포지션 | ..."),
    "caption":   ("🏁", "장면 라벨", g_caption, "screen", 0, "#111827", {"position": "오른쪽 아래"}, "텍스트 입력"),
    "text":      ("🔤", "텍스트", g_text, "screen", 0, "#ffffff", {}, "선수를 고르면 따라다님"),
}
EFFECT_ORDER = ["zoom", "greyboard", "highlight"]
