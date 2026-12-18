"""Drawing helpers shared by all graphics. Overlays are straight-alpha RGBA uint8."""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]
_font_cache = {}


def font(px):
    px = int(max(8, px))
    if px in _font_cache:
        return _font_cache[px]
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                f = ImageFont.truetype(p, px)
                _font_cache[px] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _font_cache[px] = f
    return f


def hex_rgb(h, default=(255, 255, 255)):
    try:
        h = str(h).strip().lstrip("#")
        if h.startswith("rgb"):
            nums = [float(v) for v in h[h.index("(") + 1:h.index(")")].split(",")[:3]]
            return tuple(int(v) for v in nums)
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:  # noqa: BLE001
        return default


def over(canvas, color, alpha, x0=0, y0=0):
    """Composite a solid colour with float alpha patch (0..1) onto canvas at (x0, y0)."""
    H, W = canvas.shape[:2]
    ph, pw = alpha.shape
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + pw), min(H, y0 + ph)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    a = alpha[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(np.float32)
    if a.max() <= 0.002:
        return
    reg = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    da = reg[..., 3] / 255.0
    oa = a + da * (1 - a)
    safe = np.where(oa > 1e-4, oa, 1.0)
    for c in range(3):
        reg[..., c] = (color[c] * a + reg[..., c] * da * (1 - a)) / safe
    reg[..., 3] = oa * 255.0
    canvas[cy0:cy1, cx0:cx1] = np.clip(reg + 0.5, 0, 255).astype(np.uint8)


def over_rgba(canvas, patch, x0, y0):
    """Composite an RGBA uint8 patch (straight alpha) onto canvas."""
    a = patch[..., 3].astype(np.float32) / 255.0
    H, W = canvas.shape[:2]
    ph, pw = a.shape
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x0 + pw), min(H, y0 + ph)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    sub_a = a[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    sub_c = patch[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0, :3].astype(np.float32)
    reg = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    da = reg[..., 3] / 255.0
    oa = sub_a + da * (1 - sub_a)
    safe = np.where(oa > 1e-4, oa, 1.0)
    for c in range(3):
        reg[..., c] = (sub_c[..., c] * sub_a + reg[..., c] * da * (1 - sub_a)) / safe
    reg[..., 3] = oa * 255.0
    canvas[cy0:cy1, cx0:cx1] = np.clip(reg + 0.5, 0, 255).astype(np.uint8)


class Patch:
    """A local float alpha buffer for anti-aliased cv2 drawing (4-bit sub-pixel shift)."""

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0 = int(np.floor(x0)), int(np.floor(y0))
        self.w = max(1, int(np.ceil(x1)) - self.x0)
        self.h = max(1, int(np.ceil(y1)) - self.y0)
        self.a = np.zeros((self.h, self.w), np.uint8)

    def pts(self, pts):
        p = (np.asarray(pts, np.float64) - [self.x0, self.y0]) * 16
        return np.round(p).astype(np.int32)

    def poly(self, pts, value=255):
        cv2.fillPoly(self.a, [self.pts(pts)], value, cv2.LINE_AA, shift=4)

    def lines(self, pts, thick, closed=False, value=255):
        cv2.polylines(self.a, [self.pts(pts)], closed, value, max(1, int(round(thick))), cv2.LINE_AA, shift=4)

    def ellipse(self, c, axes, angle=0, value=255, thick=-1, a0=0, a1=360):
        cc = tuple(int(v) for v in np.round((np.asarray(c) - [self.x0, self.y0]) * 16))
        ax = tuple(int(max(1, v * 16)) for v in axes)
        cv2.ellipse(self.a, cc, ax, angle, a0, a1, value, thick if thick < 0 else max(1, int(round(thick))),
                    cv2.LINE_AA, shift=4)

    def alpha(self, opacity=1.0, blur=0):
        a = self.a.astype(np.float32) / 255.0
        if blur > 0:
            k = int(blur) * 2 + 1
            a = cv2.GaussianBlur(a, (k, k), 0)
        return a * opacity

    def draw(self, canvas, color, opacity=1.0, blur=0):
        over(canvas, color, self.alpha(opacity, blur), self.x0, self.y0)


def text_patch(text, px, fg=(255, 255, 255), bg=None, pad=0.35, radius=0.35, bold_stroke=0):
    """Render text (Korean OK) into an RGBA patch, optionally on a rounded box."""
    f = font(px)
    dummy = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
    l, t, r, b = dummy.textbbox((0, 0), text, font=f, stroke_width=bold_stroke)
    tw, th = r - l, b - t
    p = int(px * pad)
    W, H = tw + 2 * p, th + 2 * p
    im = Image.new("RGBA", (max(1, W), max(1, H)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if bg is not None:
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=int(px * radius), fill=tuple(bg))
    d.text((p - l, p - t), text, font=f, fill=tuple(fg) + (255,), stroke_width=bold_stroke,
           stroke_fill=(0, 0, 0, 255) if bold_stroke else None)
    return np.array(im)


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def ease_out_back(t, s=1.7):
    t = float(np.clip(t, 0, 1)) - 1
    return t * t * ((s + 1) * t + s) + 1


def life(layer, f, fade=6):
    """0..1 visibility with fade in/out at the layer's start/end."""
    s, e = int(layer["start"]), int(layer["end"])
    if f < s or f > e:
        return 0.0
    fi = int(layer.get("opts", {}).get("fade_in", fade))
    fo = int(layer.get("opts", {}).get("fade_out", fade))
    a = 1.0
    if fi > 0:
        a = min(a, ease((f - s + 1) / fi))
    if fo > 0:
        a = min(a, ease((e - f + 1) / fo))
    return a
