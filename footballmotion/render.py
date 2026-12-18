"""Compose frames (picture + graphics) and export videos."""
import os
import subprocess
import numpy as np
import cv2
import imageio_ffmpeg

from .graphics.library import TOOLS, EFFECT_ORDER, Ctx
from .graphics.base import over_rgba

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def active_layers(project, f):
    return [L for L in project.layers if L.get("enabled", True) and int(L["start"]) <= f <= int(L["end"])
            and L["type"] in TOOLS]


def compose(project, f, rgb):
    """Returns (composited RGB, world-overlay RGBA, screen-overlay RGBA) for frame f."""
    h, w = rgb.shape[:2]
    pic = rgb.copy()
    world = np.zeros((h, w, 4), np.uint8)
    screen = np.zeros((h, w, 4), np.uint8)
    layers = active_layers(project, f)
    ctx = Ctx(f, pic, world, project.tracks, project.players, project.H, project.video.fps)
    ctx.zoom_M = None
    # 1) picture effects
    for kind in EFFECT_ORDER:
        for L in layers:
            if L["type"] == kind:
                TOOLS[kind][2](ctx, L)
    # 2) graphics glued to the pitch / players
    for L in layers:
        if TOOLS[L["type"]][3] == "overlay":
            TOOLS[L["type"]][2](ctx, L)
    # 3) zoom applies to picture and pitch graphics together
    if ctx.zoom_M is not None:
        pic = cv2.warpAffine(pic, ctx.zoom_M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        world = cv2.warpAffine(world, ctx.zoom_M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    # 4) screen graphics (lower thirds, labels) are never zoomed
    ctx.canvas = screen
    for L in layers:
        if TOOLS[L["type"]][3] == "screen":
            TOOLS[L["type"]][2](ctx, L)
    over_rgba(world, screen, 0, 0)
    a = world[..., 3:4].astype(np.float32) / 255.0
    out = (pic.astype(np.float32) * (1 - a) + world[..., :3].astype(np.float32) * a + 0.5).astype(np.uint8)
    return out, world


def _pipe(args):
    return subprocess.Popen([FFMPEG, "-y", "-loglevel", "error"] + args, stdin=subprocess.PIPE)


def export(project, out_dir, alpha_mov=True, png_seq=False, progress=None):
    v = project.video
    s, e = project.start, project.end
    os.makedirs(out_dir, exist_ok=True)
    rate = f"{v.fps:.6f}"
    comp_path = os.path.join(out_dir, "합성영상.mp4")
    p1 = _pipe(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.w}x{v.h}", "-r", rate, "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", comp_path])
    p2 = None
    mov_path = os.path.join(out_dir, "그래픽만_투명배경.mov")
    if alpha_mov:
        p2 = _pipe(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{v.w}x{v.h}", "-r", rate, "-i", "-",
                    "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-vendor", "apl0", mov_path])
    png_dir = os.path.join(out_dir, "PNG_시퀀스")
    if png_seq:
        os.makedirs(png_dir, exist_ok=True)
    total = max(1, e - s)
    for i, fr in v.iter_frames(s, e):
        out, ov = compose(project, i, fr)
        p1.stdin.write(out.tobytes())
        if p2:
            p2.stdin.write(ov.tobytes())
        if png_seq:
            cv2.imwrite(os.path.join(png_dir, f"frame_{i - s:05d}.png"), cv2.cvtColor(ov, cv2.COLOR_RGBA2BGRA))
        if progress and (i - s) % 5 == 0:
            progress((i - s) / total, desc="영상 만드는 중")
    for p in (p1, p2):
        if p:
            p.stdin.close()
            p.wait()
    return [x for x in [comp_path, mov_path if alpha_mov else None] if x]
