"""축구 모션그래픽 — local web app (opens in the browser)."""
import os
import sys
import json
import time
import tempfile
import numpy as np
import cv2
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

GR6 = int(gr.__version__.split(".")[0]) >= 6

from .project import Project
from .render import compose, export
from .graphics.library import TOOLS
from .core.tracking import record_mask
from .graphics.base import hex_rgb

OUT_ROOT = os.path.join(os.path.expanduser("~"), "Videos", "축구모션그래픽")
S = {"p": None, "zone_layer": None}

CSS = """
.tool button {min-height:64px !important; font-size:15px !important}
#frameimg img {cursor: crosshair}
"""


def P():
    if S["p"] is None:
        raise gr.Error("먼저 ① 탭에서 영상을 불러와 주세요.")
    return S["p"]


# ------------------------------------------------------------------ drawing helpers
def track_view(f):
    p = P()
    img = p.video.frame(f)
    over = img.copy()
    for pid, info in p.players.items():
        col = hex_rgb(info["color"])
        rec = p.tracks.get(pid, {}).get(f)
        if rec is not None:
            m = record_mask(rec, p.video.h, p.video.w)
            if m is not None:
                over[m > 0] = (0.45 * over[m > 0] + 0.55 * np.array(col)).astype(np.uint8)
            x0, y0, x1, y1 = rec["box"]
            cv2.rectangle(over, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            cv2.putText(over, f"#{pid}", (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
        for (k, x, y, lab) in p.prompts.get(pid, []):
            if k == f:
                c = (40, 220, 40) if lab else (230, 40, 40)
                cv2.circle(over, (int(x), int(y)), 9, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(over, (int(x), int(y)), 7, c, -1, cv2.LINE_AA)
    return over


def comp_view(f):
    p = P()
    out, _ = compose(p, f, p.video.frame(f))
    L = p.layer(S["zone_layer"]) if S["zone_layer"] else None
    if L is not None:
        for q in L["opts"].get("points", []):
            cv2.circle(out, (int(q[0]), int(q[1])), 8, (255, 0, 255), -1, cv2.LINE_AA)
    return out


def player_choices():
    p = S["p"]
    if p is None:
        return []
    return [f"#{pid} {info['name']}" for pid, info in p.players.items()]


def pid_of(label):
    if not label:
        return None
    return int(str(label).split()[0][1:])


def layer_choices():
    p = S["p"]
    if p is None:
        return []
    return [f"{L['id']}. {TOOLS[L['type']][0]} {TOOLS[L['type']][1]}" + ("" if L.get("enabled", True) else " (꺼짐)")
            for L in p.layers]


def status():
    p = S["p"]
    if p is None:
        return "영상을 불러와 주세요."
    lines = [f"영상: {os.path.basename(p.video.path)}  |  {p.video.w}x{p.video.h}  {p.video.fps:.2f}fps  |  "
             f"구간 {p.start}~{p.end} 프레임 ({(p.end - p.start + 1) / p.video.fps:.1f}초)"]
    for pid, info in p.players.items():
        n_click = len(p.prompts.get(pid, []))
        n_tr = len(p.tracks.get(pid, {}))
        rv = p.review.get(pid, [])
        s = f"#{pid} {info['name']}: 클릭 {n_click}개, 추적 {n_tr}프레임"
        if rv:
            s += f", 확인 필요 프레임 {rv[:10]}{'…' if len(rv) > 10 else ''}"
        lines.append(s)
    if p.tracker_msg:
        lines.append("추적기: " + p.tracker_msg)
    return "\n".join(lines)


# ------------------------------------------------------------------ tab 1: video & tracking
def load_video(path, start_s, end_s):
    if not path:
        raise gr.Error("영상 파일을 넣어 주세요.")
    S["p"] = p = Project(path)
    p.start = int(max(0, start_s) * p.video.fps)
    p.end = int(min(p.video.n - 1, end_s * p.video.fps)) if end_s and end_s > start_s else min(p.video.n - 1, p.start + int(p.video.fps * 10))
    f = p.start
    return (gr.update(minimum=p.start, maximum=p.end, value=f), track_view(f), status(),
            gr.update(choices=player_choices(), value=None), gr.update(minimum=p.start, maximum=p.end, value=f))


def set_range(start_s, end_s, f):
    p = P()
    p.start = int(max(0, start_s) * p.video.fps)
    p.end = int(min(p.video.n - 1, end_s * p.video.fps))
    if p.end <= p.start:
        raise gr.Error("끝 시간이 시작 시간보다 커야 해요.")
    p.tracks, p.review, p.H = {}, {}, None
    f = int(np.clip(f, p.start, p.end))
    return (gr.update(minimum=p.start, maximum=p.end, value=f), track_view(f), status(),
            gr.update(minimum=p.start, maximum=p.end, value=f))


def add_player(name):
    p = P()
    pid = p.add_player(name.strip() if name else None)
    lab = f"#{pid} {p.players[pid]['name']}"
    return gr.update(choices=player_choices(), value=lab), status(), ""


def remove_player(label, f):
    p = P()
    pid = pid_of(label)
    if pid is not None:
        p.remove_player(pid)
    return gr.update(choices=player_choices(), value=None), track_view(f), status()


def click_frame(label, mode, f, evt: gr.SelectData):
    p = P()
    pid = pid_of(label)
    if pid is None:
        raise gr.Error("먼저 '선수 추가'를 누르고 선수를 고른 뒤 클릭해 주세요.")
    x, y = evt.index
    p.add_click(pid, f, x, y, positive=(mode.startswith("포함")))
    return track_view(f), status()


def undo_click(label, f):
    p = P()
    pid = pid_of(label)
    if pid and p.prompts.get(pid):
        p.prompts[pid].pop()
    return track_view(f), status()


def run_tracking(engine, progress=gr.Progress()):
    p = P()
    prefer = {"SAM 2.1 (가장 정밀)": "auto", "빠른 추적 (CSRT)": "csrt"}.get(engine, "auto")
    t = time.time()
    msg = p.run_tracking(progress=progress, prefer=prefer)
    return status() + f"\n완료: {time.time() - t:.0f}초 걸렸어요. 틀린 프레임에서 다시 클릭하고 '추적 실행'을 누르면 보정돼요."


def next_review(label, f):
    p = P()
    pid = pid_of(label)
    rv = sorted(p.review.get(pid, [])) if pid else sorted({x for v in p.review.values() for x in v})
    nxt = [x for x in rv if x > f]
    return nxt[0] if nxt else (rv[0] if rv else f)


# ------------------------------------------------------------------ tab 2: graphics
OPT_FIELDS = ["direction", "spread", "length", "flip", "dashed", "repeat"]


def layer_fields(L):
    p = P()
    o = L["opts"]
    tgt = [f"#{t} {p.players[t]['name']}" for t in L.get("targets", []) if t in p.players]
    return (gr.update(choices=player_choices(), value=tgt), L["start"], L["end"], L["color"], L["size"], L.get("text", ""),
            L.get("enabled", True),
            gr.update(value=o.get("direction", 180), visible="direction" in o),
            gr.update(value=o.get("spread", 28), visible="spread" in o),
            gr.update(value=o.get("length", 400), visible="length" in o),
            gr.update(value=o.get("flip", False), visible="flip" in o),
            gr.update(value=o.get("dashed", False), visible="dashed" in o),
            gr.update(value=o.get("repeat", False), visible="repeat" in o),
            json.dumps({k: v for k, v in o.items() if k not in OPT_FIELDS + ["points"]}, ensure_ascii=False),
            f"**{TOOLS[L['type']][0]} {TOOLS[L['type']][1]}** — {TOOLS[L['type']][7]}")


def make_tool_fn(kind):
    def fn(f, sel_players):
        p = P()
        tg = [pid_of(x) for x in (sel_players or [])]
        need = TOOLS[kind][4]
        if need and len(tg) < need:
            raise gr.Error(f"'{TOOLS[kind][1]}'은(는) 선수 {need}명 이상을 위 '대상 선수'에서 골라야 해요.")
        if need and not p.tracks:
            raise gr.Error("먼저 ① 탭에서 '추적 실행'을 해 주세요.")
        L = p.add_layer(kind, tg, f)
        S["zone_layer"] = L["id"] if kind == "zone" else None
        msg = "화면을 클릭해 구역 꼭짓점을 찍어 주세요 (3개 이상)." if kind == "zone" else ""
        return (gr.update(choices=layer_choices(), value=layer_choices()[-1]), comp_view(f),
                *layer_fields(L)[:-1], layer_fields(L)[-1] + ("  \n" + msg if msg else ""))
    return fn


def select_layer(label, f):
    p = P()
    if not label:
        return [gr.update()] * 15
    L = p.layer(int(label.split(".")[0]))
    S["zone_layer"] = L["id"] if L["type"] == "zone" else None
    return layer_fields(L)


def apply_layer(label, f, tg, start, end, color, size, text, enabled, d, sp, ln, flip, dashed, rep, adv):
    p = P()
    if not label:
        raise gr.Error("편집할 그래픽을 골라 주세요.")
    L = p.layer(int(label.split(".")[0]))
    L["targets"] = [pid_of(x) for x in (tg or [])]
    L["start"], L["end"] = int(min(start, end)), int(max(start, end))
    L["color"], L["size"], L["text"], L["enabled"] = color, float(size), text, bool(enabled)
    for k, v in zip(OPT_FIELDS, [d, sp, ln, flip, dashed, rep]):
        if k in L["opts"]:
            L["opts"][k] = v
    try:
        L["opts"].update(json.loads(adv or "{}"))
    except Exception:
        raise gr.Error("고급 설정 형식이 올바르지 않아요.")
    return gr.update(choices=layer_choices(), value=f"{L['id']}. " + label.split(". ", 1)[1].replace(" (꺼짐)", "") + ("" if L["enabled"] else " (꺼짐)")), comp_view(f)


def delete_layer(label, f):
    p = P()
    if label:
        lid = int(label.split(".")[0])
        p.layers = [L for L in p.layers if L["id"] != lid]
    return gr.update(choices=layer_choices(), value=None), comp_view(f)


def set_start_here(f):
    return f


def click_comp(f, evt: gr.SelectData):
    p = P()
    L = p.layer(S["zone_layer"]) if S["zone_layer"] else None
    if L is None:
        return comp_view(f)
    if not L["opts"].get("points"):
        L["opts"]["frame"] = int(f)
    L["opts"]["points"].append(list(map(float, evt.index)))
    return comp_view(f)


def clear_zone(f):
    p = P()
    L = p.layer(S["zone_layer"]) if S["zone_layer"] else None
    if L:
        L["opts"]["points"] = []
    return comp_view(f)


def preview_clip(progress=gr.Progress()):
    p = P()
    import imageio_ffmpeg, subprocess
    out = os.path.join(tempfile.gettempdir(), f"fm_preview_{int(time.time())}.mp4")
    w, h = p.video.w // 2 // 2 * 2, p.video.h // 2 // 2 * 2
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", f"{p.video.fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "23", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    total = max(1, p.end - p.start)
    for i, fr in p.video.iter_frames(p.start, p.end):
        o, _ = compose(p, i, fr)
        proc.stdin.write(cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA).tobytes())
        if (i - p.start) % 10 == 0:
            progress((i - p.start) / total, desc="미리보기 만드는 중")
    proc.stdin.close()
    proc.wait()
    return out


# ------------------------------------------------------------------ tab 3: export / save
def do_export(alpha, png, progress=gr.Progress()):
    p = P()
    d = os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S"))
    files = export(p, d, alpha_mov=alpha, png_seq=png, progress=progress)
    if sys.platform.startswith("win"):
        os.startfile(d)
    return files, f"저장 위치: {d}\n· 합성영상.mp4 = 그래픽이 입혀진 영상\n· 그래픽만_투명배경.mov = 다빈치 리졸브 타임라인 위 트랙에 올리는 투명 그래픽"


def save_project():
    p = P()
    d = os.path.join(OUT_ROOT, "프로젝트")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, os.path.splitext(os.path.basename(p.video.path))[0] + time.strftime("_%m%d_%H%M") + ".fmproj")
    p.save(path)
    return f"저장했어요: {path}"


def load_project(path):
    if not path:
        raise gr.Error("프로젝트 파일(.fmproj)을 넣어 주세요.")
    S["p"] = p = Project.load(path)
    return (gr.update(minimum=p.start, maximum=p.end, value=p.start), track_view(p.start), status(),
            gr.update(choices=player_choices(), value=None), gr.update(minimum=p.start, maximum=p.end, value=p.start),
            gr.update(choices=layer_choices(), value=None))


# ------------------------------------------------------------------ UI
def build():
    kw = {} if GR6 else {"css": CSS, "theme": gr.themes.Soft()}
    with gr.Blocks(title="축구 모션그래픽", **kw) as ui:
        gr.Markdown("# ⚽ 축구 모션그래픽\n선수를 클릭 → 추적 → 아이콘을 눌러 그래픽 추가 → 내보내기")
        with gr.Tab("① 영상 · 선수 추적"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid = gr.File(label="영상 파일 (mp4 / mov)", file_types=["video"], type="filepath")
                    with gr.Row():
                        st = gr.Number(label="시작 (초)", value=0)
                        en = gr.Number(label="끝 (초)", value=10)
                    b_load = gr.Button("영상 불러오기", variant="primary")
                    b_range = gr.Button("구간만 바꾸기")
                    gr.Markdown("### 선수")
                    pname = gr.Textbox(label="이름", placeholder="예: 한현서")
                    b_add = gr.Button("➕ 선수 추가")
                    psel = gr.Dropdown(label="클릭할 선수", choices=[])
                    mode = gr.Radio(["포함 (이 선수)", "제외 (이건 아님)"], value="포함 (이 선수)", label="클릭 종류")
                    with gr.Row():
                        b_undo = gr.Button("↩ 마지막 클릭 취소")
                        b_del = gr.Button("🗑 선수 삭제")
                    engine = gr.Radio(["SAM 2.1 (가장 정밀)", "빠른 추적 (CSRT)"], value="SAM 2.1 (가장 정밀)", label="추적 방식")
                    b_track = gr.Button("🎯 추적 실행", variant="primary")
                    b_rev = gr.Button("⏭ 다음 '확인 필요' 프레임")
                with gr.Column(scale=3):
                    fr1 = gr.Slider(0, 1, step=1, label="프레임", value=0)
                    img1 = gr.Image(label="선수 몸을 클릭하세요 (여러 프레임에서 클릭할수록 정확해요)", interactive=False, elem_id="frameimg")
                    stat = gr.Textbox(label="상태", lines=6)
        with gr.Tab("② 그래픽"):
            with gr.Row():
                with gr.Column(scale=3):
                    fr2 = gr.Slider(0, 1, step=1, label="프레임 (그래픽은 이 프레임부터 시작)", value=0)
                    img2 = gr.Image(label="미리보기 (구역 도구는 여기를 클릭)", interactive=False, elem_id="frameimg")
                    b_prev = gr.Button("▶ 구간 전체 미리보기 영상 만들기")
                    pv = gr.Video(label="미리보기")
                with gr.Column(scale=2):
                    tgt = gr.CheckboxGroup(label="대상 선수 (먼저 고르고 아이콘 클릭)", choices=[])
                    gr.Markdown("### 도구")
                    tool_btns = []
                    keys = list(TOOLS)
                    for r in range(0, len(keys), 3):
                        with gr.Row(elem_classes="tool"):
                            for k in keys[r:r + 3]:
                                tool_btns.append((k, gr.Button(f"{TOOLS[k][0]}\n{TOOLS[k][1]}")))
                    gr.Markdown("### 추가한 그래픽")
                    lsel = gr.Dropdown(label="편집할 그래픽", choices=[])
                    info = gr.Markdown()
                    with gr.Row():
                        ls = gr.Number(label="시작 프레임", precision=0)
                        le = gr.Number(label="끝 프레임", precision=0)
                        b_here_s = gr.Button("시작=현재")
                        b_here_e = gr.Button("끝=현재")
                    with gr.Row():
                        lc = gr.ColorPicker(label="색")
                        lz = gr.Slider(0.3, 3, step=0.05, label="크기", value=1)
                        lon = gr.Checkbox(label="켜기", value=True)
                    lt = gr.Textbox(label="텍스트 (이름표·라벨·프로필)")
                    with gr.Row():
                        od = gr.Slider(0, 360, step=1, label="방향 (0=오른쪽, 90=아래, 180=왼쪽, 270=위)")
                        osp = gr.Slider(5, 120, step=1, label="부채꼴 각도")
                        oln = gr.Slider(50, 1200, step=10, label="길이")
                    with gr.Row():
                        ofl = gr.Checkbox(label="뒤집기")
                        oda = gr.Checkbox(label="점선")
                        orp = gr.Checkbox(label="반복")
                    oadv = gr.Textbox(label="고급 설정", lines=1)
                    with gr.Row():
                        b_apply = gr.Button("✔ 적용", variant="primary")
                        b_ldel = gr.Button("🗑 삭제")
                        b_zclr = gr.Button("구역 점 지우기")
        with gr.Tab("③ 내보내기 · 저장"):
            alpha = gr.Checkbox(label="그래픽만 투명배경 .mov (다빈치 리졸브용 ProRes 4444)", value=True)
            png = gr.Checkbox(label="PNG 시퀀스도 저장", value=False)
            b_exp = gr.Button("🎬 내보내기", variant="primary")
            outs = gr.Files(label="결과 파일")
            emsg = gr.Textbox(label="안내", lines=3)
            gr.Markdown("### 프로젝트")
            b_save = gr.Button("💾 프로젝트 저장")
            pfile = gr.File(label="프로젝트 불러오기 (.fmproj)", type="filepath")
            b_lp = gr.Button("프로젝트 열기")
            smsg = gr.Textbox(label="")

        # wiring
        b_load.click(load_video, [vid, st, en], [fr1, img1, stat, psel, fr2]).then(
            lambda: gr.update(choices=player_choices()), None, tgt)
        b_range.click(set_range, [st, en, fr1], [fr1, img1, stat, fr2])
        fr1.change(lambda f: track_view(int(f)), fr1, img1)
        b_add.click(add_player, pname, [psel, stat, pname]).then(lambda: gr.update(choices=player_choices()), None, tgt)
        b_del.click(remove_player, [psel, fr1], [psel, img1, stat]).then(lambda: gr.update(choices=player_choices(), value=[]), None, tgt)
        img1.select(click_frame, [psel, mode, fr1], [img1, stat])
        b_undo.click(undo_click, [psel, fr1], [img1, stat])
        b_track.click(run_tracking, engine, stat).then(lambda f: track_view(int(f)), fr1, img1)
        b_rev.click(next_review, [psel, fr1], fr1)

        fr2.change(lambda f: comp_view(int(f)), fr2, img2)
        fields = [tgt, ls, le, lc, lz, lt, lon, od, osp, oln, ofl, oda, orp, oadv]
        for k, b in tool_btns:
            b.click(make_tool_fn(k), [fr2, tgt], [lsel, img2] + fields + [info])
        lsel.input(select_layer, [lsel, fr2], fields + [info])
        b_apply.click(apply_layer, [lsel, fr2] + fields, [lsel, img2])
        b_ldel.click(delete_layer, [lsel, fr2], [lsel, img2])
        b_here_s.click(set_start_here, fr2, ls)
        b_here_e.click(set_start_here, fr2, le)
        img2.select(click_comp, fr2, img2)
        b_zclr.click(clear_zone, fr2, img2)
        b_prev.click(preview_clip, None, pv)

        b_exp.click(do_export, [alpha, png], [outs, emsg])
        b_save.click(save_project, None, smsg)
        b_lp.click(load_project, pfile, [fr1, img1, stat, psel, fr2, lsel]).then(
            lambda: gr.update(choices=player_choices()), None, tgt)
    return ui


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    port = int(os.environ.get("FM_PORT", "7861"))
    build().queue().launch(inbrowser=os.environ.get("FM_NOBROWSER") is None, server_name="127.0.0.1",
                           server_port=port, show_error=True,
                           **({"css": CSS, "theme": gr.themes.Soft()} if GR6 else {}), allowed_paths=[OUT_ROOT, tempfile.gettempdir()])


if __name__ == "__main__":
    main()
