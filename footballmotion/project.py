"""Project state: video, clip range, players, click prompts, tracks, camera motion, graphic layers."""
import copy
import pickle
import itertools

from .core.video import Video
from .core import tracking, camera
from .graphics.library import TOOLS

MULTI = ("disc", "beam", "line", "highlight", "greyboard", "trail", "link")
PLAYER_COLORS = ["#ff2a2a", "#1e88ff", "#ffd400", "#00e5ff", "#ff7a00", "#b04dff", "#34d399", "#ff4fa3"]


class Project:
    def __init__(self, path):
        self.video = Video(path)
        self.start = 0
        self.end = min(self.video.n - 1, int(self.video.fps * 10))
        self.players = {}      # pid -> {"name", "color"}
        self.prompts = {}      # pid -> [(frame, x, y, label)]
        self.tracks = {}       # pid -> {frame: record}
        self.review = {}       # pid -> [frames that may need a check]
        self.H = None          # camera motion
        self.layers = []
        self.tracker_msg = ""
        self._ids = itertools.count(1)
        self._lid = itertools.count(1)

    # -------------------------------------------------------- players
    def add_player(self, name=None):
        pid = next(self._ids)
        self.players[pid] = {"name": name or f"선수{pid}", "color": PLAYER_COLORS[(pid - 1) % len(PLAYER_COLORS)]}
        self.prompts[pid] = []
        return pid

    def add_click(self, pid, frame, x, y, positive=True):
        self.prompts.setdefault(pid, []).append((int(frame), float(x), float(y), 1 if positive else 0))

    def remove_player(self, pid):
        for d in (self.players, self.prompts, self.tracks, self.review):
            d.pop(pid, None)

    # -------------------------------------------------------- tracking
    def run_tracking(self, progress=None, prefer="auto"):
        prompts = {pid: p for pid, p in self.prompts.items() if any(x[3] == 1 for x in p)}
        if not prompts:
            raise ValueError("먼저 선수를 클릭해 주세요.")
        tr, msg = tracking.make_tracker(prefer)
        self.tracker_msg = msg
        raw = tr.track(self.video, self.start, self.end, prompts, progress)
        for pid, r in raw.items():
            self.tracks[pid], self.review[pid] = tracking.finalize_track(r, self.start, self.end, self.video.h)
        boxes = {}
        for pid, t in self.tracks.items():
            for f, rec in t.items():
                boxes.setdefault(f, []).append(rec["box"])
        self.H = camera.estimate(self.video, self.start, self.end, boxes, progress)
        return msg

    # -------------------------------------------------------- layers
    def add_layer(self, kind, targets, frame):
        icon, name, fn, cat, need, color, opts, _ = TOOLS[kind]
        L = {"id": next(self._lid), "type": kind, "enabled": True, "targets": list(targets) if kind in MULTI else list(targets)[:1],
             "start": int(frame), "end": int(min(self.end, frame + self.video.fps * 3)),
             "color": color, "size": 1.0, "text": "", "opts": copy.deepcopy(opts)}
        if kind == "scan":
            L["end"] = int(min(self.end, frame + 49))
        if kind == "zone":
            L["opts"]["frame"] = int(frame)
        if kind == "run":
            L["end"] = int(min(self.end, frame + self.video.fps * 2))
        self.layers.append(L)
        return L

    def layer(self, lid):
        for L in self.layers:
            if L["id"] == lid:
                return L
        return None

    # -------------------------------------------------------- save / load
    def save(self, path):
        d = {k: getattr(self, k) for k in ("start", "end", "players", "prompts", "tracks", "review", "H", "layers")}
        d["video_path"] = self.video.path
        with open(path, "wb") as fh:
            pickle.dump(d, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        p = cls(d["video_path"])
        for k in ("start", "end", "players", "prompts", "tracks", "review", "H", "layers"):
            setattr(p, k, d[k])
        p._ids = itertools.count(max(p.players, default=0) + 1)
        p._lid = itertools.count(max([L["id"] for L in p.layers], default=0) + 1)
        return p
