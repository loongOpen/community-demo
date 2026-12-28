"""Render numerical replays. Requires Pillow, MuJoCo offscreen GL and ffmpeg."""
from functools import lru_cache
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot import View
from sight import project, CENTRE, FOCAL

W, H, FPS = 1280, 720, 25
INK = "#091823"
PANEL = "#0e2332"
WHITE = "#eff6fa"
BLUE = "#80b3ff"
AQUA = "#47f3d1"
AMBER = "#ffbc72"
GREY = "#a5bccb"
BORDER = "#2a4556"
MUTED = "#7595a9"
MONO = "SFNSMono.ttf"
SEED = 1201
# Each replay lasts exactly the 8 seconds of its simulated trajectory.
STORY = [
    ("patrol", "追上移动的巡检灯", "25 帧/秒，随机延迟 45–145 ms，另有 8% 丢帧。", "同一轨迹，比较画面传回后直接跟随和按拍摄时刻预测。"),
    ("weave", "目标逐渐加速", "水平运动频率逐渐升高，竖直运动频率逐渐降低。", "只接收已经送达的像素和曝光时的头部角度，迟到的旧帧会被丢弃。"),
    ("gap", "信号中断 540 毫秒", "3.15–3.69 s 停止采集。队列里已有的包仍可送达。", "帧龄到 200 ms 后冻结预测，收到相隔超过 230 ms 的新观测后重建历史。"),
    ("turn", "在轨道两端急转", "匀速推算会越过尽头。用最近的折返点限制同方向预测。", "第一次急转前没有观测依据，仍会冲过头。短时间内重复折返时可利用历史。"),
    ("drift", "折返点也在移动", "每段长度和方向改变的位置都不固定。", "上次折返点失效时会增加误差。目标越界或记忆超时后，撤销该方向限制。"),
]
LABELS = {"patrol":"巡检", "weave":"变速", "sparse":"稀疏采样", "turn":"定点折返",
          "drift":"移动折返", "gap":"信号中断", "park":"停驻"}
DURATION = 6 + 8 + len(STORY) * 8 + 10


@lru_cache(maxsize=96)
def font(size, face):
    base = Path("/System/Library/Fonts")
    if face == "mono" and (base / MONO).exists():
        return ImageFont.truetype(str(base / MONO), size)
    if face == "number" and (base / "Avenir Next.ttc").exists():
        return ImageFont.truetype(str(base / "Avenir Next.ttc"), size, index=2)
    if (base / "Hiragino Sans GB.ttc").exists():
        return ImageFont.truetype(str(base / "Hiragino Sans GB.ttc"), size, index=2 if face == "bold" else 0)
    # Linux fallback. The CJK collection includes Latin glyphs.
    weight = "Bold" if face in ("number", "bold") else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


class Canvas:
    def __init__(self):
        self.image = Image.new("RGB", (W, H), INK)
        self.d = ImageDraw.Draw(self.image)

    def txt(self, x, y, s, size, color=WHITE, face="normal", anchor="lm"):
        self.d.text((x, y), s, fill=color, font=font(size, face), anchor=anchor)

    def line(self, x0, y0, x1, y1, fill=BORDER, width=1):
        self.d.line((x0, y0, x1, y1), fill=fill, width=width)

    def dot(self, xy, r, fill, line=None, width=2):
        x, y = xy
        self.d.ellipse((x-r, y-r, x+r, y+r), fill=fill, outline=line, width=width)

    def shell(self, time, chapter):
        self.line(42, 65, W-42, 65)
        self.line(42, 650, W-42, 650)
        self.dot((53, 36), 9, None, AQUA)
        self.dot((53, 36), 3, AQUA)
        self.txt(75, 36, "追光", 23, WHITE, "bold")
        self.txt(154, 36, "OPENLOONG   /   GAZE TRACKING", 17, GREY, "mono")
        self.txt(W-42, 36, chapter, 19, AQUA, "bold", "rm")
        self.txt(42, 683, "xliuxuan   /   OpenLoong-Dyn-Control   ·   4dd7a7e", 16, GREY, "mono")
        self.txt(W-42, 683, "固定躯干双关节仿真   ·   未上实机", 18, GREY, anchor="rm")
        self.line(0, H-3, int(W * time / DURATION), H-3, AQUA, 5)


class Film:
    def __init__(self, data, out):
        self.view = View(data, 582, 554)
        self.model = json.loads((out / "weights.json").read_text(encoding="utf8"))
        with (out / "summary.csv").open(encoding="utf8") as src:
            self.stats = {(r["plant"], r["case"], r["mode"]): r for r in csv.DictReader(src)}
        self.traces = {}
        for case, *_ in STORY:
            for mode in ("hold", "guarded"):
                with np.load(out / f"drake-{case}-{mode}.npz", allow_pickle=False) as z:
                    self.traces[case, mode] = {k: z[k] for k in z}
        if self.stats["drake", "patrol", "guarded"]["n"] != "12":
            raise ValueError("Run the full benchmark before rendering")

    def stat(self, case, mode, key="p95", plant="drake"):
        return float(self.stats[plant, case, mode][key])

    def hero(self, c, t):
        q = self.traces["patrol", "guarded"]["head"][int(200*t)]
        c.image.paste(Image.fromarray(self.view.frame(q, 218 - 3*t, -6., .61)), (658, 79))
        c.txt(56, 137, "MUJOCO    →    DRAKE", 22, AQUA, "mono")
        c.txt(50, 240, "追光", 114, WHITE, "bold")
        c.txt(55, 350, "画面有延迟，机器人怎样跟上目标？", 34, WHITE, "bold")
        c.txt(56, 407, "用曝光时的姿态还原方向，学习补偿传输和转头的延迟。", 21, GREY)
        c.line(56, 465, 610, 465)
        c.txt(57, 514, "巡检轨迹   /   视线误差 P95 均值", 21, GREY)
        c.txt(54, 588, f"{self.stat('patrol','hold'):.2f}°", 66, AMBER, "number")
        c.txt(283, 583, "→", 46, WHITE)
        c.txt(362, 588, f"{self.stat('patrol','guarded'):.2f}°", 66, AQUA, "number")
        c.shell(t, "01  /  双引擎复现")

    def workflow(self, c, t):
        c.shell(t, "02  /  在源代码目录执行")
        c.txt(50, 132, "只在 MuJoCo 训练，换到 Drake 时冻结权重", 38, WHITE, "bold")
        c.txt(51, 190, "Python 3.12   ·   NumPy   ·   MuJoCo   ·   Drake", 21, GREY, "mono")
        steps = [
            ("python -m pip install -r requirements.txt", "安装依赖，模型文件在首次仿真时校验"),
            ("python gaze.py all", f"拟合 {self.model['observations']:,} 对样本，测得提前量 {self.model['lead_ms']} ms"),
            ("python gaze.py half", "以 0.5 ms 步长复测 168 次，保持权重不变"),
            ("python demo.py", "从仿真轨迹和汇总表渲染本片"),
        ]
        for j, (cmd, note) in enumerate(steps):
            y = 270 + j * 82
            current = j == min(3, int((t - 6)/2))
            color = AQUA if current else GREY
            c.d.rounded_rectangle((48, y-34, 1232, y+34), 8, fill=PANEL if current else INK, outline=color if current else BORDER)
            c.txt(73, y, f"0{j+1}", 19, color, "mono")
            c.txt(134, y, cmd, 21, WHITE, "mono")
            c.txt(1207, y, note, 20, color, anchor="rm")
        c.txt(49, 605, "正式测试    3 种动力学条件  ×  7 个场景  ×  12 个随机种子  ×  4 种策略  =  1,008 次", 23, AQUA, "bold")

    def screen(self, c, x, y, track, i, col, label):
        # A ray projection for the evaluator. It is not exposed to the tracker.
        w, h = 277, 156
        c.d.rounded_rectangle((x, y, x+w, y+h), 8, fill=PANEL, outline=BORDER)
        mid = np.array([x+w/2, y+h/2])
        for j in range(-2, 3):
            c.line(x+12, mid[1]+j*27, x+w-12, mid[1]+j*27, BORDER)
        for j in range(-4, 5):
            c.line(mid[0]+j*27, y+11, mid[0]+j*27, y+h-11, BORDER)
        c.dot(mid, FOCAL * np.tan(np.radians(3)) * w/640, None, WHITE, 1)
        c.line(mid[0]-4, mid[1], mid[0]+4, mid[1], WHITE)
        c.line(mid[0], mid[1]-4, mid[0], mid[1]+4, WHITE)
        points = [tuple(mid + (project(track["head"][k], track["beacon"][k])-CENTRE) * w/640)
                  for k in range(max(0, i-64), i+1, 2)]
        if len(points) > 1:
            c.d.line(points, fill=col, width=2)
        c.dot(points[-1], 6, col, INK)
        c.txt(x, y-31, label, 20, col, "bold")
        c.txt(x+w, y-32, f"{track['error'][i]:.2f}°", 30, col, "number", "rm")

    def graph(self, c, case, i):
        x, y, w, h = 670, 444, 550, 100
        c.txt(629, 414, "瞬时视线误差", 18, GREY)
        c.txt(1220, 414, f"{i*.005:4.2f}  /  8.00 s", 18, WHITE, "mono", "rm")
        top = 25 if case in ("turn", "drift", "gap") else 20
        if case == "gap":
            a, b = (x+w*sec/8 for sec in (3.15, 3.69))
            c.d.rectangle((a, y, b, y+h), fill="#593f32")
        for n in (top, 0):
            yp = y+h - h*n/top
            c.txt(x-8, yp, str(n)+"°", 15, MUTED, anchor="rm")
            c.line(x, yp, x+w, yp)
        for j in range(5):
            c.line(x+w*j/4, y, x+w*j/4, y+h, BORDER)
        for mode, col in (("hold", AMBER), ("guarded", AQUA)):
            e = self.traces[case, mode]["error"]
            times = np.r_[np.arange(0, i, 3), i]
            path = list(zip((x+w*times/1600).tolist(), (y+h-h*e[times]/top).tolist()))
            if len(path) > 1:
                c.d.line(path, fill=col, width=3, joint="curve")
            c.dot(path[-1], 3, col)

    def replay(self, c, t):
        seg = int((t-14)//8)
        case, title, detail, caption = STORY[seg]
        i = round((t - 14 - 8 * seg) * 200)
        a, b = self.traces[case, "hold"], self.traces[case, "guarded"]
        c.image.paste(Image.fromarray(self.view.frame(b["head"][i])), (24, 77))
        c.d.rectangle((20, 520, 610, 642), fill=INK)
        c.d.rectangle((20, 72, 610, 135), fill=INK)
        c.shell(t, f"0{seg+3}  /  Drake 回放    ·    种子 {SEED}")
        c.txt(44, 113, title, 31, WHITE, "bold")
        c.txt(627, 105, "目标在画面中的真值投影   ·   白圈半径 3°", 19, GREY)
        self.screen(c, 628, 192, a, i, AMBER, "保持上一帧")
        self.screen(c, 946, 192, b, i, AQUA, "追光")
        self.graph(c, case, i)
        age = int(b["age"][i])
        flag = "等待首帧" if age < 0 else f"帧龄  {age} ms"
        if case == "gap" and 3150 <= i*5 < 3690:
            flag = "采集中断    /    " + flag
        if age >= 200:
            flag += "    /    冻结预测"
        c.d.rounded_rectangle((41, 477, 550, 512), 7, fill=INK, outline=BORDER)
        c.txt(55, 495, flag, 19, AMBER if age >= 200 else AQUA, "bold")
        c.txt(43, 544, f"追光轨迹驱动    /    已丢弃 {int(b['rejected'][i])} 帧过期或乱序数据", 18, GREY)
        c.line(42, 570, W-42, 570)
        c.txt(42, 598, detail, 19, WHITE, "bold")
        c.txt(42, 630, caption, 18, GREY)

    def finish(self, c, t):
        c.shell(t, "08  /  留出集结果")
        c.txt(49, 117, "误差降了多少，取决于目标怎样移动", 35, WHITE, "bold")
        c.txt(49, 165, "Drake  ·  每场景 12 次   /   前四列为各次视线误差 P95 的均值，越低越好", 20, GREY)
        columns = (393, 599, 782, 952, 1206)
        for x, name in zip(columns, ("保持上一帧", "匀速预测", "仅学习", "追光", "追光  ≤  3° 时间")):
            c.txt(x, 222, name, 20, GREY, "bold", "rm")
        c.line(50, 247, 1227, 247)
        for j, (case, name) in enumerate(LABELS.items()):
            y = 274 + 44*j
            if j == int((t-54) * .85):
                c.d.rounded_rectangle((47, y-21, 1230, y+21), 6, fill=PANEL)
            c.txt(64, y, name, 21)
            a = [self.stat(case, mode) for mode in ("hold", "linear", "learned", "guarded")]
            for k, (x, v) in enumerate(zip(columns, a)):
                c.txt(x, y, f"{v:.2f}°", 23, AQUA if k == 3 else (AMBER if k == 0 else WHITE), "number", "rm")
            c.txt(columns[-1], y, f"{self.stat(case,'guarded','within3'):.1f}%", 23, AQUA, "number", "rm")
        c.line(50, 565, 1227, 565)
        c.txt(50, 598, "停驻时保持上一帧更准。移动折返点时，追光仍有近一半时间偏离 3°。", 20, WHITE, "bold")
        c.txt(50, 628, "仅验证远场方向跟踪。未覆盖真实目标检测、相机标定、整机平衡和硬件响应。", 17, GREY)

    def draw(self, t):
        c = Canvas()
        if t < 6:
            self.hero(c, t)
        elif t < 14:
            self.workflow(c, t)
        elif t < 54:
            self.replay(c, t)
        else:
            self.finish(c, t)
        return c.image


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("assets"))
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--video", type=Path, default=Path("gaze.mp4"))
    args = ap.parse_args()
    film = Film(args.data, args.out)
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-n", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-map_metadata", "-1", "-an", "-vcodec", "libx264", "-crf", "19",
           "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for k in range(DURATION * FPS):
                enc.stdin.write(film.draw(k / FPS).tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("ffmpeg could not write the video")
    finally:
        film.view.close()


if __name__ == "__main__":
    main()
