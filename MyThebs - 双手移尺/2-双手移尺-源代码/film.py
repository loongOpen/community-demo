"""Silent 16:9 instrumented replay; render from the saved joint angles and metrics."""

import argparse
import functools
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from view3d import Scene

W, H, FPS = 1600, 900, 25
dur = [5.2, 6.0, 6.0, 6.0, 7.2, 7.2]
names = ["目标轨迹", "基线误差", "迭代学习", "跨引擎验证", "参数变化", "本机复现"]
cyan = "#57e7db"
yellow = "#ffb453"
white = "#eff6fb"
light = "#aac4d5"
dim = "#7899ae"
navy = "#0a1522"
dark = "#0d2030"
rule = "#264052"


@functools.lru_cache(None)
def font(s, bold=False, mono=False):
    if mono:
        path = os.getenv("LAB_MONO", "C:/Windows/Fonts/consola.ttf")
    else:
        path = os.getenv(
            "LAB_BOLD" if bold else "LAB_NORMAL",
            "C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc",
        )
    return ImageFont.truetype(path, s)


def text(x, y, word, s=26, col=white, b=False, mono=False, anchor="lm"):
    f = font(s, b, mono)
    edge = pen.textbbox((x, y), word, font=f, anchor=anchor)
    if edge[2] > W - 14 or edge[0] < 7 or edge[3] > H - 2:
        raise ValueError((word, edge))
    pen.text((x, y), word, font=f, fill=col, anchor=anchor)


def line(x, y, u, v, c=rule, w=2):
    pen.line((x, y, u, v), fill=c, width=w)


def circle(x, y, r, c):
    pen.ellipse((x - r, y - r, x + r, y + r), fill=c)


def ease(x):
    x = max(0, min(1, x))
    return x * x * (3 - 2 * x)


def label(x, y, a):
    text(x, y, a, 22, light)


def kv(y, k, v, c=white):
    label(986, y, k)
    text(1538, y, v, 30, c, True, False, "rm")


def value(y, a, unit="mm", c=cyan):
    text(982, y, a, 82, c, True)
    dx = pen.textlength(a, font=font(82, True))
    text(1005 + dx, y + 18, unit, 30, light)


def trainchart(vals, s):
    x0, x1, top, bottom = 1020, 1506, 430, 658
    for y, label in zip([top, top + 76, top + 152, bottom], ["10", "1", "0.1", "0.01"]):
        line(x0, y, x1, y)
        text(x0 - 12, y, label, 18, dim, False, True, "rm")

    def pt(k):
        return x0 + (x1 - x0) * k / 6, bottom - (math.log10(vals[k]) + 2) * 76

    upto = min(6.0, s * 8)
    for k in range(7):
        x, y = pt(k)
        text(x, bottom + 28, str(k), 20, light, False, True, "mm")
        if k > 0 and upto >= k - 1:
            a, b = pt(k - 1)
            r = min(1, upto - k + 1)
            line(a, b, a + (x - a) * r, b + (y - b) * r, cyan, 4)
        if k <= upto:
            circle(x, y, 6, cyan)
            text(
                x + (21 if k == 0 else 0),
                y - 23,
                "%.3g" % vals[k],
                18,
                white,
                False,
                True,
                "mm",
            )
    text(1264, 728, "学习轮次", 20, light, False, False, "mm")


def curves(ts, v, at, ceiling, acc):
    x0, x1, a, b = 988, 1535, 482, 660
    line(x0, b, x1, b)
    for y in [a, (a + b) / 2]:
        line(x0, y, x1, y, rule, 1)
    text(x0, a - 21, ("%g mm" % ceiling), 18, dim, False, True)
    text(x0, b + 26, "0 s", 20, dim, False, True)
    text(x1, b + 26, "4.2 s", 20, dim, False, True, "rm")
    for vec, c in zip(v, [yellow, cyan]):
        pts = [
            (x0 + i * (x1 - x0) / 4200, b - (b - a) * vec[i] / ceiling)
            for i in range(0, len(vec), 6)
        ]
        pen.line(pts, fill=c, width=3, joint="curve")
    x = x0 + (x1 - x0) * at / 4200
    line(x, a, x, b, light, 1)
    for vec, c in zip(v, [yellow, cyan]):
        circle(x, b - (b - a) * vec[at] / ceiling, 6, c)
    text(x0, 733, "高差", 20, yellow)
    text(x0 + 62, 733, ("%.*f" % (acc, v[0][at])) + " mm", 21, white, False, True)
    text(x0 + 272, 733, "间距偏差", 20, cyan)
    text(x0 + 380, 733, ("%.*f" % (acc, v[1][at])) + " mm", 21, white, False, True)


class Movie:
    def __init__(self, d):
        self.summary = json.loads((d / "verification.json").read_text())["scenarios"]
        self.train = json.loads((d / "training.json").read_text())
        self.path = np.load(d / "trajectory.npz")["target"][520:1800:45]
        self.runs = {}
        self.scene = Scene(910, 730)
        for name in set(["pb_ilc", "mj_pvt", "mj_ilc", "mj_native_ilc", "pb_heavy_ilc"]):
            with np.load(d / (name + ".npz")) as z:
                p = z["pair"]
                diff = p[:, 1] - p[:, 0]
                self.runs[name] = (
                    z["q"],
                    p,
                    [1000 * abs(diff[:, 2]), 1000 * abs(np.linalg.norm(diff, axis=1) - 0.440)],
                )

    def frame(self, k, sec):
        global pen
        s = sec / dur[k]
        prog = ease(s)
        img = Image.new("RGB", (W, H), navy)
        pen = ImageDraw.Draw(img)
        pen.rectangle((945, 94, 1600, 814), fill=dark)
        sources = ["pb_ilc", "mj_pvt", "mj_ilc", "pb_ilc", "mj_native_ilc", "pb_heavy_ilc"]
        src = sources[k]
        qs, ps, traces = self.runs[src]
        model, arm = src.rsplit("_", 1)
        i = min(4200, max(0, int(round((sec - (dur[k] - 4.2) / 2) * 1000))))
        az, el, dist, aim = [
            (141 + 38 * prog, -11 - 7 * prog, 2.04, (0.13, 0, 0.22)),
            (181, -18, 1.90, (0.18, 0, 0.25)),
            (216 - 31 * prog, -14, 1.98, (0.18, 0, 0.22)),
            (170 + 17 * prog, -25, 1.91, (0.21, 0, 0.27)),
            (151 + 41 * prog, -16, 1.95, (0.17, 0, 0.236)),
            (211 - 32 * prog, -10, 2.14, (0.12, 0, 0.2)),
        ][k]
        f = self.scene.draw(qs[i], ps[i], az, el, dist, aim, self.path)
        img.paste(Image.fromarray(f), (16, 90))
        pen.rectangle((16, 780, 940, 822), fill=navy)
        line(0, 90, W, 90)
        line(0, 814, W, 814)
        line(43, 30, 43, 63, cyan, 6)
        text(65, 44, "双手移尺", 31, white, True)
        text(225, 45, "OPENLOONG   /   14 DOF", 21, dim, False, True)
        for j, a in enumerate(names):
            x = 600 + j * 163
            text(x, 45, a, 22, cyan if j == k else dim, j == k)
            if j == k:
                line(x, 87, x + 104, 87, cyan, 4)
        text(
            48,
            124,
            ["PyBullet", "MuJoCo", "MuJoCo", "PyBullet", "MuJoCo", "PyBullet"][k],
            22,
            light,
            False,
            True,
        )
        text(884, 124, "t = %.3f s" % (i * 0.001), 21, light, False, True, "rm")
        line(50, 787, 845, 787, rule, 3)
        line(50, 787, 50 + 795 * i / 4200, 787, cyan, 3)
        circle(50 + 795 * i / 4200, 787, 5, cyan)
        text(886, 787, "4.2", 17, light, False, True, "rm")
        text(986, 144, "%02d   /   06" % (k + 1), 21, cyan, False, True)
        text(
            982,
            207,
            [
                "间距目标 440 毫米",
                "只用关节反馈",
                "把偏差用在下一趟",
                "不改参数，换引擎",
                "恢复关节摩擦",
                "怎样复现实验",
            ][k],
            42,
            white,
            True,
        )
        tail = [
            "青线连接两个虚拟测点，橙色虚线标记中点目标。只考察固定躯干的双臂运动。",
            "位置、速度反馈经过一阶低通滤波。图中两条曲线分别表示高差和间距偏差的绝对值。",
            "每轮只使用上一趟记录修正前馈力矩。右图纵轴按对数排列。",
            "冻结第六轮的力矩表，换用官方 URDF 在 PyBullet 中积分。右图纵轴已放大。",
            "原关节摩擦和转子惯量下，位置误差下降，间距误差略增。这里没有抓握和接触力。",
            "数值来自仿真。影片按关节记录回放，未验证实机负载、碰撞或整机平衡。",
        ][k]
        text(47, 854, tail, 25, white)
        text(1542, 854, "SIM / SIM", 20, dim, False, True, "rm")
        if k == 0:
            label(986, 297, "腕端两个测点同步抬升、横移、返回。")
            for y, a, b in [
                (395, "横向行程", "172 mm"),
                (476, "抬升高度", "116 mm"),
                (557, "单次往返", "4.2 s"),
                (638, "控制周期", "1 ms"),
            ]:
                line(986, y - 40, 1534, y - 40)
                kv(y, a, b)
            text(986, 735, "测量线仅供观察，双手空载。", 23, yellow)
        elif k in (1, 3):
            label(986, 282, "全程双测点位置误差  /  均方根")
            value(
                365, ("%0.3f" if k == 1 else "%0.4f") % self.summary[model][arm]["tip_rms_mm"]
            )
            limit = 6 if k == 1 else 0.10
            assert np.max(traces) < limit
            curves(None, traces, i, limit, 2 if k == 1 else 3)
        elif k == 2:
            label(986, 278, "六轮迭代，记录同一条轨迹。")
            text(986, 346, "测点位置误差  /  均方根，mm", 22, light)
            trainchart([r["tip_rms_mm"] for r in self.train["runs"]], s)
        elif k == 4:
            label(986, 280, "MuJoCo 同时恢复原转子惯量")
            for x, labeltxt in [(986, "均方根 / mm"), (1350, "重力前馈"), (1538, "学习前馈")]:
                text(x, 372, labeltxt, 22, light, False, False, "lm" if x == 986 else "rm")
            for j, (a, key) in enumerate(
                [
                    ("测点位置", "tip_rms_mm"),
                    ("两手间距", "gap_rms_mm"),
                    ("两手高差", "z_rms_mm"),
                ]
            ):
                y = 443 + 76 * j
                line(986, y - 38, 1538, y - 38)
                text(986, y, a, 25, white)
                for xx, meth in [(1350, "gravity"), (1538, "ilc")]:
                    text(
                        xx,
                        y,
                        "%.4f" % self.summary["mj_native"][meth][key],
                        27,
                        (cyan if j != 1 else yellow) if meth == "ilc" else white,
                        False,
                        True,
                        "rm",
                    )
            text(986, 687, "两侧末端连杆加重 15% 后，", 22, light)
            text(
                986,
                728,
                "PyBullet 测点位置误差为 %.3f mm。"
                % self.summary["pb_heavy"]["ilc"]["tip_rms_mm"],
                23,
                white,
            )
        else:
            label(986, 280, "在源码目录安装依赖后依次运行")
            for j, (a, b) in enumerate(
                [
                    ("下载并校验模型", "python fetch_model.py"),
                    ("训练六轮，保存力矩表", "python learn.py"),
                    ("复核轨迹和参数，再跑两套引擎", "python verify.py"),
                ]
            ):
                y = 343 + j * 120
                text(986, y, a, 22, light)
                text(987, y + 47, "> " + b, 27, cyan, False, True)
                line(986, y + 83, 1538, y + 83)
            text(986, 745, "结果文件   run/verification.json", 23, white)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("run"))
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("双手移尺.mp4"))
    args = ap.parse_args()
    m = Movie(args.run)
    try:
        if args.preview:
            contact = Image.new("RGB", (1440, 1215))
            for k in range(6):
                im = m.frame(k, dur[k] * 0.645)
                im.save("shot%d.png" % k)
                contact.paste(
                    im.resize((720, 405), Image.Resampling.LANCZOS), (k % 2 * 720, k // 2 * 405)
                )
            contact.save("preview.png")
            return
        if args.out.exists():
            raise FileExistsError(args.out)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-threads",
            "3",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for k, seconds in enumerate(dur):
                for f in range(round(seconds * FPS)):
                    p.stdin.write(m.frame(k, f / FPS).tobytes())
                print("scene", k + 1, flush=True)
            p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError("Encoder exited with error")
    finally:
        m.scene.close()


if __name__ == "__main__":
    main()
