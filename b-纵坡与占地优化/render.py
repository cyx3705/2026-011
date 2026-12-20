"""Build static plan sheets and a lane surface mesh from validated runs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

from geometry import verify
from optimize import OUT, WIDTH, H
from run import replay

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

INK = "#112b40"
TEXT = "#344f64"
GRAY = "#8393a2"
BLUE = "#1262ba"
AMBER = "#c55519"
GREEN = "#007b68"
GRID = "#dde6ed"
mpl.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
    }
)
COLORS = LinearSegmentedColormap.from_list("height", [AMBER, "#cd8459", "#639bcc", BLUE])
LABEL = {
    ("circle", "blue"): "圆形 · 仅入口抬升",
    ("fold", "blue"): "内凹 · 仅入口抬升",
    ("circle", "split"): "圆形 · 上下分担",
    ("fold", "split"): "内凹 · 上下分担",
}


def read_runs():
    rows = json.loads((OUT / "trials.json").read_text())
    winners = {}
    for r in rows:
        key = r["cap"], r["shape"], r["level"]
        if key not in winners or r["area"] < winners[key]["area"]:
            winners[key] = r
    return winners


def mesh(folder, roads, row):
    folder.mkdir(exist_ok=True)
    with (
        (folder / "lanes.obj").open("w", encoding="ascii") as obj,
        (folder / "routes.csv").open("w", encoding="ascii", newline="") as f,
    ):
        obj.write("# local metres, Z up, road surfaces only\nmtllib lanes.mtl\n")
        writer = csv.writer(f)
        writer.writerow(["arm", "entry", "exit_arm", "station_m", "X_m", "Y_m", "Z_m"])
        offset = 1
        for (i, j), p in roads.items():
            s = np.linspace(0, p.s[-1], int(np.ceil(p.s[-1])) + 1)
            x, y, z = [np.interp(s, p.s, v) for v in [*p.xy.T, p.z]]
            dx, dy = np.gradient(x), np.gradient(y)
            a = WIDTH / 2 / np.hypot(dx, dy)
            obj.write(f"o arm{i}_A{j and 5 - j or 1}\n")
            mat = ""
            for n in range(len(s)):
                writer.writerow(
                    [i, 5 - j if j else 1, (i + (j or -1)) % 5]
                    + [f"{v[n]:.4f}" for v in [s, x, y, z]]
                )
                for sign in [1, -1]:
                    obj.write(
                        f"v {x[n] - sign * dy[n] * a[n]:.4f} {y[n] + sign * dx[n] * a[n]:.4f} {z[n]:.4f}\n"
                    )
                if n:
                    color = (
                        "bypass"
                        if not j
                        else ("upper" if z[n] > H * 0.5 - row["sink"] else "lower")
                    )
                    if color != mat:
                        mat = color
                        obj.write("usemtl " + mat + "\n")
                    obj.write(f"f {offset - 2} {offset - 1} {offset + 1} {offset}\n")
                offset += 2
    (folder / "lanes.mtl").write_text(
        "newmtl upper\nKd 0.07 0.38 0.73\nnewmtl lower\nKd 0.77 0.34 0.12\nnewmtl bypass\nKd 0.47 0.55 0.62\n"
    )


def draw_plan(ax, roads, row, lim):
    ax.set_aspect("equal")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim - 22, lim - 22)
    ax.set_facecolor("#f4f8fa")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    axes_width = ax.get_position().width * ax.figure.get_figwidth() * 72
    scale = axes_width / (2 * lim)
    seg = []
    height = []
    colors = []
    for (_, j), r in roads.items():
        vals = np.linspace(0, r.s[-1], int(r.s[-1] / 1.4) + 1)
        xy = np.array([np.interp(vals, r.s, v) for v in r.xy.T]).T
        z = np.interp(vals, r.s, r.z)
        seg.extend(np.stack([xy[:-1], xy[1:]], axis=1))
        height.extend(z[:-1])
        colors.extend(
            COLORS((z[:-1] + row["sink"]) / H) if j else [mpl.colors.to_rgba(GRAY)] * (len(z) - 1)
        )
    order = np.argsort(height)
    ax.add_collection(
        LineCollection(
            np.array(seg)[order], colors=np.array(colors)[order], lw=WIDTH * scale, capstyle="round"
        )
    )
    x, y = lim * 0.65, -lim * 0.89
    ax.plot([x, x + 100], [y, y], c=INK, lw=2)
    ax.text(x + 50, y + 13, "100 m", ha="center", fontsize=9)


def chart_style(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)


def sheet(winners, g):
    cases = [("circle", "blue"), ("fold", "blue"), ("fold", "split")]
    rows = [winners[g, *k] for k in cases]
    fig = plt.figure(figsize=(16, 10), facecolor="white")
    note = "   ·   反向弯道间预留 30 m" if rows[1].get("t_min") == 30 else ""
    fig.text(0.045, 0.938, "反转皮纳维亚构型   /   五岔立交方案比较" + note, size=21, weight="bold")
    fig.text(
        0.045,
        0.891,
        f"同尺度平面图      纵坡上限 {g:g}%      上下层路面高差 6 m      车道宽 3.5 m      含接地引道及中心区域",
        size=12,
        color=TEXT,
    )
    for x, label, c in [(0.715, "上跨", BLUE), (0.807, "下穿", AMBER), (0.895, "旁路", GRAY)]:
        fig.text(x, 0.925, "━  " + label, color=c, weight="bold", size=12)
    lim = max(r["extent"] for r in rows) + 28
    for ix, (r, k) in enumerate(zip(rows, cases)):
        d = replay(r)
        roads, actual = verify(d, g / 100)
        assert abs(actual["area"] - r["area"]) < 1e-5
        x = 0.045 + ix * 0.31
        fig.text(x, 0.83, f"0{ix + 1}    {LABEL[k]}", size=14, weight="bold")
        fig.text(
            x,
            0.795,
            f"包络 {r['area']:.2f} ha    凸包 {r['hull']:.2f} ha    宽约 {r['width']:.0f} m",
            size=11,
            color=TEXT,
        )
        ax = fig.add_axes([x, 0.312, 0.286, 0.462])
        draw_plan(ax, roads, r, lim)
        if ix > 0:
            mesh(OUT / f"{g:g}pct_{k[1]}", roads, r)
    p = roads[0, 3]
    ax = fig.add_axes([0.072, 0.098, 0.867, 0.14])
    chart_style(ax)
    end, start, finish = p.marks
    ax.axhline(0, c=GRAY, lw=1, ls="--")
    ax.plot(p.s, p.z, color=GREEN, lw=2.5)
    ax.set_xlim(0, p.s[-1])
    ax.set_ylim(-3.5, 6.4)
    ax.set_ylabel("高程 / m")
    ax.set_xlabel("沿程距离 / m", labelpad=8)
    ax.axvspan(end, start, color=BLUE, alpha=0.1)
    ax.fill_between(p.s, 0, p.z, color=GREEN, alpha=0.06)
    ax.text(
        (end + start) / 2,
        H - r["sink"] + 0.65,
        f"上跨  +{r['rise']:.2f} m",
        color=BLUE,
        ha="center",
    )
    ax.text((start + finish) / 2, 3.3, f"落坡 {finish - start:.1f} m", ha="center", color=GREEN)
    ax.text(0.69 * p.s[-1], 0.6, f"下穿  −{r['sink']:.2f} m", color=AMBER, ha="center")
    fig.text(
        0.045, 0.264, "03    从南口 A2 进岛，顺时针走三段后出岛的纵断面", size=13, weight="bold"
    )
    fig.text(
        0.95,
        0.26,
        "概念模型   /   纵横比例不同   /   高差未扣梁高",
        ha="right",
        color=GRAY,
        size=10,
    )
    fig.savefig(OUT / f"plan-{g:g}.png", dpi=145)
    plt.close(fig)


def tradeoff(winners):
    fig = plt.figure(figsize=(14, 6.5))
    fig.text(0.056, 0.89, "同一套车道连接，降低纵坡需要多少空间？", fontsize=21, weight="bold")
    fig.text(
        0.056,
        0.824,
        "五岔 · 20 条路径 · 每个点取两次搜索中经复核的较小包络方案",
        color=TEXT,
        fontsize=12,
    )
    grades = sorted({k[0] for k in winners})
    for i, (col, name) in enumerate(
        [("area", "含引道、分隔带和中心区的包络 / ha"), ("hull", "包住整座立交的最小凸多边形 / ha")]
    ):
        ax = fig.add_axes([0.065 + i * 0.495, 0.224, 0.40, 0.475])
        chart_style(ax)
        for j, (k, label) in enumerate(LABEL.items()):
            color = [GRAY, BLUE, AMBER, GREEN][j]
            values = [winners[g, *k][col] for g in grades]
            ax.plot(
                grades,
                values,
                ls="--" if k[0] == "circle" else "-",
                color=color,
                lw=2.2,
                marker=["o", "D", "s", "o"][j],
                ms=6,
                label=label,
            )
        ax.set_xticks(grades, [f"{q:g}%" for q in grades])
        ax.set_xlabel("纵坡上限", labelpad=10)
        ax.set_title(name, loc="left", size=13, pad=14, weight="bold")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
        ncol=4,
    )
    fig.savefig(OUT / "tradeoff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    OUT = parser.parse_args().output
    winners = read_runs()
    if len(winners) > 4:
        tradeoff(winners)
    for g in (3, 4):
        if (g, "circle", "blue") in winners:
            sheet(winners, g)
