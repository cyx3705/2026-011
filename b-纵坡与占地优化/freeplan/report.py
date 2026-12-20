"""Draw/export only the portions between the five cut lines. Grey tails are context."""

import csv
import json

import numpy as np
from shapely import GeometryCollection, convex_hull
from shapely.geometry import LineString, Point

from audit import Road, build, unpack
from core import RES, core
from layout import CUT, HALF, WIDTH, G, W, normal, unit

LABELS = {
    "same": "五重对称",
    "min": "解除对称",
    "keep30": "反向弯道间保留 30 m",
    "same30": "对称 · 保留 30 m",
    "blue0": "仅入口上抬",
    "onlyblue": "仅入口上抬 · 保留 30 m",
    "even": "外接方向间隔 72°",
    "direct": "直引道",
    "together": "环段等距",
}

# isort: split
# Import the parent experiment after layout has registered it.
from render import AMBER, BLUE, GRAY, GREEN, INK, TEXT, LineCollection, mesh, plt


def sections(o):
    _u, _b, _t, _a, _e, _d, _r, p, phi, _ = unpack(o)
    return (p - CUT * normal(phi)) * [-1, 1], unit(phi) * [-1, 1], normal(phi) * [-1, 1]


def trim(o):
    cuts, axis, _ = sections(o)
    roads = build(o)
    parts = {}
    for (i, f), v in roads.items():
        off = G + W * (f - 1) if f else HALF
        start = cuts[i] - axis[i] * off
        j = (i + (f or -1)) % 5
        end = cuts[j] + axis[j] * off
        l = LineString(v.xy)
        assert max(l.distance(Point(start)), l.distance(Point(end))) < 0.00001
        x, y = l.project(Point(start)), l.project(Point(end))
        assert 0 < x < y < v.s[-1]
        if f:
            assert x < v.marks[0][0] and y > v.marks[-1][1]
        s = np.r_[x, v.s[(v.s > x + 1e-6) & (v.s < y - 1e-6)], y]
        xy = np.column_stack([np.interp(s, v.s, col) for col in v.xy.T])
        z = np.interp(s, v.s, v.z)
        parts[i, f] = Road(xy, s - x, z, (), v.grade)
    hull = convex_hull(
        GeometryCollection(
            [LineString(r.xy).buffer(WIDTH / 2, cap_style=2, quad_segs=12) for r in parts.values()]
        )
    )
    assert abs(hull.area / 1e4 - o["metrics"]["hull"]) < 0.0003
    return roads, parts, hull


def sheet(ax, o, span, context=False):
    roads, parts, h = trim(o)
    c = (np.array(h.bounds[:2]) + h.bounds[2:]) / 2
    assert max(np.ptp(np.array(h.exterior.coords), axis=0)) < span - 8
    ax.set(
        xlim=(c[0] - span / 2, c[0] + span / 2),
        ylim=(c[1] - span / 2, c[1] + span / 2),
        aspect="equal",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f5f8fa")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.fill(*h.exterior.xy, facecolor="#d0ebe0", edgecolor=GREEN, ls="--", lw=1.35)
    scale = ax.get_position().width * ax.figure.get_figwidth() * 72 / span
    if context:
        for r in roads.values():
            ax.plot(*r.xy.T, color="#c3cfd6", lw=WIDTH * scale, zorder=1.1)
    seg = []
    lev = []
    col = []
    for (_, f), v in parts.items():
        z = (v.z[1:] + v.z[:-1]) / 2
        seg.extend(np.stack([v.xy[:-1], v.xy[1:]], axis=1))
        lev.extend(z)
        col.extend([GRAY if not f else (BLUE if v1 > 0.04 else AMBER) for v1 in z])
    order = np.argsort(lev)
    ax.add_collection(
        LineCollection(
            np.array(seg)[order],
            colors=np.array(col)[order],
            lw=WIDTH * scale,
            capstyle="round",
            zorder=2,
        )
    )
    cuts, axis, n = sections(o)
    for i in range(5):
        ax.plot(
            *(cuts[i] + np.array([-1, 1])[:, None] * axis[i] * (HALF + 5)).T,
            color=INK,
            lw=1.6,
            zorder=4,
        )
        if context:
            ax.text(
                *(cuts[i] - n[i] * 19),
                i,
                weight="bold",
                size=10,
                ha="center",
                va="center",
                color="white",
                bbox={"boxstyle": "circle", "fc": INK, "ec": "none", "pad": 0.3},
                zorder=5,
            )
    x, y = c + np.array([-0.45, -0.446]) * span
    ax.plot([x, x + 100], [y, y], color=INK, lw=2)
    ax.text(x + 50, y + 6, "100 m", ha="center", fontsize=9)
    return parts


def compare(data):
    fig = plt.figure(figsize=(16, 7.7))
    fig.text(
        0.036, 0.913, "只算立交主体，解除五重旋转对称后能省多少地？", fontsize=22, weight="bold"
    )
    fig.text(
        0.036,
        0.853,
        "同尺度    /    纵坡上限 3%    /    黑线为截面，外接引道已截去    /    绿色凸包包含全部内部空地",
        fontsize=12,
        color=TEXT,
    )
    for i, k in enumerate(["same", "min", "keep30"]):
        x = 0.036 + 0.32 * i
        o = data[k]
        m = o["metrics"]
        fig.text(x, 0.782, LABELS[k], fontsize=15, weight="bold")
        fig.text(x, 0.719, f"{m['hull']:.2f} ha", size=19, weight="bold", color=GREEN)
        fig.text(x + 0.112, 0.721, f"全程最大纵坡 {m['grade']:.3f}%", size=11, color=TEXT)
        sheet(fig.add_axes([x, 0.08, 0.29, 0.60]), o, 575)
    fig.text(
        0.036,
        0.033,
        "五岔反转皮纳维亚构型    /    20 条路径，70 次投影交叉。蓝色为上抬路段，橙色为地面或下沉路段，灰色为右转旁路。",
        size=11,
        color=TEXT,
    )
    fig.savefig(RES / "compare.png", dpi=135)
    plt.close(fig)


def detail(k, o):
    folder = RES / k
    folder.mkdir(exist_ok=True)
    u, _b, t, a, _e, d, _r, _p, _phi, _h = unpack(o)
    m = o["metrics"]
    fig = plt.figure(figsize=(14.5, 8.6))
    fig.text(0.04, 0.922, "五岔立交主体   /   " + LABELS[k], fontsize=21, weight="bold")
    fig.text(
        0.04,
        0.857,
        f"主体凸包  {m['hull']:.2f} ha      全程最大纵坡  {m['grade']:.3f}%      上下层路面高差  6 m      平面最小半径  {m['minradius']:.2f} m",
        fontsize=12,
        color=TEXT,
    )
    ax = fig.add_axes([0.035, 0.092, 0.511, 0.725])
    parts = sheet(ax, o, 630, True)
    fig.text(0.575, 0.767, "五处交叉平台的标高与接线方向", fontsize=14, weight="bold")
    for x, label in zip(
        [0.58, 0.643, 0.735, 0.826, 0.905], ["编号", "上层 / m", "下层 / m", "引道转角", "方向间隔"]
    ):
        fig.text(x, 0.702, label, size=10, color=TEXT)
    spacing = np.degrees(2 * u + o["hand"] * (np.roll(a, -1) - a))
    for i in range(5):
        for x, label in zip(
            [0.587, 0.654, 0.744, 0.828, 0.91],
            [
                i,
                f"+{6 - d[i]:.2f}",
                f"{-d[i]:.2f}",
                f"{np.degrees(a[i]):.1f}°",
                f"{spacing[i]:.1f}°",
            ],
        ):
            fig.text(x, 0.65 - i * 0.045, str(label), size=11.5)
    fig.text(0.573, 0.378, "各口 A2 路径的主体纵断面", size=13, weight="bold")
    ax = fig.add_axes([0.61, 0.135, 0.34, 0.19])
    for i, color in enumerate([BLUE, AMBER, GREEN, "#933c6c", INK]):
        v = parts[i, 3]
        ax.plot(v.s, v.z, label=str(i), c=color, lw=1.7)
    ax.set_xlabel("距入口截面的沿程距离 / m")
    ax.set_ylabel("标高 / m")
    ax.grid(axis="y", color="#e1eaf0")
    ax.legend(
        frameon=False, ncol=5, loc="upper right", fontsize=8.5, columnspacing=0.9, handlelength=1.5
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.04,
        0.036,
        "浅灰引道不计面积，仍复核接地纵坡。黑线标出五个截面。方向间隔按接线顺时针计至下一条，表中高程为交叉平台标高。",
        fontsize=10,
        color=TEXT,
    )
    fig.savefig(folder / "plan.png", dpi=130)
    plt.close(fig)
    mesh(folder, parts, {"sink": 3})
    cuts, _axis, _ = sections(o)
    with (folder / "arms.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "cut_X",
                "cut_Y",
                "terminal_heading_gap_deg",
                "upper_m",
                "lower_m",
                "reverse_tangent_m",
                "lead_turn_deg",
            ]
        )
        for i in range(5):
            w.writerow(
                [i, *np.round([*cuts[i], spacing[i], 6 - d[i], -d[i], t[i], np.degrees(a[i])], 5)]
            )
    np.savetxt(
        folder / "hull.csv",
        np.array(core(o).exterior.coords),
        delimiter=",",
        fmt="%.5f",
        header="x_m,y_m",
        comments="",
    )


if __name__ == "__main__":
    data = json.loads((RES / "best.json").read_text())
    compare(data)
    for k in ["min", "keep30", "onlyblue", "even", "blue0"]:
        detail(k, data[k])
    with (RES / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "description",
                "body_hull_ha",
                "peak_grade_percent",
                "crossings",
                "gap_m",
                "min_radius_m",
                "min_tangent_m",
                "max_lead_turn_deg",
                "full_hull_including_leads_ha",
            ]
        )
        for k, o in data.items():
            m = o["metrics"]
            u, b, t, a, *_ = unpack(o)
            w.writerow(
                [
                    k,
                    LABELS[k],
                    m["hull"],
                    m["grade"],
                    m["crossings"],
                    m["clearance"],
                    m["minradius"],
                    min(t),
                    max(np.degrees(a)),
                    m["full_hull"],
                ]
            )
