"""Footprint plots and model export. All plots use the convex hull of the lane surfaces."""

import csv
import json

import numpy as np
from shapely import GeometryCollection, convex_hull
from shapely.geometry import LineString

from audit import build, unpack
from layout import WIDTH
from search import RES

names = {
    "sym_straight": "五重对称 · 直引道",
    "straight": "解除对称 · 直引道",
    "sym_compact": "五重对称 · 弯引道",
    "compact": "解除对称 · 弯引道",
    "bundled": "环段保持等距",
    "sym_floor": "五重对称 · 短切线",
    "floor": "放开切线长度",
    "extended": "扩大搜索范围",
    "extended30": "扩大范围 · 30 m 切线",
    "even": "接线方位间隔 72°",
    "blue": "只抬高入口",
    "sym_blue": "五重对称 · 只抬高入口",
    "gentle": "引道转角 ≤ 90°",
    "sym_gentle": "五重对称 · 引道转角 ≤ 90°",
}

# isort: split
# Import the parent experiment after layout has registered it.
from render import AMBER, BLUE, GRAY, GREEN, INK, TEXT, LineCollection, mesh, plt


def draw(ax, o, box, number=False):
    roads = build(o)
    hull = convex_hull(
        GeometryCollection(
            [LineString(v.xy).buffer(WIDTH / 2, cap_style=2, quad_segs=12) for v in roads.values()]
        )
    )
    assert abs(hull.area / 1e4 - o["metrics"]["hull"]) < 0.0001
    xy = np.array(hull.exterior.coords)
    c = (xy.max(axis=0) + xy.min(axis=0)) / 2
    ax.set(
        xlim=(c[0] - box / 2, c[0] + box / 2), ylim=(c[1] - box / 2, c[1] + box / 2), aspect="equal"
    )
    ax.set_facecolor("#f6f9fb")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.fill(*xy.T, facecolor="#d5eae3", edgecolor="#18846d", lw=1.25, ls=(0, (4, 3)))
    seg = []
    height = []
    colors = []
    for (_, j), r in roads.items():
        vals = np.linspace(0, r.s[-1], int(r.s[-1] / 1.8) + 1)
        coord = np.array([np.interp(vals, r.s, v) for v in r.xy.T]).T
        z = np.interp(vals, r.s, r.z)
        seg.extend(np.stack([coord[:-1], coord[1:]], axis=1))
        height.extend(z[:-1])
        colors.extend([GRAY if not j else (BLUE if status > 0.04 else AMBER) for status in z[:-1]])
    order = np.argsort(height)
    scale = ax.get_position().width * ax.figure.get_figwidth() * 72 / box
    ax.add_collection(
        LineCollection(
            np.array(seg)[order], colors=np.array(colors)[order], lw=WIDTH * scale, capstyle="round"
        )
    )
    if number:
        for i in range(5):
            center = (roads[i, 0].xy[0] + roads[(i - 3) % 5, 3].xy[-1]) / 2
            diag = roads[i, 0].xy[0] - roads[i, 0].xy[14]
            ax.text(
                *(center + diag / np.linalg.norm(diag) * 18),
                str(i),
                ha="center",
                va="center",
                weight="bold",
                color="white",
                size=10,
                bbox={"boxstyle": "circle", "edgecolor": "none", "facecolor": INK, "pad": 0.37},
            )
    x, y = c + np.array([-0.46, -0.46]) * box
    ax.plot([x, x + 100], [y, y], lw=2, color=INK)
    ax.text(x + 50, y + 6, "100 m", ha="center", fontsize=9)
    return roads


def compare(data, keys, filename, title):
    fig = plt.figure(figsize=(16, 7.4))
    fig.text(0.042, 0.91, title, fontsize=22, weight="bold")
    fig.text(
        0.042,
        0.855,
        "纵坡上限 3%    /    上下层路面相差 6 m    /    同一比例尺    /    绿色凸包包含全部内部空地",
        fontsize=12,
        color=TEXT,
    )
    for i, k in enumerate(keys):
        x = 0.042 + 0.315 * i
        row = data[k]
        m = row["metrics"]
        fig.text(x, 0.773, names[k], fontsize=14, weight="bold")
        fig.text(x, 0.718, f"{m['hull']:.2f} ha", fontsize=19, weight="bold", color=GREEN)
        fig.text(x + 0.108, 0.72, f"最大纵坡 {m['grade']:.3f}%", fontsize=11, color=TEXT)
        ax = fig.add_axes([x, 0.077, 0.29, 0.615])
        draw(ax, row, 840)
    fig.text(
        0.042,
        0.037,
        "静态线形试算    ·    蓝色为正高程，橙色为零高程或下沉，灰色为右转旁路。",
        size=11,
        color=TEXT,
    )
    fig.text(0.953, 0.037, "反转皮纳维亚构型     /     05", size=11, color=GRAY, ha="right")
    fig.savefig(RES / filename, dpi=135)
    plt.close(fig)


def detail(o, folder, title):
    m = o["metrics"]
    u, _b, t, a, e, d, r, _p, _phi, _h = unpack(o)
    fig = plt.figure(figsize=(14.5, 9))
    fig.text(0.04, 0.925, title, fontsize=20, weight="bold")
    fig.text(
        0.04,
        0.87,
        f"凸包 {m['hull']:.2f} ha    /    路面投影 {m['paved']:.2f} ha    /    最大纵坡 {m['grade']:.3f}%    /    20 条路径，70 次上跨或下穿，5 处右转合流",
        size=12,
        color=TEXT,
    )
    ax = fig.add_axes([0.036, 0.073, 0.485, 0.76])
    roads = draw(ax, o, 705, True)
    fig.text(0.555, 0.78, "五个接入口的方向和高程", weight="bold", size=15)
    for x, label in zip(
        [0.56, 0.62, 0.708, 0.802, 0.904], ["编号", "引道转角", "方位间隔", "上层 / m", "下层 / m"]
    ):
        fig.text(x, 0.727, label, size=11, color=TEXT)
    spacing = np.degrees(2 * u + o["hand"] * (np.roll(a, -1) - a))
    for i in range(5):
        for x, label in zip(
            [0.565, 0.622, 0.710, 0.807, 0.909],
            [
                i,
                f"{np.degrees(a[i]):.1f}°",
                f"{spacing[i]:.1f}°",
                f"+{6 - d[i]:.2f}",
                f"{-d[i]:.2f}",
            ],
        ):
            fig.text(x, 0.675 - i * 0.047, str(label), size=12)
    fig.text(0.554, 0.415, "从各入口 A2 进岛，行驶三段后出岛", size=13, weight="bold")
    ax = fig.add_axes([0.59, 0.158, 0.36, 0.21])
    for i, color in enumerate([BLUE, AMBER, GREEN, "#933c6c", INK]):
        v = roads[i, 3]
        ax.plot(v.s, v.z, label=str(i), c=color, lw=1.6)
    ax.set_xlabel("沿程距离 / m")
    ax.set_ylabel("标高 / m")
    ax.grid(axis="y", color="#e1eaf0")
    ax.legend(
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.26),
        fontsize=9,
        columnspacing=1,
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.text(
        0.04,
        0.047,
        "绿色为占地凸包   ·   方位间隔按当前接线向下一条接线顺时针计   ·   试算未计缓和曲线、横坡与梁高",
        color=TEXT,
        fontsize=10,
    )
    fig.savefig(folder / "plan.png", dpi=130)
    plt.close(fig)
    mesh(folder, roads, {"sink": 3})
    with (folder / "arms.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "arm",
                "rotation_to_next_deg",
                "road_turn_deg",
                "outside_spacing_deg",
                "upper_m",
                "lower_m",
                "tangent_m",
                "turn_radius_m",
                "terminal_straight_m",
            ]
        )
        for i in range(5):
            w.writerow(
                [
                    i,
                    *np.round(
                        [
                            np.degrees(u[i]) * 2,
                            np.degrees(a[i]),
                            spacing[i],
                            6 - d[i],
                            -d[i],
                            t[i],
                            r[i],
                            e[i],
                        ],
                        5,
                    ),
                ]
            )


if __name__ == "__main__":
    data = json.loads((RES / "solutions.json").read_text())
    best = min((k for k, o in data.items() if o), key=lambda k: data[k]["metrics"]["hull"])
    compare(
        data,
        ["sym_compact", "compact", best],
        "compare.png",
        "五岔立交   /   固定连接关系，解除旋转对称",
    )
    compare(data, ["sym_straight", "straight", "even"], "controls.png", "接线条件对占地的影响")
    for k in {best, "compact", "even", "blue", "gentle"}:
        folder = RES / k
        folder.mkdir(exist_ok=True)
        detail(data[k], folder, "五岔立交    /    " + names[k])
    with (RES / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "description",
                "core_tangent_min",
                "approach_turn_max_deg",
                "min_exit_spacing_deg",
                *data["compact"]["metrics"],
            ]
        )
        for k, o in data.items():
            if o:
                u, b, t, a, *_ = unpack(o)
                w.writerow(
                    [
                        k,
                        names[k],
                        min(t),
                        np.degrees(max(a)),
                        np.degrees(min(2 * u + o["hand"] * (np.roll(a, -1) - a))),
                        *o["metrics"].values(),
                    ]
                )
