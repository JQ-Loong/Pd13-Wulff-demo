"""Interactive teaching demo: carve an fcc Pd lattice into a Pd13 cluster.

This is a visualization of the Wulff idea, not a surface-energy calculation
or a prediction of the relaxed Pd13 ground state.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

if "--no-show" in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.cluster import Octahedron
from ase.cluster.wulff import wulff_construction
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull, HalfspaceIntersection


LATTICE_CONSTANT = 3.89  # Angstrom; used only to set a plausible visual scale.
SURFACE_ENERGIES = {"111": 1.00, "100": 1.10, "110": 1.30}
SURFACE_COLORS = {"111": "#e74c3c", "100": "#2e9d55", "110": "#2878c8"}
ATOM_COLOR = "#b8bec7"
ATOM_EDGE = "#505866"
CORE_COLOR = "#f4a340"
BACKGROUND = "#f7f8fa"


def surface_family_normals() -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return all symmetry-equivalent unit normals and their family energies."""
    normals: list[np.ndarray] = []
    families: list[str] = []

    for signs in itertools.product((-1, 1), repeat=3):
        normals.append(np.asarray(signs, dtype=float) / np.sqrt(3.0))
        families.append("111")

    for axis in range(3):
        for sign in (-1, 1):
            normal = np.zeros(3)
            normal[axis] = sign
            normals.append(normal)
            families.append("100")

    for zero_axis in range(3):
        other_axes = [axis for axis in range(3) if axis != zero_axis]
        for signs in itertools.product((-1, 1), repeat=2):
            normal = np.zeros(3)
            normal[other_axes] = signs
            normals.append(normal / np.sqrt(2.0))
            families.append("110")

    energies = np.asarray([SURFACE_ENERGIES[family] for family in families])
    return np.asarray(normals), families, energies


NORMALS, NORMAL_FAMILIES, NORMAL_ENERGIES = surface_family_normals()


def make_parent_lattice(max_index: int = 4) -> Atoms:
    """Build an origin-centred fcc point lattice using the parity definition."""
    integer_positions = [
        (i, j, k)
        for i in range(-max_index, max_index + 1)
        for j in range(-max_index, max_index + 1)
        for k in range(-max_index, max_index + 1)
        if (i + j + k) % 2 == 0
    ]
    positions = np.asarray(integer_positions, dtype=float) * (LATTICE_CONSTANT / 2.0)
    return Atoms("Pd" * len(positions), positions=positions)


def dimensionless_positions(atoms: Atoms) -> np.ndarray:
    return atoms.get_positions() / (LATTICE_CONSTANT / 2.0)


def wulff_metric(points: np.ndarray) -> np.ndarray:
    """Return the smallest Wulff scale at which each point is retained."""
    return np.max((points @ NORMALS.T) / NORMAL_ENERGIES, axis=1)


def threshold_for_atom_count(metrics: np.ndarray, target: int) -> float:
    """Find a symmetry-preserving threshold that contains exactly target atoms."""
    for threshold in np.unique(np.round(metrics, 10)):
        if int(np.count_nonzero(metrics <= threshold + 1e-9)) == target:
            return float(threshold)
    raise ValueError(f"No symmetric Wulff threshold produces exactly {target} atoms.")


def wulff_polyhedron(scale: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute vertices and triangular facets of the Wulff half-space intersection."""
    halfspaces = np.column_stack((NORMALS, -scale * NORMAL_ENERGIES))
    intersection = HalfspaceIntersection(halfspaces, np.zeros(3))
    vertices = intersection.intersections
    hull = ConvexHull(vertices)
    facet_families: list[str] = []
    for equation in hull.equations:
        normal = equation[:3]
        normal /= np.linalg.norm(normal)
        match = int(np.argmax(NORMALS @ normal))
        facet_families.append(NORMAL_FAMILIES[match])
    return vertices * (LATTICE_CONSTANT / 2.0), hull.simplices, facet_families


def plane_polygon(normal: np.ndarray, distance: float, bound: float) -> np.ndarray:
    """Intersect a plane with a cube and return its ordered polygon vertices."""
    corners = np.asarray(list(itertools.product((-bound, bound), repeat=3)), dtype=float)
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    for index, first in enumerate(corners):
        for second in corners[index + 1 :]:
            if np.count_nonzero(first != second) == 1:
                edges.append((first, second))

    points: list[np.ndarray] = []
    for first, second in edges:
        direction = second - first
        denominator = float(np.dot(normal, direction))
        if abs(denominator) < 1e-12:
            continue
        fraction = (distance - float(np.dot(normal, first))) / denominator
        if -1e-9 <= fraction <= 1.0 + 1e-9:
            point = first + fraction * direction
            if not any(np.linalg.norm(point - existing) < 1e-8 for existing in points):
                points.append(point)

    polygon = np.asarray(points)
    if len(polygon) < 3:
        raise ValueError("Plane does not intersect the plotting cube.")
    centre = polygon.mean(axis=0)
    helper = np.asarray([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, normal))) > 0.9:
        helper = np.asarray([0.0, 1.0, 0.0])
    basis_u = np.cross(normal, helper)
    basis_u /= np.linalg.norm(basis_u)
    basis_v = np.cross(normal, basis_u)
    angles = np.arctan2((polygon - centre) @ basis_v, (polygon - centre) @ basis_u)
    return polygon[np.argsort(angles)]


def build_pd13() -> tuple[Atoms, str, int]:
    """Build the requested Wulff cluster and use an exact fcc reference if needed."""
    requested = wulff_construction(
        "Pd",
        [(1, 1, 1), (1, 0, 0), (1, 1, 0)],
        [SURFACE_ENERGIES["111"], SURFACE_ENERGIES["100"], SURFACE_ENERGIES["110"]],
        13,
        "fcc",
        rounding="closest",
        latticeconstant=LATTICE_CONSTANT,
    )
    actual_count = len(requested)
    if actual_count == 13:
        requested.positions -= requested.get_center_of_mass()
        return requested, "ASE Wulff（目标 13，实际 13）", actual_count

    reference = Octahedron("Pd", length=3, cutoff=1, latticeconstant=LATTICE_CONSTANT)
    reference.positions -= reference.get_center_of_mass()
    return reference, f"fcc-Pd13 参考构型（Wulff 实际返回 {actual_count}）", actual_count


def classify_cluster_facets(atoms: Atoms) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Return outer-shell hull facets and identify the central atom."""
    positions = atoms.get_positions() - atoms.get_center_of_mass()
    core_index = int(np.argmin(np.linalg.norm(positions, axis=1)))
    shell_indices = np.asarray([i for i in range(len(atoms)) if i != core_index])
    shell = positions[shell_indices]
    hull = ConvexHull(shell)
    families: list[str] = []
    for equation in hull.equations:
        normal = equation[:3]
        normal /= np.linalg.norm(normal)
        match = int(np.argmax(NORMALS @ normal))
        families.append(NORMAL_FAMILIES[match])
    return shell, hull.simplices, families, core_index


class Pd13WulffDemo:
    STAGE_NAMES = ("同一个 fcc Pd 晶格", "按表面能放置晶面", "取半空间交集", "离散为 Pd13")

    def __init__(self) -> None:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        self.parent = make_parent_lattice()
        self.parent_xyz = self.parent.get_positions()
        self.parent_scaled = dimensionless_positions(self.parent)
        self.metrics = wulff_metric(self.parent_scaled)
        self.final_threshold = threshold_for_atom_count(self.metrics, 13)
        self.pd13, self.pd13_source, self.wulff_actual_count = build_pd13()

        self.stage = 0
        self.playing = False
        self.timeline = (
            [(0, 0.0)] * 12
            + [(1, 0.0)] * 16
            + [(2, 0.0)] * 16
            + [(3, float(value)) for value in np.linspace(0.0, 1.0, 38)]
            + [(3, 1.0)] * 18
        )

        self.figure = plt.figure(figsize=(11.5, 7.2), facecolor=BACKGROUND)
        self.figure.canvas.manager.set_window_title("Pd13 Wulff 构造概念演示")
        self.axis = self.figure.add_axes([0.04, 0.18, 0.68, 0.75], projection="3d")
        self.info_axis = self.figure.add_axes([0.75, 0.22, 0.23, 0.66])
        self.info_axis.axis("off")

        self.previous_button = Button(self.figure.add_axes([0.17, 0.055, 0.13, 0.06]), "上一步")
        self.play_button = Button(self.figure.add_axes([0.33, 0.055, 0.16, 0.06]), "播放")
        self.next_button = Button(self.figure.add_axes([0.52, 0.055, 0.13, 0.06]), "下一步")
        self.reset_button = Button(self.figure.add_axes([0.68, 0.055, 0.14, 0.06]), "重置视角")
        self.previous_button.on_clicked(self.previous_stage)
        self.play_button.on_clicked(self.toggle_play)
        self.next_button.on_clicked(self.next_stage)
        self.reset_button.on_clicked(self.reset_view)

        self.animation = FuncAnimation(
            self.figure,
            self.render_timeline,
            frames=range(len(self.timeline)),
            interval=90,
            repeat=True,
            blit=False,
            cache_frame_data=False,
        )
        self.animation.event_source.stop()
        self.draw_stage(0, 0.0)

    def configure_axis(self, _title: str, limit: float | None = None) -> None:
        self.axis.set_facecolor(BACKGROUND)
        self.axis.set_xlabel("x")
        self.axis.set_ylabel("y")
        self.axis.set_zlabel("z")
        if limit is None:
            limit = 4.7 * LATTICE_CONSTANT / 2.0
        self.axis.set_xlim(-limit, limit)
        self.axis.set_ylim(-limit, limit)
        self.axis.set_zlim(-limit, limit)
        self.axis.set_box_aspect((1, 1, 1))
        self.axis.view_init(elev=23, azim=38)
        self.axis.grid(False)
        for pane in (self.axis.xaxis.pane, self.axis.yaxis.pane, self.axis.zaxis.pane):
            pane.set_alpha(0.05)

    def reset_info(self, heading: str, body: str) -> None:
        self.info_axis.clear()
        self.info_axis.axis("off")
        self.info_axis.text(0.0, 0.98, heading, va="top", fontsize=14, fontweight="bold")
        self.info_axis.text(0.0, 0.88, body, va="top", fontsize=11.5, linespacing=1.6, wrap=True)

    def scatter_atoms(
        self,
        points: np.ndarray,
        *,
        size: float = 45,
        alpha: float = 0.8,
        color: str = ATOM_COLOR,
        depthshade: bool = True,
    ) -> None:
        if len(points) == 0:
            return
        self.axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            s=size,
            c=color,
            alpha=alpha,
            edgecolors=ATOM_EDGE,
            linewidths=0.35,
            depthshade=depthshade,
        )

    def add_wulff_surface(self, scale: float, alpha: float = 0.25) -> set[str]:
        vertices, simplices, families = wulff_polyhedron(scale)
        polygons = [vertices[simplex] for simplex in simplices]
        facecolors = [SURFACE_COLORS[family] for family in families]
        collection = Poly3DCollection(
            polygons,
            facecolors=facecolors,
            edgecolors="#40454d",
            linewidths=0.45,
            alpha=alpha,
        )
        self.axis.add_collection3d(collection)
        return set(families)

    def draw_parent(self) -> None:
        self.scatter_atoms(self.parent_xyz, size=30, alpha=0.72)
        self.configure_axis(self.STAGE_NAMES[0])
        self.reset_info(
            "步骤 1｜母体晶格",
            f"从同一个、连续延伸的 fcc Pd 晶格开始。\n\n"
            f"画面中共有 {len(self.parent)} 个示意原子。\n\n"
            "后面的 (111)、(100)、(110) 只是不同方向的切面，并不是三种 Pd 晶体。",
        )

    def draw_planes(self) -> None:
        self.scatter_atoms(self.parent_xyz, size=22, alpha=0.14)
        scale = 2.25
        bound = 4.3
        representative = {
            "111": np.asarray([1.0, 1.0, 1.0]) / np.sqrt(3.0),
            "100": np.asarray([1.0, 0.0, 0.0]),
            "110": np.asarray([1.0, 1.0, 0.0]) / np.sqrt(2.0),
        }
        for family, normal in representative.items():
            distance = scale * SURFACE_ENERGIES[family]
            polygon = plane_polygon(normal, distance, bound) * (LATTICE_CONSTANT / 2.0)
            collection = Poly3DCollection(
                [polygon],
                facecolors=SURFACE_COLORS[family],
                edgecolors=SURFACE_COLORS[family],
                linewidths=2.0,
                alpha=0.38,
            )
            self.axis.add_collection3d(collection)
            centre = polygon.mean(axis=0)
            self.axis.text(*centre, f"  {{{family}}}", color=SURFACE_COLORS[family], fontsize=11)

        self.configure_axis(self.STAGE_NAMES[1])
        legend = [
            Patch(color=SURFACE_COLORS[family], alpha=0.55, label=f"{{{family}}}  γ={energy:.2f}")
            for family, energy in SURFACE_ENERGIES.items()
        ]
        self.axis.legend(handles=legend, loc="upper left", framealpha=0.9)
        self.reset_info(
            "步骤 2｜Wulff 距离",
            "每族晶面到中心的距离满足：\n\n"
            "        d(hkl) ∝ γ(hkl)\n\n"
            "本 demo 使用归一化示意值：\n"
            "γ(111) = 1.00\nγ(100) = 1.10\nγ(110) = 1.30\n\n"
            "这些数值只用于解释几何关系，并非 DFT 或实验数据。",
        )

    def draw_intersection(self) -> None:
        scale = 2.5
        inside = self.metrics <= scale + 1e-9
        self.scatter_atoms(self.parent_xyz[~inside], size=16, alpha=0.035)
        self.scatter_atoms(self.parent_xyz[inside], size=50, alpha=0.92)
        active_families = self.add_wulff_surface(scale, alpha=0.30)
        self.configure_axis(self.STAGE_NAMES[2], limit=3.6 * LATTICE_CONSTANT / 2.0)
        active_text = "、".join(f"{{{family}}}" for family in ("111", "100", "110") if family in active_families)
        self.reset_info(
            "步骤 3｜保留公共区域",
            "把所有晶面以内的半空间取交集，得到连续 Wulff 多面体。\n\n"
            f"当前外露晶面：{active_text}\n\n"
            "较高能的 {110} 面位于包络之外，因此没有形成外露面。\n\n"
            "真正优化的是固定体积下的 Σ γ(i)A(i)，而不是机械地增加 (111) 面数量。",
        )

    def draw_cluster_hull(self, atoms: Atoms) -> None:
        shell, simplices, families, core_index = classify_cluster_facets(atoms)
        polygons = [shell[simplex] for simplex in simplices]
        collection = Poly3DCollection(
            polygons,
            facecolors=[SURFACE_COLORS.get(family, SURFACE_COLORS["110"]) for family in families],
            edgecolors="#424750",
            linewidths=1.0,
            alpha=0.42,
        )
        self.axis.add_collection3d(collection)
        positions = atoms.get_positions() - atoms.get_center_of_mass()
        mask = np.ones(len(atoms), dtype=bool)
        mask[core_index] = False
        self.scatter_atoms(positions[mask], size=190, alpha=1.0)
        self.scatter_atoms(positions[[core_index]], size=240, alpha=1.0, color=CORE_COLOR, depthshade=False)

    def draw_carving(self, progress: float) -> None:
        progress = float(np.clip(progress, 0.0, 1.0))
        start_threshold = 4.0
        threshold = start_threshold + (self.final_threshold - start_threshold) * progress
        inside = self.metrics <= threshold + 1e-9
        self.scatter_atoms(self.parent_xyz[~inside], size=14, alpha=0.025)

        if progress >= 0.999:
            self.draw_cluster_hull(self.pd13)
            retained = len(self.pd13)
            limit = 1.45 * LATTICE_CONSTANT
        else:
            self.scatter_atoms(self.parent_xyz[inside], size=62, alpha=0.95)
            self.add_wulff_surface(threshold, alpha=0.18)
            retained = int(np.count_nonzero(inside))
            limit = max(2.15 * LATTICE_CONSTANT, threshold * 1.45 * LATTICE_CONSTANT / 2.0)

        self.configure_axis(self.STAGE_NAMES[3], limit=limit)
        self.reset_info(
            "步骤 4｜原子化",
            f"随着 Wulff 包络缩小，包络外的格点被移除。\n\n"
            f"当前保留原子：{retained}\n"
            f"最终来源：{self.pd13_source}\n\n"
            "理想 fcc-Pd13：\n"
            "• 1 个中心原子\n• 12 个外壳原子\n"
            "• 8 个 {111} 三角微面\n• 6 个 {100} 方形微面\n\n"
            "原子数很小时，Wulff 只是\n"
            "初始构型思路；真实最低能结构\n"
            "仍需量化计算和结构优化。",
        )

    def draw_stage(self, stage: int, progress: float = 0.0) -> None:
        self.axis.clear()
        self.stage = int(stage)
        if self.stage == 0:
            self.draw_parent()
        elif self.stage == 1:
            self.draw_planes()
        elif self.stage == 2:
            self.draw_intersection()
        else:
            self.draw_carving(progress)
        self.figure.suptitle("Pd13 Wulff 构造：从 fcc 晶格到 13 原子", fontsize=18, fontweight="bold", y=0.975)
        self.figure.canvas.draw_idle()

    def render_timeline(self, frame_index: int):
        stage, progress = self.timeline[int(frame_index)]
        self.draw_stage(stage, progress)
        return ()

    def stop_playback(self) -> None:
        self.playing = False
        self.animation.event_source.stop()
        self.play_button.label.set_text("播放")

    def toggle_play(self, _event=None) -> None:
        if self.playing:
            self.stop_playback()
        else:
            self.playing = True
            self.play_button.label.set_text("暂停")
            self.animation.event_source.start()

    def previous_stage(self, _event=None) -> None:
        self.stop_playback()
        self.draw_stage(max(0, self.stage - 1), 1.0 if self.stage - 1 == 3 else 0.0)

    def next_stage(self, _event=None) -> None:
        self.stop_playback()
        next_stage = min(3, self.stage + 1)
        self.draw_stage(next_stage, 1.0 if next_stage == 3 else 0.0)

    def reset_view(self, _event=None) -> None:
        self.axis.view_init(elev=23, azim=38)
        self.figure.canvas.draw_idle()

    def save_gif(self, destination: Path, fps: int = 10) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.animation.save(destination, writer=PillowWriter(fps=fps), dpi=90)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pd13 Wulff 构造概念演示")
    parser.add_argument("--save-gif", type=Path, metavar="PATH", help="将完整过程导出为 GIF")
    parser.add_argument("--no-show", action="store_true", help="不打开交互窗口，适合自动导出或测试")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    demo = Pd13WulffDemo()
    print(f"ASE Wulff target=13, actual={demo.wulff_actual_count}")
    print(f"Final structure: {demo.pd13_source}")
    if args.save_gif:
        demo.save_gif(args.save_gif)
        print(f"Saved GIF: {args.save_gif.resolve()}")
    if args.no_show:
        plt.close(demo.figure)
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
