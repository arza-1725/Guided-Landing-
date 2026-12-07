"""plot_section.py - look at the section. Always LOOK before you trust the numbers."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from section import build_section
from params import Params


def draw(ax, S, unit=1000.0):
    """Draw material (grey), cavity (blue), cut line and key points. unit=1000 -> mm."""
    p = S["p"]
    mat = np.array(S["material"].exterior.coords) * unit
    cav = np.array(S["cavity"].exterior.coords) * unit
    ax.fill(mat[:, 0], mat[:, 1], color="0.75", ec="k", lw=0.8, label="wall material")
    ax.fill(cav[:, 0], cav[:, 1], color="#cfe5ff", ec="#1f5fa8", lw=0.8, label="cavity (air)")
    a, b = S["tip"] * unit, S["p1"] * unit
    ax.plot([a[0], b[0]], [a[1], b[1]], "r--", lw=1.2, label="45° cut (mouth)")
    ax.plot(*a, "ro", ms=4); ax.plot(*b, "ro", ms=4)
    ax.set_aspect("equal")


def main(p=Params()):
    S = build_section(p)

    fig, ax = plt.subplots(figsize=(13, 3.6))
    draw(ax, S)
    ax.axvline(p.cavity_end * p.chord * 1000, color="g", ls=":", lw=1, label=f"cavity closure ({p.cavity_end:.2f} c)")
    ax.set_xlabel("x [mm]  (nose tip at 0)"); ax.set_ylabel("z [mm]  (flat bottom at 0)")
    ax.set_title(f"Rib cross-section, c = {p.chord*1000:.0f} mm, wall = {p.wall_t*1000:.1f} mm  "
                 "(wall thickness and cavity closure are PLACEHOLDERS)")
    ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("section_full.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    draw(ax, S)
    ax.set_xlim(-2, 32); ax.set_ylim(-1, 24)
    tip, p1 = S["tip"] * 1000, S["p1"] * 1000
    ax.annotate("nose tip\n(upper lip)", tip, (tip[0] + 6, tip[1] + 5), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.annotate(f"lower skin starts\nx = {p1[0]:.1f} mm", p1, (p1[0] + 8, p1[1] + 7), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("z [mm]")
    ax.set_title("Nose / inlet region (zoom)"); ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("section_nose.png", dpi=150)


if __name__ == "__main__":
    main()
