"""
section.py - Stage 2a: the 2D rib cross-section (x chordwise, z up, metres).

Pipeline:  raw Clark Y points -> level the flat bottom -> spline -> nose tip
           -> 45-degree inlet cut -> wall offset -> cavity -> validation.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from shapely.geometry import Polygon, LineString, box

from params import Params


# ---------------------------------------------------------------- 1. load --
def load_selig(path):
    """Selig format: header line, then x z pairs: TE -> upper -> nose -> lower -> TE."""
    rows = []
    with open(path) as f:
        next(f)                                   # skip the name line
        for line in f:
            a = line.split()
            if len(a) == 2:
                rows.append([float(a[0]), float(a[1])])
    return np.array(rows)


# ------------------------------------------------------- 2. spline helpers --
def fit_spline(pts):
    """Cubic spline through the points, parametrised by arc length s (NOT by x)."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return CubicSpline(s, pts, bc_type="natural"), s


def nose_param(spl, s_nodes, i_nose):
    """Parameter value of the foremost point (minimum x) near data index i_nose."""
    lo, hi = s_nodes[i_nose - 2], s_nodes[i_nose + 2]
    res = minimize_scalar(lambda s: spl(s)[0], bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-12})
    return res.x


# ------------------------------------------------- 3. level, scale, place --
def level_and_scale(raw, p):
    """
    Rotate so the flat lower surface is horizontal, scale so (nose tip -> TE midpoint)
    equals p.chord, and translate so nose tip is at x=0 and the flat bottom is at z=0.
    """
    i_le = int(np.argmin(raw[:, 0]))
    lower = raw[i_le:]
    m = lower[:, 0] >= p.flat_fit_from
    slope, _ = np.polyfit(lower[m, 0], lower[m, 1], 1)       # least-squares line
    alpha = np.arctan(slope)                                 # tilt of the flat bottom
    c, s = np.cos(-alpha), np.sin(-alpha)
    Rot = np.array([[c, -s], [s, c]])
    pts = raw @ Rot.T                                        # rotate by -alpha
    z0 = pts[i_le:][m, 1].mean()                             # height of the flat bottom now

    spl, s_nodes = fit_spline(pts)                           # find the nose tip precisely
    tip = spl(nose_param(spl, s_nodes, i_le))
    te_mid = 0.5 * (pts[0] + pts[-1])
    scale = p.chord / np.linalg.norm(te_mid - tip)

    pts_m = (pts - np.array([tip[0], z0])) * scale           # metres
    return pts_m, i_le, np.degrees(alpha)


# --------------------------------------------------------- 4. the section --
def build_section(p=Params()):
    raw = load_selig(p.airfoil_file)
    pts, i_le, alpha_deg = level_and_scale(raw, p)
    spl, s_nodes = fit_spline(pts)
    s_tip = nose_param(spl, s_nodes, i_le)
    s_end = s_nodes[-1]
    tip = spl(s_tip)

    # dense outline, TE(upper) -> nose -> TE(lower); shapely closes it with the TE face
    s_dense = np.linspace(0.0, s_end, p.n_dense)
    outline = Polygon(spl(s_dense))

    # ---- the 45-degree inlet cut -------------------------------------------
    th = np.radians(p.cut_angle_deg)
    d = np.array([np.cos(th), -np.sin(th)])        # along the cut: down & aft
    n = np.array([np.sin(th), np.cos(th)])         # normal to the cut, points to KEPT side
    L = 1.0                                        # "big" length for the half-plane [m]
    halfplane = Polygon([tip - d * L, tip + d * L, tip + d * L + n * L, tip - d * L + n * L])
    cut_line = LineString([tip - d * L, tip + d * L])
    clipped = outline.intersection(halfplane)      # profile with the lower-nose sliver removed

    # lower-skin start point p1: root of f(s) = n . (x(s) - tip) on the lower branch
    f = lambda s: float(n @ (spl(s) - tip))
    s_a = s_tip + 1e-5
    assert f(s_a) < 0 < f(s_end), "cut line does not cross the lower surface as expected"
    s_root = brentq(f, s_a, s_end, xtol=1e-14)
    p1 = spl(s_root)

    # ---- walls and cavity ---------------------------------------------------
    eroded = outline.buffer(-p.wall_t)             # inward offset by t (the whole outline)
    keep = box(-1, -1, p.cavity_end * p.chord, 1)  # cavity stops at the closure station
    cav = eroded.intersection(halfplane).intersection(keep)
    if cav.geom_type == "MultiPolygon":
        cav = max(cav.geoms, key=lambda g: g.area)
    material = clipped.difference(cav)             # skins + nose lips + solid rear

    # aperture = width of the OPEN mouth between the two inner lip faces. If it is <= 0 the
    # cut line only passes through wall material: the inlet is sealed, so refuse to continue.
    cv = np.array(cav.exterior.coords)
    front = cv[np.abs((cv - tip) @ n) < 1e-9]
    if len(front) < 2:
        raise ValueError("Inlet is closed: the cut only crosses wall material. "
                         "Use a shallower cut angle or thinner walls.")
    along = (front - tip) @ d
    aperture = along.max() - along.min()

    return dict(p=p, raw=raw, pts=pts, spl=spl, s_tip=s_tip, tip=tip, p1=p1,
                s_root=s_root, d=d, n=n, cut_line=cut_line, outline=outline,
                clipped=clipped, cavity=cav, material=material, alpha_deg=alpha_deg,
                i_le=i_le, aperture=aperture)
