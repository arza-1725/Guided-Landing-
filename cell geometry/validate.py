"""
validate.py - independent checks on the section. A script that merely runs proves nothing;
each check below compares the result against something computed a DIFFERENT way.
"""
import numpy as np
from shapely.geometry import Point
from section import build_section
from params import Params


def shoelace(xy):
    x, z = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def run(p=Params()):
    S = build_section(p)
    ok = []
    def check(name, passed, detail):
        ok.append(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # 1. data sanity (dataset in its ORIGINAL frame): thickness 11.7% near 30% chord?
    raw = S["raw"]; i = S["i_le"]
    up, lo = raw[: i + 1][::-1], raw[i:]
    xg = np.linspace(0.02, 0.98, 2000)
    th = np.interp(xg, up[:, 0], up[:, 1]) - np.interp(xg, lo[:, 0], lo[:, 1])
    check("Clark Y data: max thickness", abs(th.max() - 0.117) < 0.001,
          f"{100*th.max():.2f}% c at x/c = {xg[th.argmax()]:.3f} (expected ~11.7% near 0.28-0.30)")

    # 2. chord and TE
    pts = S["pts"]
    te_mid = 0.5 * (pts[0] + pts[-1])
    check("chord = nose tip -> TE midpoint", abs(np.linalg.norm(te_mid - S["tip"]) - p.chord) < 1e-9,
          f"{np.linalg.norm(te_mid - S['tip']):.6f} m")
    print(f"       flat bottom was tilted {S['alpha_deg']:.3f} deg in the raw data (levelled out)")
    print(f"       nose tip height above flat bottom: {1000*S['tip'][1]:.2f} mm "
          f"({100*S['tip'][1]/p.chord:.2f}% c);  TE thickness: {1000*np.linalg.norm(pts[0]-pts[-1]):.2f} mm")

    # 3. flat bottom: where does the lower surface become flat (within tol)?
    s_dense = np.linspace(S["s_tip"], S["spl"].x[-1], 20000)
    lower = S["spl"](s_dense)
    tol = p.flat_tol_c * p.chord
    bad = np.where(np.abs(lower[:, 1]) > tol)[0]
    x_flat = lower[bad.max(), 0] / p.chord
    check("flat bottom at z=0", np.abs(lower[lower[:, 0] > 0.3 * p.chord, 1]).max() < tol,
          f"flat to within {1000*tol:.2f} mm aft of x/c = {x_flat:.3f} (report says ~0.15)")

    # 4. polygon area: shapely vs shoelace
    a_sh, a_sl = S["outline"].area, shoelace(np.array(S["outline"].exterior.coords)[:-1])
    check("outline area (shapely vs shoelace)", abs(a_sh - a_sl) < 1e-12,
          f"{1e4*a_sh:.4f} cm^2 vs {1e4*a_sl:.4f} cm^2")

    # 5. mouth: root-finding vs polygon clipping (two independent methods)
    l_root = np.linalg.norm(S["p1"] - S["tip"])
    l_poly = S["outline"].intersection(S["cut_line"]).length
    check("mouth length (root-finding vs clipping)", abs(l_root - l_poly) < 1e-5,
          f"{1000*l_root:.4f} mm vs {1000*l_poly:.4f} mm")
    ap = S["aperture"]
    print(f"       lower skin starts at x = {1000*S['p1'][0]:.2f} mm ({100*S['p1'][0]/p.chord:.2f}% c); "
          f"open aperture between inner lip faces = {1000*ap:.2f} mm")

    # 6. wall thickness really is t everywhere along the cavity's skin-facing boundary
    ring = S["cavity"].exterior
    q = np.array([ring.interpolate(u, normalized=True).coords[0] for u in np.linspace(0, 1, 4000, endpoint=False)])
    on_cut = np.abs((q - S["tip"]) @ S["n"]) < 1e-7
    on_closure = q[:, 0] > p.cavity_end * p.chord - 1e-7
    dist = np.array([S["outline"].exterior.distance(__import__("shapely").geometry.Point(*pt))
                     for pt in q[~on_cut & ~on_closure]])
    check("wall thickness", abs(dist.min() - p.wall_t) < 1e-6 and abs(dist.max() - p.wall_t) < 5e-5,
          f"min {1000*dist.min():.4f} mm, max {1000*dist.max():.4f} mm (target {1000*p.wall_t:.3f} mm)")

    # 7. topology
    m = S["material"]
    check("shapes valid & simple", all(g.is_valid for g in (S["outline"], S["cavity"], m)) and
          m.geom_type == "Polygon" and len(m.interiors) == 0 and S["cavity"].geom_type == "Polygon",
          f"material = {m.geom_type} with {len(m.interiors)} holes (open C-shape expected)")
    check("area bookkeeping", abs(S["clipped"].area - m.area - S["cavity"].area) < 1e-12,
          f"clipped {1e4*S['clipped'].area:.4f} = material {1e4*m.area:.4f} + cavity {1e4*S['cavity'].area:.4f} cm^2")

    print("\nALL PASSED" if all(ok) else "\nSOME CHECKS FAILED")
    return S, all(ok)


if __name__ == "__main__":
    run()
