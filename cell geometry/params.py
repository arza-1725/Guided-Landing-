"""
params.py - every number the geometry depends on lives here.
All lengths are in METRES (OpenFOAM is SI; STL files carry no units).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    # ---- from your report -------------------------------------------------
    chord: float = 0.40              # [m] nose tip -> trailing edge
    airfoil_file: str = "data/clarky_selig.dat"

    # ---- from your description of the physical build ----------------------
    cut_angle_deg: float = 45.0      # inlet cut: starts at nose tip, slopes down & aft

    # ---- PLACEHOLDERS (my assumptions, NOT measured - change freely) ------
    wall_t: float = 0.001            # [m] skin thickness (rib thickness later)
    cavity_end: float = 0.90         # cavity closes at this fraction of the chord

    # ---- numerical settings (not geometry) --------------------------------
    flat_fit_from: float = 0.30      # fit the flat bottom using lower points aft of x/c
    flat_tol_c: float = 3e-4         # "flat" = within this fraction of chord (0.12 mm)
    n_dense: int = 4000              # points used to sample the spline
