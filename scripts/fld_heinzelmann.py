"""Forming limit diagram (FLD) of the DDACS dataset paper, for all FLD figures.

Replaces the parametric Dynaform/Keeler-Brazier FLD of 10_make_figures.py
(FLC0 = 0.344, risk band 0.0736, six zones) in the FLD plots only.

Source of the curve and borders: Fig. 4 of
    Heinzelmann, Baum, Riedmueller, Liewald, Weyrich, "A Comprehensive
    Benchmark Dataset for Sheet Metal Forming: Advancing Machine Learning
    and Surrogate Modelling in Process Simulations", MATEC Web Conf. 408,
    01090 (2025), doi:10.1051/matecconf/202540801090.
Curve values were read from the line data of that figure (C. Heinzel);
version used here: all borders meet at the origin, the two wrinkle zones are
merged. Only the interface differs from the extraction script
(integer zone ids, eps1/eps2 argument order of 10_make_figures.py, and an
explicit id for physically invalid pairs eps1 < eps2).

Conventions: true strain, eps1 = major, eps2 = minor, eps1 >= eps2 by
definition. FE ground truth always satisfies this; a model that predicts
the two principal strains as separate outputs can violate it. Such pairs
are NOT sorted: they get their own id INVALID and are counted separately.
"""
from __future__ import annotations

import numpy as np

# ---- limits (identical to the fld_zones.py) ----------------------
FLD0_ENG_PERCENT = 32.183                                  # fitted, +/-0.003
FLC0_TRUE = float(np.log1p(FLD0_ENG_PERCENT / 100.0))      # 0.27902
FLC_E2_ENG_PERCENT = np.arange(-30.0, 30.0 + 1e-9, 2.0)    # source polyline
RISK_OFFSET_TRUE = 0.05             # risk line = FLC - 0.05 (constant)
WRINKLE_SLOPE = -1.55               # wrinkle below eps1 = -1.55 eps2
THINNING_LIMIT = 0.02               # inadequate stretch: eps1 + eps2 < 0.02

FLC_POINTS_EXTRACTED = np.array([
    [-0.35667, 0.65548], [-0.32851, 0.62621], [-0.30110, 0.59728],
    [-0.27444, 0.56870], [-0.24846, 0.54056], [-0.22314, 0.51292],
    [-0.19845, 0.48582], [-0.17435, 0.45935], [-0.15082, 0.43358],
    [-0.12782, 0.40857], [-0.10536, 0.38440], [-0.08338, 0.36116],
    [-0.06187, 0.33891], [-0.04083, 0.31777], [-0.02020, 0.29778],
    [0.00000, 0.27903], [0.01981, 0.29056], [0.03922, 0.30148],
    [0.05827, 0.31177], [0.07696, 0.32145], [0.09532, 0.33056],
    [0.11333, 0.33910], [0.13103, 0.34708], [0.14842, 0.35452],
    [0.16551, 0.36142], [0.18232, 0.36779], [0.19886, 0.37366],
    [0.21511, 0.37903], [0.23111, 0.38389], [0.24686, 0.38828],
    [0.26236, 0.39219],
])


def flc_major_true(minor_true, fld0_eng_percent=FLD0_ENG_PERCENT):
    """Major true strain on the FLC. Defined by the source for minor true
    strain in [ln 0.7, ln 1.3] = [-0.357, 0.262]; extrapolated outside."""
    e2 = (np.exp(np.asarray(minor_true, dtype=float)) - 1.0) * 100.0
    e1 = np.where(e2 < 0.0,
                  fld0_eng_percent + e2 * (0.027254 * e2 - 1.1965),
                  fld0_eng_percent + e2 * (-0.008565 * e2 + 0.784854))
    return np.log1p(e1 / 100.0)


def flc_points():
    x = np.log1p(FLC_E2_ENG_PERCENT / 100.0)
    return x, flc_major_true(x)


# ---- zones ----------------------------------------------------------------
# Ids are fixed across both versions; the inadequate-stretch id is simply
# unused when the zone is off. Colours = manuscript / the colours.
INADEQUATE, WRINKLE, SAFE, RISK, CRACK, INVALID = 0, 1, 2, 3, 4, 5
ZONE_NAMES = ["inadequate stretch", "wrinkle", "safe", "risk of crack",
              "crack", "invalid ($\\varepsilon_1<\\varepsilon_2$)"]
ZONE_COLORS = ["#9e9e9e", "#f0a8e0", "#33dd33", "#ffff00", "#ff0000",
               "#000000"]


def zone_ids(with_inadequate: bool):
    """Zone ids shown in legends/statistics, in legend order."""
    ids = [WRINKLE, SAFE, RISK, CRACK]
    return ([INADEQUATE] + ids) if with_inadequate else ids


def classify(e1, e2, with_inadequate: bool = False):
    """Zone id per (eps1, eps2) pair, the inequalities; crack and
    risk of crack are applied last and win. Pairs with eps1 < eps2 are
    INVALID (no zone: the area below eps1 = eps2 is not admissible)."""
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    flc = flc_major_true(e2)
    z = np.full(e1.shape, SAFE, dtype=int)
    z[(e2 < 0.0) & (e1 < WRINKLE_SLOPE * e2)] = WRINKLE
    if with_inadequate:
        z[(e1 + e2 < THINNING_LIMIT) & (e1 >= WRINKLE_SLOPE * e2)] = INADEQUATE
    z[e1 > flc - RISK_OFFSET_TRUE] = RISK
    z[e1 > flc] = CRACK
    z[e1 < e2] = INVALID
    return z


# ---- drawing --------------------------------------------------------------
FILL_ALPHA = 0.25


def draw_background(ax, e2_lim, e1_lim, with_inadequate: bool = False,
                    lw: float = 3.2, flc_lw: float = 4.0):
    """Zone fills and borders, following the draw_fld(): fills at
    25 % opacity, each border in the colour of the zone above it, the area
    below eps1 = eps2 left white, FLC and risk line drawn only over the
    minor-strain range the source defines them on."""
    from matplotlib.patches import Polygon

    fx, fy = flc_points()
    x_left = min(e2_lim[0], fx[0]) - 0.05
    x_right = float(fx[-1])
    y_top = e1_lim[1] + 0.3
    half = THINNING_LIMIT / 2.0
    cx = THINNING_LIMIT / (1.0 + WRINKLE_SLOPE)          # -0.036364
    cy = WRINKLE_SLOPE * cx                              #  0.056364
    wr_end = (x_left, WRINKLE_SLOPE * x_left)
    flc = list(zip(fx, fy))
    risk = list(zip(fx, fy - RISK_OFFSET_TRUE))
    polys = {CRACK: flc + [(x_right, y_top), (fx[0], y_top)],
             RISK: flc + risk[::-1],
             WRINKLE: [(0.0, 0.0), wr_end, (x_left, x_left)]}
    if with_inadequate:
        polys[SAFE] = risk + [(x_right, x_right), (half, half), (cx, cy),
                              wr_end]
        polys[INADEQUATE] = [(0.0, 0.0), (half, half), (cx, cy)]
    else:
        polys[SAFE] = risk + [(x_right, x_right), (0.0, 0.0), wr_end]
    for zid, verts in polys.items():
        ax.add_patch(Polygon(verts, closed=True, facecolor=ZONE_COLORS[zid],
                             alpha=FILL_ALPHA, edgecolor="none", zorder=0))
    st = dict(lw=lw, solid_capstyle="projecting", zorder=3)
    ax.plot([0.0, x_left], [0.0, x_left], color=ZONE_COLORS[WRINKLE], **st)
    ax.plot([0.0, x_right], [0.0, x_right], color=ZONE_COLORS[SAFE], **st)
    ax.plot([0.0, x_left], [0.0, WRINKLE_SLOPE * x_left],
            color=ZONE_COLORS[SAFE], **st)
    if with_inadequate:
        ax.plot([half, cx], [half, cy], color=ZONE_COLORS[INADEQUATE], **st)
    ax.plot(fx, fy - RISK_OFFSET_TRUE, color=ZONE_COLORS[RISK], **st)
    ax.plot(fx, fy, color=ZONE_COLORS[CRACK], lw=flc_lw,
            solid_capstyle="projecting", zorder=3,
            label=f"crack FLC (FLC0={FLC0_TRUE:.3f})")
    ax.axvline(0.0, color="black", lw=0.6, alpha=0.6, zorder=2)


if __name__ == "__main__":
    dev = np.abs(flc_major_true(FLC_POINTS_EXTRACTED[:, 0])
                 - FLC_POINTS_EXTRACTED[:, 1]).max()
    print(f"FLC formula vs source points: max dev {dev:.1e}; "
          f"FLC0 = {FLC0_TRUE:.5f}")
