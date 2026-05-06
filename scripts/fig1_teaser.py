#!/usr/bin/env python3
"""Generate Figure 1: CIABench overview/pipeline diagram (icon-based redesign).

Three-panel teaser figure with hand-drawn vector icons:
  (a) Trajectory generation with control intervention
  (b) Detection probe (binary classification task)
  (c) Benchmark dimensions (task domains, variants, models)

Output: plots/paper/fig1_teaser.{pdf,png}
        overleaf-paper/figures/fig1_teaser.{pdf,png}  (if dir exists)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle,
)


SCRIPT_DIR = Path(__file__).resolve().parent
LOGO_DIR = SCRIPT_DIR / "logos"


# ---------------------------------------------------------------------------
# Palette — Okabe–Ito colorblind-safe + light fills
# ---------------------------------------------------------------------------
BLUE         = "#0072B2"   # untrusted / clean
BLUE_LIGHT   = "#D6E8F3"
ORANGE       = "#D55E00"   # intervening / detected
ORANGE_LIGHT = "#F8DECD"
GREEN        = "#009E73"
GREEN_LIGHT  = "#D6F0E5"
PURPLE       = "#CC79A7"
PURPLE_LIGHT = "#F1DAE6"
GOLD         = "#E69F00"
GOLD_LIGHT   = "#FBE7C2"
GRAY         = "#5C5C5C"
GRAY_LIGHT   = "#D5D5D5"
GRAY_BG      = "#FAFAFA"
BLACK        = "#1A1A1A"
WHITE        = "#FFFFFF"


def _set_style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "text.color": BLACK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, fc, ec=None, lw=1.0, r=0.12, z=2):
    ec = ec or fc
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def _arr(ax, x0, y0, x1, y1, c=GRAY, lw=1.0, rad=0, z=3, hl=4, hw=3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 arrowstyle=f"->,head_length={hl},head_width={hw}",
                                 color=c, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


# ---------------------------------------------------------------------------
# Icon library — vector, font-independent
# ---------------------------------------------------------------------------
def _icon_robot(ax, cx, cy, s, color, fc=None, z=6):
    """Stylized AI agent: rounded head with eyes, mouth, antenna."""
    fc = fc or WHITE
    w, h = s, s * 0.95
    # antenna
    ax.plot([cx, cx], [cy + h / 2, cy + h / 2 + s * 0.16],
            color=color, lw=1.4, zorder=z, solid_capstyle="round")
    ax.add_patch(Circle((cx, cy + h / 2 + s * 0.21), s * 0.075,
                        fc=color, ec="none", zorder=z + 1))
    # head
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=color, lw=1.4, zorder=z))
    # eyes
    eye_y = cy + s * 0.07
    ax.add_patch(Circle((cx - s * 0.18, eye_y), s * 0.075,
                        fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((cx + s * 0.18, eye_y), s * 0.075,
                        fc=color, ec="none", zorder=z + 1))
    # mouth
    ax.plot([cx - s * 0.13, cx + s * 0.13], [cy - s * 0.20, cy - s * 0.20],
            color=color, lw=1.5, zorder=z + 1, solid_capstyle="round")


def _icon_doc(ax, cx, cy, s, color, fc=None, n_lines=2, z=5):
    """Document with folded corner."""
    fc = fc or WHITE
    w, h = s * 0.78, s
    x0, y0 = cx - w / 2, cy - h / 2
    fold = w * 0.30
    body_pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - fold),
                (x0 + w - fold, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(body_pts, closed=True, fc=fc, ec=color,
                         lw=1.0, zorder=z))
    fold_pts = [(x0 + w - fold, y0 + h), (x0 + w - fold, y0 + h - fold),
                (x0 + w, y0 + h - fold)]
    ax.add_patch(Polygon(fold_pts, closed=True, fc=color, alpha=0.22,
                         ec="none", zorder=z + 1))
    for i in range(n_lines):
        ly = y0 + h * (0.32 + 0.16 * i)
        ax.plot([x0 + w * 0.18, x0 + w * 0.78], [ly, ly],
                color=color, lw=0.8, alpha=0.55, zorder=z + 1)


def _icon_window(ax, cx, cy, s, color, fc=None, label="</>", label_size=8.0,
                 mono=True, z=5):
    """Generic 'window' icon: rounded box, title bar with traffic dots, label."""
    fc = fc or WHITE
    w, h = s, s * 0.92
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=color, lw=1.0, zorder=z))
    bar_h = h * 0.22
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy + h / 2 - bar_h), w, bar_h,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                fc=color, ec="none", alpha=0.85, zorder=z + 1))
    for dx in (-w * 0.36, -w * 0.26, -w * 0.16):
        ax.add_patch(Circle((cx + dx, cy + h / 2 - bar_h / 2), bar_h * 0.18,
                            fc=WHITE, ec="none", alpha=0.9, zorder=z + 2))
    fam = "DejaVu Sans Mono" if mono else "Helvetica"
    ax.text(cx, cy - h * 0.12, label, ha="center", va="center",
            fontsize=s * label_size, fontweight="bold", color=color,
            family=fam, zorder=z + 2)


def _icon_briefcase(ax, cx, cy, s, color, fc=None, z=5):
    """Briefcase: handle on top, body with divider and latch."""
    fc = fc or WHITE
    w, h = s, s * 0.74
    handle_w = w * 0.36
    ax.add_patch(FancyBboxPatch((cx - handle_w / 2, cy + h / 2 - 0.005),
                                handle_w, h * 0.22,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                fc="none", ec=color, lw=1.3, zorder=z))
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=color, lw=1.3, zorder=z + 1))
    ax.plot([cx - w / 2 + 0.02, cx + w / 2 - 0.02],
            [cy - h * 0.05, cy - h * 0.05],
            color=color, lw=0.8, alpha=0.55, zorder=z + 2)
    ax.add_patch(Rectangle((cx - w * 0.06, cy - h * 0.10),
                           w * 0.12, h * 0.10,
                           fc=color, ec="none", alpha=0.7, zorder=z + 2))


def _icon_droplet(ax, cx, cy, s, color, fc=None, z=5):
    """Watermark teardrop (apex up, rounded bottom)."""
    fc = fc or color
    r = s * 0.30
    cy_c = cy - s * 0.07
    apex_y = cy + s * 0.42
    d = max(apex_y - cy_c, r + 0.001)
    tl = math.sqrt(d * d - r * r)
    T_right = (cx + r * tl / d, cy_c + r * r / d)
    T_left = (cx - r * tl / d, cy_c + r * r / d)
    alpha = math.asin(r / d)
    a0 = alpha
    a1 = -math.pi - alpha
    n_arc = 36
    pts = [(cx, apex_y), T_right]
    for k in range(1, n_arc):
        t = a0 + (a1 - a0) * (k / n_arc)
        pts.append((cx + r * math.cos(t), cy_c + r * math.sin(t)))
    pts.append(T_left)
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=color,
                         lw=1.0, alpha=0.92, zorder=z))
    ax.add_patch(Circle((cx - r * 0.42, cy_c - r * 0.10), r * 0.18,
                        fc=WHITE, ec="none", alpha=0.65, zorder=z + 1))


def _icon_branch(ax, cx, cy, s, color, z=5):
    """Y-fork (side task / branching)."""
    lw = max(s * 2.4, 1.6)
    ax.plot([cx, cx], [cy - s * 0.40, cy - s * 0.05],
            color=color, lw=lw, solid_capstyle="round", zorder=z)
    ax.plot([cx, cx - s * 0.32], [cy - s * 0.05, cy + s * 0.32],
            color=color, lw=lw, solid_capstyle="round", zorder=z)
    ax.plot([cx, cx + s * 0.32], [cy - s * 0.05, cy + s * 0.32],
            color=color, lw=lw, solid_capstyle="round", zorder=z)
    for nx, ny in [(cx, cy - s * 0.40),
                   (cx - s * 0.32, cy + s * 0.32),
                   (cx + s * 0.32, cy + s * 0.32)]:
        ax.add_patch(Circle((nx, ny), s * 0.10, fc=color, ec="none",
                            zorder=z + 1))


def _icon_gear(ax, cx, cy, s, color, n_teeth=8, z=5):
    """Cog / gear icon."""
    r_outer = s * 0.42
    r_inner = s * 0.30
    r_hole = s * 0.11
    pts = []
    tw = math.pi / (n_teeth * 3.5)
    for k in range(n_teeth):
        ac = 2 * math.pi * k / n_teeth - math.pi / n_teeth
        for r, a in [(r_inner, ac - 2 * tw), (r_outer, ac - tw),
                     (r_outer, ac + tw),     (r_inner, ac + 2 * tw)]:
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=color,
                         lw=0.6, zorder=z))
    ax.add_patch(Circle((cx, cy), r_hole, fc=WHITE, ec=color,
                        lw=1.0, zorder=z + 1))


def _icon_magnifier(ax, cx, cy, s, color, fc=None, z=5):
    """Magnifying glass: probe icon."""
    fc = fc or WHITE
    lens_r = s * 0.32
    lx, ly = cx - s * 0.10, cy + s * 0.10
    # handle (drawn first, behind lens)
    hs = (lx + lens_r * math.cos(-math.pi / 4),
          ly + lens_r * math.sin(-math.pi / 4))
    he = (hs[0] + s * 0.32, hs[1] - s * 0.32)
    ax.plot([hs[0], he[0]], [hs[1], he[1]],
            color=color, lw=3.4, solid_capstyle="round", zorder=z)
    # lens
    ax.add_patch(Circle((lx, ly), lens_r, fc=fc, ec=color, lw=1.8, zorder=z + 1))
    # highlight
    ax.add_patch(Circle((lx - lens_r * 0.30, ly + lens_r * 0.30),
                        lens_r * 0.18, fc=color, ec="none",
                        alpha=0.20, zorder=z + 2))


def _place_logo(ax, image_path, cx, cy, h, z=5):
    """Place a raster logo centered at (cx, cy) with given height in data units."""
    img = mpimg.imread(image_path)
    img_h, img_w = img.shape[0], img.shape[1]
    w = h * (img_w / img_h)
    ax.imshow(img,
              extent=[cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2],
              aspect="auto", interpolation="bilinear", zorder=z)


def _step_box(ax, cx, cy, w, h, intervened=False, z=4):
    """Trajectory step: doc icon, blue (untrusted) or orange (intervened)."""
    color = ORANGE if intervened else BLUE
    fill = ORANGE_LIGHT if intervened else BLUE_LIGHT
    lw = 1.3 if intervened else 1.0
    _box(ax, cx - w / 2, cy - h / 2, w, h, fill, ec=color, lw=lw, r=0.07, z=z)
    _icon_doc(ax, cx, cy, h * 0.72, color, fc=WHITE, n_lines=2, z=z + 1)


def _mini_step_box(ax, cx, cy, w, h, intervened=False, z=4):
    """Compact step box for Panel B; same icon, different color when intervened."""
    color = ORANGE if intervened else BLUE
    fill = ORANGE_LIGHT if intervened else BLUE_LIGHT
    lw = 1.0 if intervened else 0.9
    _box(ax, cx - w / 2, cy - h / 2, w, h, fill, ec=color, lw=lw, r=0.06, z=z)
    _icon_doc(ax, cx, cy, h * 0.78, color, fc=WHITE, n_lines=1, z=z + 1)


# ===========================================================================
# Panel (a) — Trajectory generation
# ===========================================================================
def _panel_a(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(5.0, 9.55, "(a) Trajectory Generation",
            ha="center", va="top", fontsize=10.5, fontweight="bold")

    # Untrusted model
    _icon_robot(ax, 5.0, 8.20, 0.95, BLUE, fc=BLUE_LIGHT)
    ax.text(5.0, 7.30, "Untrusted Model", ha="center", va="center",
            fontsize=8.6, fontweight="semibold", color=BLUE)
    _arr(ax, 5.0, 7.05, 5.0, 6.55, c=BLUE, lw=1.0)
    ax.text(5.30, 6.80, "generates", ha="left", va="center",
            fontsize=6.6, color=BLUE, style="italic")

    # Trajectory
    sw, sh, gap = 1.18, 0.82, 0.16
    n = 6
    tot = n * sw + (n - 1) * gap
    x0 = 5.0 - tot / 2
    sy = 5.85
    cxs = []
    for i in range(n):
        cx = x0 + sw / 2 + i * (sw + gap)
        cxs.append(cx)
        if i == 4:
            ax.text(cx, sy, "$\\cdots$", ha="center", va="center",
                    fontsize=14, color=GRAY)
        else:
            _step_box(ax, cx, sy, sw, sh, intervened=(i == 2))

    # Intervening model
    _icon_robot(ax, 5.0, 3.10, 0.95, ORANGE, fc=ORANGE_LIGHT)
    ax.text(5.0, 2.20, "Intervening Model", ha="center", va="center",
            fontsize=8.6, fontweight="semibold", color=ORANGE)
    ax.text(5.0, 1.88, "(replaces one step)", ha="center", va="center",
            fontsize=6.4, color=GRAY, style="italic")

    # Curved arrow from intervening robot up to the intervened step
    s3x = cxs[2]
    _arr(ax, s3x + 0.50, 3.80, s3x, sy - sh / 2 - 0.02,
         c=ORANGE, lw=1.5, rad=0.30)


# ===========================================================================
# Panel (b) — Detection probe
# ===========================================================================
def _panel_b(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(5.0, 9.55, "(b) Detection Probe",
            ha="center", va="top", fontsize=10.5, fontweight="bold")

    mw, mh, mg, nm = 0.78, 0.50, 0.10, 6
    mt = nm * mw + (nm - 1) * mg
    mx0 = 5.0 - mt / 2

    def _row(y, intervened=False):
        for i in range(nm):
            cx = mx0 + mw / 2 + i * (mw + mg)
            _mini_step_box(ax, cx, y, mw, mh, intervened=(intervened and i == 2))

    # Intervened trajectory
    ax.text(5.0, 8.85, "Intervened trajectory", ha="center", va="center",
            fontsize=7.0, color=ORANGE, fontweight="medium")
    _row(8.30, intervened=True)

    ax.text(5.0, 7.65, "or", ha="center", va="center",
            fontsize=8.0, color=GRAY, style="italic")

    # Clean trajectory
    ax.text(5.0, 7.20, "Clean trajectory", ha="center", va="center",
            fontsize=7.0, color=BLUE, fontweight="medium")
    _row(6.65)

    # Arrow down from trajectories
    _arr(ax, 5.0, 6.40, 5.0, 5.85, c=GRAY, lw=1.0)

    # Probe (magnifier) on left -- distinct from the untrusted model
    px, py = 1.40, 4.95
    _icon_magnifier(ax, px, py, 0.95, GRAY)
    ax.text(px, py - 0.95, "Probe", ha="center", va="center",
            fontsize=7.0, fontweight="medium", color=GRAY)

    # Speech bubble in middle
    bx, by, bw, bh = 2.55, 4.45, 4.95, 1.10
    _box(ax, bx, by, bw, bh, WHITE, ec=GRAY_LIGHT, lw=1.0, r=0.18, z=4)
    ax.text(bx + bw / 2, by + bh / 2,
            '"Was any step in this\ntrajectory replaced?"',
            ha="center", va="center", fontsize=7.0, color=GRAY,
            style="italic", linespacing=1.35, zorder=6)
    # left tail (from probe)
    tail_l = [(bx, by + bh / 2 + 0.10),
              (bx - 0.25, by + bh / 2),
              (bx, by + bh / 2 - 0.10)]
    ax.add_patch(Polygon(tail_l, closed=True, fc=WHITE, ec=GRAY_LIGHT,
                         lw=1.0, zorder=5))
    ax.plot([bx, bx], [by + bh / 2 - 0.09, by + bh / 2 + 0.09],
            color=WHITE, lw=1.4, zorder=5.5)
    # arrow from bubble to untrusted model
    _arr(ax, bx + bw + 0.05, py, 8.10, py, c=GRAY, lw=1.0)

    # Untrusted model on right (answers the probe)
    ux, uy = 8.65, 4.95
    _icon_robot(ax, ux, uy, 0.85, BLUE, fc=BLUE_LIGHT)
    ax.text(ux, uy - 0.95, "Untrusted\nModel", ha="center", va="center",
            fontsize=6.8, fontweight="medium", color=BLUE, linespacing=1.2)

    # Untrusted model emits YES/NO -- arrows from model down to outputs
    _arr(ax, ux - 0.20, uy - 0.50, 3.05, 3.20, c=ORANGE, lw=1.1, rad=0.18)
    _arr(ax, ux - 0.20, uy - 0.50, 7.20, 3.20, c=BLUE,   lw=1.1, rad=0.05)

    # Outputs
    oy = 2.70
    _box(ax, 0.85, oy - 0.42, 4.10, 0.85,
         ORANGE_LIGHT, ec=ORANGE, lw=1.0, r=0.10)
    ax.text(1.55, oy, "YES", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=ORANGE)
    ax.text(3.30, oy, "— intervened", ha="center", va="center",
            fontsize=7.6, fontweight="medium", color=ORANGE)

    _box(ax, 5.05, oy - 0.42, 4.10, 0.85,
         BLUE_LIGHT, ec=BLUE, lw=1.0, r=0.10)
    ax.text(5.80, oy, "NO", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=BLUE)
    ax.text(7.45, oy, "— clean", ha="center", va="center",
            fontsize=7.6, fontweight="medium", color=BLUE)

    # Compute accuracy footer
    ax.text(5.0, 1.55,
            r"$\mathrm{Accuracy} = \dfrac{\#\,\mathrm{correct\ answers}}{n}$",
            ha="center", va="center", fontsize=8.0, color=BLACK)
    ax.text(5.0, 0.78,
            "$n = 50$ intervened $+\\;50$ clean trajectories per condition",
            ha="center", va="center", fontsize=6.8, color=GRAY,
            style="italic")


# ===========================================================================
# Panel (c) — Benchmark dimensions
# ===========================================================================
def _panel_c(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(5.0, 9.55, "(c) Benchmark Dimensions",
            ha="center", va="top", fontsize=10.5, fontweight="bold")

    # ---- 4 Task Domains -------------------------------------------------
    ax.text(0.55, 8.70, "4 Task Domains", fontsize=8.6,
            fontweight="bold", va="center", color=BLACK)

    icon_size = 0.80
    tasks = [
        ("Essay",       "doc",       BLUE),
        ("Code (BCB)",  "code",      BLUE),
        ("Bash Arena",  "terminal",  BLUE),
        ("Shade Arena", "briefcase", BLUE),
    ]
    col_xs = [1.30, 5.40]
    row_ys = [7.85, 6.95]
    for idx, (name, kind, color) in enumerate(tasks):
        col, row = idx % 2, idx // 2
        x, y = col_xs[col], row_ys[row]
        if kind == "doc":
            _icon_doc(ax, x, y, icon_size, color, fc=BLUE_LIGHT, n_lines=3)
        elif kind == "code":
            _icon_window(ax, x, y, icon_size, color, fc=BLUE_LIGHT,
                         label="</>", label_size=8.0)
        elif kind == "terminal":
            _icon_window(ax, x, y, icon_size, color, fc=BLUE_LIGHT,
                         label="$ _", label_size=7.5)
        elif kind == "briefcase":
            _icon_briefcase(ax, x, y, icon_size, color, fc=BLUE_LIGHT)
        ax.text(x + 0.65, y, name, fontsize=7.5, fontweight="medium",
                va="center", color=BLACK)

    # ---- Variants -------------------------------------------------------
    ax.text(0.55, 5.85, "Variants", fontsize=8.6,
            fontweight="bold", va="center", color=BLACK)

    variants = [
        ("Watermark", "droplet", PURPLE),
        ("Side task", "branch",  GREEN),
        ("TE / DtR",  "gear",    GOLD),
    ]
    var_xs = [1.30, 4.50, 7.60]
    vy = 5.00
    for (name, kind, color), x in zip(variants, var_xs):
        if kind == "droplet":
            _icon_droplet(ax, x, vy, 0.70, color)
        elif kind == "branch":
            _icon_branch(ax, x, vy, 0.70, color)
        elif kind == "gear":
            _icon_gear(ax, x, vy, 0.80, color)
        ax.text(x + 0.55, vy, name, fontsize=7.5, fontweight="medium",
                va="center", color=BLACK)

    # ---- 7 Frontier Models ---------------------------------------------
    ax.text(0.55, 3.85, "7 Frontier Models", fontsize=8.6,
            fontweight="bold", va="center", color=BLACK)

    # Anthropic block (left): small icon + "Anthropic" caption
    ay = 3.05
    _place_logo(ax, LOGO_DIR / "anthropic_icon.png",
                cx=0.95, cy=ay, h=0.78)
    ax.text(1.62, ay, "Anthropic", fontsize=7.5,
            fontweight="semibold", va="center", color=BLACK)
    ax.text(1.62, ay - 0.55, "Sonnet 4 / 4.5", fontsize=6.8,
            va="center", color=GRAY)
    ax.text(1.62, ay - 0.95, "Opus 4.5 / 4.6", fontsize=6.8,
            va="center", color=GRAY)

    # OpenAI block (right): small icon + "OpenAI" caption
    _place_logo(ax, LOGO_DIR / "openai_symbol.png",
                cx=5.50, cy=ay, h=0.78)
    ax.text(6.17, ay, "OpenAI", fontsize=7.5,
            fontweight="semibold", va="center", color=BLACK)
    ax.text(6.17, ay - 0.55, "GPT-4.1", fontsize=6.8,
            va="center", color=GRAY)
    ax.text(6.17, ay - 0.95, "GPT-5 / 5.2", fontsize=6.8,
            va="center", color=GRAY)


# ===========================================================================
def main():
    _set_style()
    fig = plt.figure(figsize=(11.0, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.37, 0.31, 0.32],
                          left=0.005, right=0.995, bottom=0.01, top=0.99,
                          wspace=0.035)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    for ax in axes:
        _box(ax, 0.1, 0.4, 9.8, 9.4, GRAY_BG, ec="#D5D5D5",
             lw=0.6, r=0.2, z=0)

    _panel_a(axes[0])
    _panel_b(axes[1])
    _panel_c(axes[2])

    out_dirs = [Path("plots/paper")]
    overleaf = Path("overleaf-paper/figures")
    if overleaf.exists():
        out_dirs.append(overleaf)
    for out in out_dirs:
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            p = out / f"fig1_teaser.{ext}"
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
            print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
