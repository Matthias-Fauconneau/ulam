#!/usr/bin/env python3
"""Generate TWO separate A4 PDFs for the ZERO-CUT full-A4 origami duck (examples/origami_canard_a4.ulam):

  1. examples/origami_canard_a4_pattern.pdf
       Full edge-to-edge A4 (210 x 297 mm) crease pattern — NO cutting, NO glue, NO scraps!
       Every fold coordinate matches examples/origami_canard_a4.ulam exactly.
  2. examples/origami_canard_a4_instructions.pdf
       Separate A4 step-by-step folding guide with 6 vector diagrams.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

# --- Exact ISO A4 Dimensions & Model Mapping (1.0 unit = 210 mm) ---
A4_W = 210.0
A4_H = 297.0
MM_TO_IN = 1.0 / 25.4
UNIT_MM = 210.0

HALF_L = 297.0 / 420.0   # 0.70714286
X_GATE = 0.25            # 52.5 mm from center (exact quarter-width gate fold)

Z_TAIL = -0.44
Z_NECK = 0.16
Z_HEAD = 0.40
Z_BILL = 0.56

# Colors
YELLOW_BODY = "#FFE27A"
YELLOW_HI = "#FFEC9E"
YELLOW_WING = "#F7CB4D"
ORANGE_BILL = "#FF9E44"
VALLEY_BLUE = "#1D5FBF"
MOUNTAIN_RED = "#C8431B"
TEXT_DARK = "#1E1C19"
TEXT_MUTED = "#5F594D"
CARD_BG = "#FAF8F2"
CARD_BORDER = "#DFD8C8"


def z_to_y_mm(z: float) -> float:
    """Map z in [-HALF_L, +HALF_L] to A4 Y in [0, 297 mm] (tail at top, bill at bottom)."""
    return (HALF_L - z) * UNIT_MM


def x_to_x_mm(x: float) -> float:
    """Map x in [-0.5, +0.5] to A4 X in [0, 210 mm]."""
    return (x + 0.5) * UNIT_MM


def new_a4_fig():
    fig = plt.figure(figsize=(A4_W * MM_TO_IN, A4_H * MM_TO_IN), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_W)
    ax.set_ylim(0.0, A4_H)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def draw_fold(ax, p0, p1, kind: str, lw: float = 2.0):
    if kind == "valley":
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=VALLEY_BLUE, ls=(0, (6, 3.5)), lw=lw, solid_capstyle="round", zorder=4)
    else:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=MOUNTAIN_RED, ls=(0, (8, 3, 1.5, 3)), lw=lw, solid_capstyle="round", zorder=4)


def generate_pattern_pdf(out_path: Path):
    """Full edge-to-edge 210 x 297 mm A4 crease pattern (ZERO cut lines!)."""
    with PdfPages(out_path) as pdf:
        pdf.infodict()["Title"] = "Canard A4 sans découpe — Patron pleine feuille (210 × 297 mm)"
        fig, ax = new_a4_fig()

        y_tail = z_to_y_mm(Z_TAIL)   # ~240.9 mm from bottom (56.1 mm from top)
        y_neck = z_to_y_mm(Z_NECK)   # ~114.9 mm from bottom
        y_head = z_to_y_mm(Z_HEAD)   # ~64.5 mm from bottom
        y_bill = z_to_y_mm(Z_BILL)   # ~30.9 mm from bottom

        x_left = x_to_x_mm(-X_GATE)  # 52.5 mm
        x_mid = x_to_x_mm(0.0)       # 105.0 mm
        x_right = x_to_x_mm(X_GATE)  # 157.5 mm

        # Full-bleed color bands covering 100% of the 210 x 297 mm A4 sheet
        ax.add_patch(Rectangle((0.0, y_tail), A4_W, A4_H - y_tail, facecolor=YELLOW_HI, edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((0.0, y_neck), A4_W, y_tail - y_neck, facecolor=YELLOW_BODY, edgecolor="none", zorder=0))
        # Slightly warmer tint on the outer wing gate-fold strips
        ax.add_patch(Rectangle((0.0, y_neck), x_left, y_tail - y_neck, facecolor=YELLOW_WING, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((x_right, y_neck), A4_W - x_right, y_tail - y_neck, facecolor=YELLOW_WING, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((0.0, y_head), A4_W, y_neck - y_head, facecolor=YELLOW_HI, edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((0.0, y_bill), A4_W, y_head - y_bill, facecolor=YELLOW_BODY, edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((0.0, 0.0), A4_W, y_bill, facecolor=ORANGE_BILL, edgecolor="none", zorder=0))

        # --- Longitudinal fold lines (full height 0 -> 297 mm) ---
        draw_fold(ax, (x_left, 0.0), (x_left, A4_H), "valley", lw=2.1)
        draw_fold(ax, (x_mid, 0.0), (x_mid, A4_H), "valley", lw=2.3)
        draw_fold(ax, (x_right, 0.0), (x_right, A4_H), "valley", lw=2.1)

        # --- Transverse fold lines (full width 0 -> 210 mm) ---
        draw_fold(ax, (0.0, y_tail), (A4_W, y_tail), "mountain", lw=2.1)
        draw_fold(ax, (0.0, y_neck), (A4_W, y_neck), "valley", lw=2.2)
        draw_fold(ax, (0.0, y_head), (A4_W, y_head), "mountain", lw=2.1)
        draw_fold(ax, (0.0, y_bill), (A4_W, y_bill), "mountain", lw=1.9)

        # --- Clean edge-aligned fold labels (no clutter, still reads cleanly after folding!) ---
        badge = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.86)
        ax.text(x_mid, 276.0, "CANARD A4 — 100 % FEUILLE ENTIÈRE (AUCUNE DÉCOUPE)",
                ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEXT_DARK, bbox=badge, zorder=5)
        ax.text(x_mid, 266.0, "① Plis bleus : vallée (vers soi)   •   ② Plis rouges : montagne (vers l'arrière)",
                ha="center", va="center", fontsize=8.3, color=TEXT_MUTED, bbox=badge, zorder=5)

        ax.text(x_mid, y_tail + 4.5, f"⑤ QUEUE ({A4_H - y_tail:.0f} mm du bord haut) — pli montagne ↑",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=MOUNTAIN_RED, bbox=badge, zorder=5)
        ax.text(26.25, 0.5 * (y_tail + y_neck), "① AILE\n(52,5 mm)",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7A5200", zorder=5)
        ax.text(183.75, 0.5 * (y_tail + y_neck), "① AILE\n(52,5 mm)",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7A5200", zorder=5)
        ax.text(x_mid, 0.5 * (y_tail + y_neck), "CORPS DU CANARD\n\n② Axe central (105 mm)",
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_DARK, bbox=badge, zorder=5)

        ax.text(x_mid, y_neck + 4.5, f"③ COU ({A4_H - y_neck:.0f} mm du bord haut) — pli vallée ↑",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=VALLEY_BLUE, bbox=badge, zorder=5)
        ax.text(x_mid, 0.5 * (y_neck + y_head), "COU COURT & LARGE",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color="#7A5200", bbox=badge, zorder=5)

        ax.text(x_mid, y_head + 4.5, f"④ TÊTE ({A4_H - y_head:.0f} mm du bord haut) — pli montagne →",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=MOUNTAIN_RED, bbox=badge, zorder=5)
        ax.text(x_mid, 0.5 * (y_head + y_bill), "TÊTE ARRONDIE",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=TEXT_DARK, bbox=badge, zorder=5)

        ax.text(x_mid, y_bill + 4.0, f"④b BEC ({A4_H - y_bill:.0f} mm du bord haut)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=MOUNTAIN_RED, bbox=badge, zorder=5)
        ax.text(x_mid, 0.5 * y_bill, "LARGE BEC PLAT ORANGE (bord inférieur A4)",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color="#6B2B00", zorder=5)

        # Tiny longitudinal dimension labels along the bottom edge
        for x_pos, label in [(x_left, "52,5 mm"), (x_mid, "105 mm"), (x_right, "157,5 mm")]:
            ax.text(x_pos, 4.0, label, ha="center", va="bottom", fontsize=6.6, color="#6B2B00",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72), zorder=5)

        pdf.savefig(fig)
        plt.close(fig)


def step_card(ax, x0, y0, w, h, num: int, title: str, text: str):
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor=CARD_BG, edgecolor=CARD_BORDER, lw=1.0))
    ax.text(x0 + 5.0, y0 + h - 7.5, f"{num}. {title}", fontsize=10.5, fontweight="bold", color=TEXT_DARK, va="center")
    ax.text(x0 + 5.0, y0 + 5.5, text, fontsize=7.9, color=TEXT_MUTED, va="bottom", ha="left", linespacing=1.35)


def generate_instructions_pdf(out_path: Path):
    """Separate A4 instructions PDF for the zero-cut full-sheet duck."""
    with PdfPages(out_path) as pdf:
        pdf.infodict()["Title"] = "Canard A4 sans découpe — Instructions de pliage"
        fig, ax = new_a4_fig()

        ax.text(A4_W / 2.0, 280.0, "CANARD A4 SANS DÉCOUPE — GUIDE", ha="center", va="center",
                fontsize=18, fontweight="bold", color=TEXT_DARK)
        ax.text(A4_W / 2.0, 271.5, "100 % feuille A4 entière (210 × 297 mm) • Aucun ciseau, aucune colle",
                ha="center", va="center", fontsize=10.0, color=TEXT_MUTED)
        ax.plot([18.0, A4_W - 18.0], [264.0, 264.0], color=CARD_BORDER, lw=1.0)

        mx, gx = 18.0, 8.0
        cw = (A4_W - 2.0 * mx - gx) / 2.0
        ch = 64.0
        ys = [190.0, 118.0, 46.0]

        # Step 1: Gate fold ("pli armoire")
        x0, y0 = mx, ys[0]
        step_card(ax, x0, y0, cw, ch, 1, "Pli armoire (largeur / 4)",
                  "Rabattez les deux bords longs (gauche\net droite) vers l'axe central (105 mm).\nVous obtenez une bande de 105 × 297 mm.")
        cx, cy = x0 + cw / 2.0, y0 + 35.0
        ax.add_patch(Rectangle((cx - 18, cy - 11), 36, 22, facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Rectangle((cx - 18, cy - 11), 36, 3.2, facecolor=ORANGE_BILL, edgecolor="none"))
        ax.plot([cx - 9, cx - 9], [cy - 11, cy + 11], color=VALLEY_BLUE, ls=(0, (4, 2.5)), lw=1.2)
        ax.plot([cx + 9, cx + 9], [cy - 11, cy + 11], color=VALLEY_BLUE, ls=(0, (4, 2.5)), lw=1.2)
        ax.plot([cx, cx], [cy - 11, cy + 11], color=VALLEY_BLUE, ls=(0, (4, 2.5)), lw=1.0, alpha=0.6)
        ax.annotate("", xy=(cx - 1, cy), xytext=(cx - 17, cy), arrowprops=dict(arrowstyle="->", color=VALLEY_BLUE, lw=1.2))
        ax.annotate("", xy=(cx + 1, cy), xytext=(cx + 17, cy), arrowprops=dict(arrowstyle="->", color=VALLEY_BLUE, lw=1.2))

        # Step 2: Fold in half along spine
        x0, y0 = mx + cw + gx, ys[0]
        step_card(ax, x0, y0, cw, ch, 2, "Plier en deux (profil)",
                  "Pliez la bande en deux le long de l'axe\ncentral (ligne bleue), bord orange vers\nl'extérieur. Gardez une légère ouverture.")
        cx, cy = x0 + cw / 2.0, y0 + 35.0
        ax.add_patch(Rectangle((cx - 26, cy - 6), 52, 12, facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.1))
        ax.add_patch(Rectangle((cx - 26, cy - 6), 8, 12, facecolor=ORANGE_BILL, edgecolor=TEXT_DARK, lw=0.8))
        ax.plot([cx - 11, cx - 11], [cy - 6, cy + 6], color=MOUNTAIN_RED, ls=(0, (5, 2, 1, 2)), lw=1.2)
        ax.plot([cx + 4, cx + 4], [cy - 6, cy + 6], color=VALLEY_BLUE, ls=(0, (4, 2.5)), lw=1.2)
        ax.plot([cx + 17, cx + 17], [cy - 6, cy + 6], color=MOUNTAIN_RED, ls=(0, (5, 2, 1, 2)), lw=1.2)

        # Step 3: Raise the short neck
        x0, y0 = mx, ys[1]
        step_card(ax, x0, y0, cw, ch, 3, "Relever le cou court",
                  "Au repère ③ COU (182 mm du bord haut),\npliez toute la partie avant vers le haut\n(~64°) pour dresser le poitrail.")
        cx, cy = x0 + cw / 2.0, y0 + 33.0
        ax.add_patch(Polygon([(cx - 4, cy - 9), (cx + 25, cy - 9), (cx + 25, cy + 2), (cx - 4, cy + 2)], facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 4, cy - 9), (cx - 17, cy + 12), (cx - 8, cy + 16), (cx - 4, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 17, cy + 12), (cx - 8, cy + 16), (cx - 11, cy + 18), (cx - 19, cy + 14)], facecolor=ORANGE_BILL, edgecolor=TEXT_DARK, lw=0.8))

        # Step 4: Forward head & wide flat bill
        x0, y0 = mx + cw + gx, ys[1]
        step_card(ax, x0, y0, cw, ch, 4, "Tête & large bec plat",
                  "Au repère ④ TÊTE (232 mm), rabattez la\ntête à l'horizontale vers l'avant.\nInclinez légèrement le bec orange au ④b.")
        cx, cy = x0 + cw / 2.0, y0 + 33.0
        ax.add_patch(Polygon([(cx - 4, cy - 9), (cx + 24, cy - 9), (cx + 24, cy + 2), (cx - 4, cy + 2)], facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 4, cy - 9), (cx - 9, cy + 12), (cx - 21, cy + 11), (cx - 21, cy + 4), (cx - 4, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 21, cy + 11), (cx - 27, cy + 9.5), (cx - 27, cy + 3), (cx - 21, cy + 4)], facecolor=ORANGE_BILL, edgecolor=TEXT_DARK, lw=0.9))

        # Step 5: Lift the tail
        x0, y0 = mx, ys[2]
        step_card(ax, x0, y0, cw, ch, 5, "Relever la queue",
                  "Au repère ⑤ QUEUE (56 mm du bord haut),\nrepliez la partie arrière vers le haut\n(~50°) pour la queue du canard.")
        cx, cy = x0 + cw / 2.0, y0 + 33.0
        ax.add_patch(Polygon([(cx - 5, cy - 9), (cx + 15, cy - 9), (cx + 15, cy + 2), (cx - 5, cy + 2)], facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx + 15, cy - 9), (cx + 26, cy + 3), (cx + 19, cy + 9), (cx + 15, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 5, cy - 9), (cx - 10, cy + 12), (cx - 21, cy + 11), (cx - 21, cy + 4), (cx - 5, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 21, cy + 11), (cx - 27, cy + 9.5), (cx - 27, cy + 3), (cx - 21, cy + 4)], facecolor=ORANGE_BILL, edgecolor=TEXT_DARK, lw=0.9))

        # Step 6: Flare wings slightly
        x0, y0 = mx + cw + gx, ys[2]
        step_card(ax, x0, y0, cw, ch, 6, "Écarter les ailes",
                  "Écartez doucement vers l'extérieur les\ndeux rabats latéraux du corps pour\nformer les ailes et stabiliser le canard.")
        cx, cy = x0 + cw / 2.0, y0 + 33.0
        ax.add_patch(Polygon([(cx - 5, cy - 9), (cx + 15, cy - 9), (cx + 15, cy + 2), (cx - 5, cy + 2)], facecolor=YELLOW_BODY, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 2, cy - 5), (cx + 13, cy - 5), (cx + 13, cy + 2), (cx - 2, cy + 2)], facecolor=YELLOW_WING, edgecolor=TEXT_DARK, lw=0.9))
        ax.add_patch(Polygon([(cx + 15, cy - 9), (cx + 26, cy + 3), (cx + 19, cy + 9), (cx + 15, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 5, cy - 9), (cx - 10, cy + 12), (cx - 21, cy + 11), (cx - 21, cy + 4), (cx - 5, cy + 2)], facecolor=YELLOW_HI, edgecolor=TEXT_DARK, lw=1.0))
        ax.add_patch(Polygon([(cx - 21, cy + 11), (cx - 27, cy + 9.5), (cx - 27, cy + 3), (cx - 21, cy + 4)], facecolor=ORANGE_BILL, edgecolor=TEXT_DARK, lw=0.9))

        # Tips footer
        ax.add_patch(Rectangle((mx, 20.0), A4_W - 2.0 * mx, 18.0, facecolor="#FFF9E6", edgecolor=CARD_BORDER, lw=1.0))
        ax.text(A4_W / 2.0, 29.0,
                "Conseil : papier A4 standard 80 g/m² idéal. Imprimez origami_canard_a4_pattern.pdf en mode « Pleine page / 100 % ».\n"
                "Bonus : dessinez deux petits yeux ronds au feutre noir sur les côtés de la tête pour un effet canard parfait !",
                ha="center", va="center", fontsize=8.0, color=TEXT_DARK, linespacing=1.45)

        ax.text(A4_W / 2.0, 11.5, "Instructions séparées • Aucune découpe • Modèle 3D : examples/origami_canard_a4.ulam",
                ha="center", va="center", fontsize=7.6, color=TEXT_MUTED)

        pdf.savefig(fig)
        plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    pattern_pdf = here / "origami_canard_a4_pattern.pdf"
    instructions_pdf = here / "origami_canard_a4_instructions.pdf"
    generate_pattern_pdf(pattern_pdf)
    generate_instructions_pdf(instructions_pdf)
    print(f"Wrote {pattern_pdf} ({pattern_pdf.stat().st_size} bytes)")
    print(f"Wrote {instructions_pdf} ({instructions_pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
