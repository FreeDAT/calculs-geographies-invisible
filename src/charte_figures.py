#!/usr/bin/env python3
"""
Charte des figures et des cartes de la thèse : toute figure est produite à sa taille d'impression (16 cm de large),
pour que les textes restent lisibles une fois la figure placée dans la page.

    fig, axes = cf.figure(3, 2, hauteur=8.6, comme=(2, 3))   # six panneaux sur trois lignes, indexés comme une grille 2 x 3
    ... tracé inchangé ...
    cf.finaliser(fig, largeur_origine=21)                    # textes de 6,5 à 9 points, traits et symboles à l'échelle,
    fig.savefig(..., dpi=300)                                # légendes sous les panneaux, titre général et source retirés

Le titre général et la ligne de source sont retirés de l'image : la légende de la figure, dans le texte, les porte.
Réalisation : Linda Ben Rais (2026).
"""
import textwrap

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text

LARGEUR = 6.3            # pouces, soit 16 cm : largeur du texte d'une page A4 à marges de 2,5 cm
CORPS_MIN, CORPS_MAX = 6.5, 9.0
POLICE = "DejaVu Sans"
_AVANT = None          # police et taille en vigueur avant le premier appel à figure()


def figure(nl, nc, hauteur, comme=None, **kw):
    """Figure de 16 cm de large à nl x nc panneaux. `comme=(r, c)` rend les axes indexables comme la grille r x c d'origine ;
    les panneaux en trop sont masqués."""
    global _AVANT
    if _AVANT is None:
        _AVANT = {"font.family": list(plt.rcParams["font.family"]), "font.size": plt.rcParams["font.size"]}
    plt.rcParams.update({"font.family": POLICE, "font.size": 7.5})
    fig, ax = plt.subplots(nl, nc, figsize=(LARGEUR, hauteur), **kw)
    a = np.atleast_1d(ax).ravel()
    if comme:
        r, c = comme
        for extra in a[r * c:]:
            extra.axis("off")
        a = a[:r * c].reshape(r, c) if (r > 1 and c > 1) else a[:r * c]
    elif nl > 1 and nc > 1:
        a = a.reshape(nl, nc)
    return fig, (a if len(np.atleast_1d(a).ravel()) > 1 else a[0])


def retablir():
    """Rend aux figures suivantes, dessinées hors charte, la police et la taille en vigueur avant le premier appel."""
    if _AVANT is not None:
        plt.rcParams.update(_AVANT)


def _corps(v, reduction):
    return float(min(max(v * reduction, CORPS_MIN), CORPS_MAX))


def finaliser(fig, largeur_origine, legendes_dessous=True, colonnes_legende=2, largeur_titre=40, garder_textes=False,
              reduction=0.8, cadre=None, reagencer=True):
    """Met une figure dessinée pour une largeur `largeur_origine` (en pouces) à la charte de la thèse."""
    f = fig.get_figwidth() / float(largeur_origine)
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    if not garder_textes:
        for t in list(fig.texts):
            t.remove()
    for ax in fig.axes:
        for art in ax.get_children():
            if isinstance(art, Line2D):
                art.set_linewidth(max(art.get_linewidth() * f, 0.25) if art.get_linewidth() else 0)
                art.set_markersize(max(art.get_markersize() * f, 1.5))
                art.set_markeredgewidth(max(art.get_markeredgewidth() * f, 0.2))
            elif isinstance(art, Collection):
                lw = np.atleast_1d(art.get_linewidths())
                if len(lw):
                    art.set_linewidths(np.maximum(lw * f, 0.1) * (lw > 0))
                tailles = getattr(art, "get_sizes", lambda: [])()
                if len(tailles):
                    art.set_sizes(np.maximum(np.asarray(tailles) * f * f, 2.0))
            elif isinstance(art, Patch) and art is not ax.patch:
                if art.get_linewidth():
                    art.set_linewidth(max(art.get_linewidth() * f, 0.1))
        for t in ax.findobj(Text):
            if t.get_text():
                t.set_fontsize(_corps(t.get_fontsize(), reduction))
        for t in ax.texts:
            if isinstance(t, Annotation) and t.arrow_patch is not None:        # flèches : épaisseur et pointe à l'échelle
                fl = t.arrow_patch
                fl.set_linewidth(max(fl.get_linewidth() * f, 0.3))
                fl.set_mutation_scale(max(fl.get_mutation_scale() * f, 3.0))
        # sous-titres (texte posé juste au-dessus du panneau) : ramenés à la largeur du panneau, sous le titre
        largeur_ax = ax.get_position().width * fig.get_figwidth()
        n_car = max(24, int(largeur_ax * 72 / (0.56 * CORPS_MIN)))
        lignes_sous = 0
        for t in ax.texts:
            if t.get_transform() == ax.transAxes and not isinstance(t, Annotation) and t.get_position()[1] >= 0.99 and t.get_position()[0] <= 0.05:
                brut = " ".join(t.get_text().split())
                plie = textwrap.wrap(brut, n_car)
                t.set_text("\n".join(plie))
                t.set_position((0, 1.01))
                t.set_va("bottom")
                t.set_fontsize(CORPS_MIN)
                t.set_linespacing(1.1)
                lignes_sous = len(plie)
        titre = ax.get_title(loc="left") or ax.get_title()
        if titre:
            pos = "left" if ax.get_title(loc="left") else "center"
            x_titre, car_titre = None, min(largeur_titre, int(n_car * 0.8))
            if ax.axison and pos == "left":                     # graphique : le titre part du bord gauche des étiquettes de l'axe
                try:
                    fig.canvas.draw()
                    bb = ax.get_tightbbox(fig.canvas.get_renderer())
                    g = max(bb.x0 / fig.bbox.width, 0.012)
                    p_ax = ax.get_position()
                    x_titre = min(0.0, (g - p_ax.x0) / p_ax.width)
                    car_titre = max(20, int((p_ax.x1 - g) * fig.get_figwidth() * 72 / (0.62 * 8)))
                except Exception:
                    x_titre = None
            ax.set_title("\n".join(textwrap.wrap(titre, car_titre)), loc=pos, fontsize=8, fontweight="bold",
                         pad=3 + lignes_sous * (CORPS_MIN * 1.25), **({"x": x_titre} if x_titre is not None else {}))
        for cote in ax.spines.values():
            cote.set_linewidth(0.5)
        ax.tick_params(width=0.5, length=2.5, pad=2)
        leg = ax.get_legend()
        if leg is not None:
            poignees = leg.legend_handles
            libelles = [t.get_text() for t in leg.get_texts()]
            titre_leg = leg.get_title().get_text() if leg.get_title() is not None else None
            for h in poignees:
                if isinstance(h, Line2D):
                    h.set_markersize(min(max(h.get_markersize() * f, 4), 7))
                    h.set_linewidth(min(max(h.get_linewidth() * f, 0.6), 1.8) if h.get_linewidth() else 0)
            if legendes_dessous and not ax.axison:            # carte : légende sous le panneau ; graphique : légende conservée
                ax.legend(poignees, libelles, title=titre_leg or None, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                          ncol=(1 if max((len(x) for x in libelles), default=0) > 26 else min(colonnes_legende, max(1, len(libelles)))),
                          fontsize=CORPS_MIN, title_fontsize=CORPS_MIN,
                          frameon=False, handlelength=1.4, handleheight=0.9, columnspacing=1.0, labelspacing=0.25, borderaxespad=0.2)
            else:
                ax.legend(poignees, libelles, title=titre_leg or None, loc=leg._loc, fontsize=CORPS_MIN, title_fontsize=CORPS_MIN,
                          framealpha=0.9, handlelength=1.4, labelspacing=0.25, borderpad=0.3)
    if reagencer:
        try:
            fig.tight_layout(rect=cadre or (0, 0, 1, 1), h_pad=0.8, w_pad=0.6)
        except Exception:
            pass
    return fig


def compacter(fig, reduction=0.7, mini=6.0, maxi=8.5):
    """Ramène textes, points et traits d'une planche d'annexe à des corps lisibles une fois imprimée sur 16 cm."""
    for t in fig.findobj(Text):
        t.set_fontsize(float(min(max(t.get_fontsize() * reduction, mini), maxi)))
    for ax in fig.axes:
        ax.tick_params(width=0.5, length=2.5, pad=2)
        for c in ax.spines.values():
            c.set_linewidth(0.5)
        for c in ax.collections:
            if len(getattr(c, "get_sizes", lambda: [])()):
                c.set_sizes(np.asarray(c.get_sizes()) * 0.4)


def nord_echelle(ax, x0, y0, km=2, unite=1000.0, corps=6.5):
    """Barre d'échelle et flèche du nord, coordonnées en mètres (ou dans l'unité donnée)."""
    L = km * unite
    ax.plot([x0, x0 + L], [y0, y0], color="#222222", linewidth=1.2, solid_capstyle="butt", zorder=20)
    for x in (x0, x0 + L):
        ax.plot([x, x], [y0 - L * 0.04, y0 + L * 0.04], color="#222222", linewidth=0.8, zorder=20)
    ax.text(x0 + L / 2, y0 + L * 0.09, f"{km} km", ha="center", va="bottom", fontsize=corps, color="#222222", zorder=20)
    ax.annotate("N", xy=(x0 + L * 1.45, y0 + L * 0.75), xytext=(x0 + L * 1.45, y0 - L * 0.05), ha="center", va="bottom",
                fontsize=corps, color="#222222", arrowprops=dict(arrowstyle="-|>", color="#222222", linewidth=0.8), zorder=20)
