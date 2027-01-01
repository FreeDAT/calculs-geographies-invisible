#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cartes et graphiques des indicateurs modélisés à partir des données publiques (sorties de taux_publics.py).
Usage : python src/figures_taux_publics.py [dossier]      Réalisation : Linda Ben Rais (2026).
"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as P
import geo_commun as gc
from charte_figures import nord_echelle

OUT = gc.OUT
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "hatch.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
ROUGES = ["#fee5d9", "#fcbba1", "#fc9272", "#ef5a40", "#cb181d", "#7f0010"]
DIV = ["#2166ac", "#92c5de", "#f2f2f2", "#f4a582", "#d6604d", "#8a0f22"]
GRIS, ENCRE = "#c9c9c9", "#222222"


def trace(polys):
    v, c = [], []
    for poly in polys:
        for r in poly:
            v += list(map(tuple, r)); c += [P.MOVETO] + [P.LINETO] * (len(r) - 2) + [P.CLOSEPOLY]
    return P(v, c)


def fond(ax, arr, numeros=True, corps=7):
    for z in arr.itertuples():
        ax.add_patch(PathPatch(trace(z.polys), fc="none", ec=ENCRE, lw=.6, zorder=5))
        if numeros:
            ax.text(z.lx, z.ly, z.arr[-2:].lstrip("0"), ha="center", va="center", fontsize=corps, zorder=8,
                    path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    ax.set_xlim(3937200, 3958050); ax.set_ylim(2242900, 2265600)
    ax.set_aspect("equal"); ax.axis("off")
    nord_echelle(ax, 3937700, 2249300, km=2, corps=7)


def couleurs(ax, z, val, bornes, pal, hach=None):
    n = BoundaryNorm(bornes, len(pal)); cm = ListedColormap(pal)
    for g in z.itertuples():
        x = getattr(g, val)
        ax.add_patch(PathPatch(trace(g.polys), fc=GRIS if pd.isna(x) else cm(n(x)), ec="white", lw=.15, zorder=2))
        if hach is not None and getattr(g, hach):
            ax.add_patch(PathPatch(trace(g.polys), fc="none", ec=ENCRE, lw=0, hatch="//////", zorder=3))


def leg(ax, h, nc=2, titre=None):
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, -.01), ncol=nc, title=titre, title_fontsize=7, handlelength=1.3, columnspacing=1, labelspacing=.35)


def carres(pal, lib):
    return [Patch(fc=c, ec="#777777", lw=.4, label=l) for c, l in zip(pal, lib)]


def main(dossier):
    dossier = Path(dossier); dossier.mkdir(parents=True, exist_ok=True)
    F = {}
    def finir(fig, nom, source, credit="Calculs et cartographie"):
        # même mention que sur les cartes de la thèse, dans une bande ajoutée sous la planche
        w, h = fig.get_size_inches(); bande = .34
        for a in fig.axes:
            b = a.get_position(); a.set_position([b.x0, (b.y0 * h + bande) / (h + bande), b.width, b.height * h / (h + bande)])
        fig.set_size_inches(w, h + bande)
        fig.text(.012, .012, f"Sources : {source}\n{credit} : Linda Ben Rais (2026).", fontsize=6, color="#555555", linespacing=1.35, va="bottom")
        fig.savefig(dossier / nom, dpi=300, facecolor="white"); F[nom] = fig
    fr = lambda ax, eix="xy": [getattr(ax, a + "axis").set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))) for a in eix]
    ir, arr = gc.lire_iris(), gc.lire_arrondissements()
    d = pd.read_csv(OUT / "taux_publics_iris.csv", dtype={"IRIS": str, "COM": str})
    A = pd.read_csv(OUT / "taux_publics_arrondissements.csv", dtype={"code_insee": str})
    R = json.loads((OUT / "taux_publics_synthese.json").read_text(encoding="utf-8"))
    z = ir.merge(d, left_on="iris", right_on="IRIS", how="left")
    # position des numéros : centre de population de l'arrondissement
    car = gc.carreaux(); g = car.groupby("code_insee").apply(lambda q: pd.Series({"lx": np.average(q.x, weights=q.ind_c), "ly": np.average(q.y, weights=q.ind_c)}), include_groups=False)
    arr = arr.merge(g, left_on="arr", right_index=True).merge(A, left_on="arr", right_on="code_insee", suffixes=("", "_a"))
    B = [0, 10, 15, 20, 30, 45, 101]; LB = ["moins de 10 %", "10 à 15 %", "15 à 20 %", "20 à 30 %", "30 à 45 %", "45 % et plus"]
    sub = dict(left=.01, right=.99, top=.94, bottom=.2, wspace=.03)

    # 1. pauvreté
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 4.6)); fig.subplots_adjust(**sub)
    z["est"] = z.origine == "estimé"
    couleurs(ax[0], z, "tp_complet", B, ROUGES, "est"); fond(ax[0], arr, False); ax[0].set_title("a. Par IRIS")
    leg(ax[0], carres(ROUGES, LB) + [Patch(fc="white", ec=ENCRE, lw=.3, hatch="//////", label="taux estimé"), Patch(fc=GRIS, label="sans habitant·es")])
    couleurs(ax[1], arr, "officiel", B, ROUGES); fond(ax[1], arr, False); ax[1].set_title("b. Par arrondissement, taux publié (%)")
    for q in arr.itertuples():
        n = q.arr in ("13207", "13212")
        ax[1].text(q.lx, q.ly, f"{q.officiel:.0f}", ha="center", va="center", fontsize=8 if n else 7, fontweight="bold" if n else "normal", zorder=8,
                   path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
        if n:
            ax[1].add_patch(PathPatch(trace(q.polys), fc="none", ec="#0b5cad", lw=1.8, zorder=7))
    leg(ax[1], carres(ROUGES[1:], LB[1:]) + [Line2D([], [], color="#0b5cad", lw=1.8, label="taux tenu à l'écart, prédit à 1 point près")])
    finir(fig, "carte_pauvrete_publique.png", "Insee, Filosofi 2021 (IRIS) et recensement 2022 ; IGN et Insee, contours IRIS ; IGN, Admin Express 2019.")

    # 2. validation
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15])); fig.subplots_adjust(left=.085, right=.985, top=.91, bottom=.29, wspace=.24)
    v = d[d.cv_blocs.notna()]
    ax[0].plot([0, 80], [0, 80], color="#555555", lw=.8, ls="--"); ax[0].scatter(v.tp, v.cv_blocs, s=8, fc="#cb181d", ec="white", lw=.25, alpha=.75)
    ax[0].set(xlim=(0, 80), ylim=(0, 80), xlabel="Taux diffusé par l'Insee (%)", ylabel="Taux prédit, arrondissement retiré (%)"); ax[0].set_title("a. 322 IRIS"); ax[0].set_aspect("equal")
    s = A.sort_values("cale").reset_index(drop=True); y = np.arange(16)
    ax[1].hlines(y, s.bas95, s.haut95, color="#0b5cad", lw=1.6); ax[1].scatter(s.cale, y, s=20, fc="#0b5cad", ec="white", lw=.4, zorder=3)
    t = s.code_insee.isin(["13207", "13212"]); ax[1].scatter(s.officiel[~t], y[~t], s=30, marker="D", fc="none", ec="#cb181d", lw=1.1, zorder=4); ax[1].scatter(s.officiel[t], y[t], s=34, marker="D", fc="#cb181d", ec="white", lw=.5, zorder=5)
    ax[1].set_yticks(y, s.nom); ax[1].set(xlabel="Taux de pauvreté 2021 (%)", ylabel="Arrondissement", xlim=(5, 58)); ax[1].grid(axis="y", color="#e6e6e6", lw=.5); ax[1].set_axisbelow(True); ax[1].set_title("b. 16 arrondissements")
    ax[1].legend(handles=[Line2D([], [], marker="o", color="#0b5cad", ms=4.5, lw=1.6, label="estimé, intervalle de prévision à 95 %"),
                          Line2D([], [], marker="D", ls="", mfc="none", mec="#cb181d", ms=5, label="taux publié"), Line2D([], [], marker="D", ls="", mfc="#cb181d", mec="white", ms=5.5, label="taux publié, tenu à l'écart du calage")], loc="upper left", bbox_to_anchor=(.0, -.17), ncol=1, labelspacing=.25, fontsize=6.6)
    finir(fig, "validation_taux_publics.png", "Insee, Filosofi 2021 (IRIS et arrondissements) et recensement 2022.", "Calculs et réalisation")

    # 3. grappes et France Travail
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 4.6)); fig.subplots_adjust(**sub)
    C = {"HH": "#b2182b", "LL": "#2166ac", "HL": "#f4a582", "LH": "#92c5de", "ns": "#efefef"}
    for q in z.itertuples():
        ax[0].add_patch(PathPatch(trace(q.polys), fc=C.get(q.lisa, GRIS), ec="#bdbdbd", lw=.12, zorder=2))
    fond(ax[0], arr); ax[0].set_title("a. Grappes de pauvreté, 2021")
    leg(ax[0], carres(C.values(), ["pauvreté groupée", "aisance groupée", "pauvre, entouré d'aisé", "aisé, entouré de pauvre", "non significatif"]) + [Patch(fc=GRIS, label="sans taux")])
    Q = [0, .5, .8, 1.2, 1.5, 2, 9]
    couleurs(ax[1], z, "ql2025", Q, DIV); fond(ax[1], arr); ax[1].set_title("b. Inscrit·es à France Travail, fin 2025")
    leg(ax[1], carres(DIV, ["moins de 0,5", "0,5 à 0,8", "0,8 à 1,2", "1,2 à 1,5", "1,5 à 2", "2 et plus"]) + [Patch(fc=GRIS, label="non calculé")], titre="Part locale / part de la ville")
    finir(fig, "carte_grappes_chomage.png", "Insee, Filosofi 2021 et recensement 2022 ; Insee, d'après France Travail-Dares, STMT ; IGN, contours IRIS.")

    # 4. évolution
    fig = plt.figure(figsize=(6.3, 4.0)); a0 = fig.add_axes([.01, .15, .48, .76]); a1 = fig.add_axes([.6, .25, .385, .61])
    E = [-9, -.3, -.1, .1, .3, 9]; pal = ["#2166ac", "#92c5de", "#f2f2f2", "#f4a582", "#b2182b"]
    couleurs(a0, z, "ecart_ql", E, pal); fond(a0, arr); a0.set_title("a. Écart 2025 moins 2022")
    leg(a0, carres(pal, ["baisse de plus de 0,3", "baisse de 0,1 à 0,3", "stable", "hausse de 0,1 à 0,3", "hausse de plus de 0,3"]) + [Patch(fc=GRIS, label="non calculé")])
    m = d.ql2022.notna() & d.ql2025.notna(); a1.plot([0, 3.2], [0, 3.2], color="#555555", lw=.8, ls="--"); a1.scatter(d.ql2022[m], d.ql2025[m], s=8, fc="#444444", ec="white", lw=.25, alpha=.75)
    h = max(d.ql2022.max(), d.ql2025.max()) * 1.05; a1.set(xlim=(0, h), ylim=(0, h), xlabel="Part locale / ville, fin 2022", ylabel="Part locale / ville, fin 2025"); a1.set_aspect("equal"); a1.set_title(f"b. {int(m.sum())} IRIS"); fr(a1)
    finir(fig, "evolution_france_travail.png", "Insee, d'après France Travail-Dares, STMT (31 décembre 2022 et 2025) ; Insee, recensement 2022 ; IGN, contours IRIS.")

    # 5. cumul
    fig = plt.figure(figsize=(6.3, 4.0)); a0 = fig.add_axes([.01, .15, .48, .76]); a1 = fig.add_axes([.6, .25, .385, .61])
    V = ["#f0f0f0", "#dadaeb", "#b3aed6", "#8073ac", "#542788", "#1f0540"]
    couleurs(a0, z, "cumul_20", [-.5, .5, 1.5, 2.5, 3.5, 4.5, 5.5], V); fond(a0, arr); a0.set_title("a. Difficultés cumulées (0 à 5)")
    leg(a0, carres(V, ["aucune", "une", "deux", "trois", "quatre", "cinq"]) + [Patch(fc=GRIS, label="non calculé")], nc=3)
    lib = ["20 %", "25 %", "33 %"]; gch = np.zeros(3)
    for k in range(6):
        w = np.array([(d[c] == k).sum() for c in ("cumul_20", "cumul_25", "cumul_33")]) * 100 / R["cumul"]["n"]
        a1.barh(lib, w, left=gch, color=V[k], ec="#555555", lw=.4, height=.62)
        for i in range(3):
            if w[i] >= 7:
                a1.text(gch[i] + w[i] / 2, i, f"{w[i]:.0f}", ha="center", va="center", fontsize=7, color="white" if k >= 3 else ENCRE)
        gch += w
    a1.invert_yaxis(); a1.set(xlim=(0, 100), xlabel="Part des IRIS (%)", ylabel="Seuil de difficulté"); a1.set_title(f"b. Effet du seuil, {R['cumul']['n']} IRIS")
    finir(fig, "carte_cumul_difficultes.png", "Insee, Filosofi 2021, recensement 2022 et base Sirene ; Insee, d'après France Travail-Dares ; Métropole Aix-Marseille-Provence, GTFS ; IGN.")
    return F


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else gc.FIG)
