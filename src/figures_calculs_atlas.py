#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cartes et graphiques des calculs complémentaires (sorties de calculs_atlas.py).
Usage : python src/figures_calculs_atlas.py [dossier]      Réalisation : Linda Ben Rais (2026).
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import figures_taux_publics as f
from figures_taux_publics import plt, Patch, PathPatch, Line2D, pe, gc, OUT, GRIS, ENCRE, trace, fond, couleurs, leg, carres

NOMS = {1: "centre-nord : pauvreté et suroccupation", 2: "14e et 13e : pauvreté, ménages plus motorisés", 3: "Joliette et abords : sans voiture, emplois proches",
        4: "nord : pauvreté au-dessus de la moyenne", 5: "centre dense : pauvreté moyenne, sans voiture", 6: "sud : peu pauvre, emplois éloignés",
        7: "centre-sud et est proche : peu pauvre", 8: "est et nord-est : le moins pauvre, motorisé"}
PAL = {1: "#7f0010", 2: "#d6604d", 3: "#e08214", 4: "#f4a582", 5: "#fee0a6", 6: "#4393c3", 7: "#b9d9ea", 8: "#2b5c8a"}
CREDIT = "Calculs et cartographie : Linda Ben Rais (2026)."
SOURCE = "Insee, Filosofi 2021, recensement 2022 et base Sirene ; Insee, d'après France Travail-Dares ; Métropole Aix-Marseille-Provence, GTFS ; IGN."


def main(dossier):
    dossier = Path(dossier); dossier.mkdir(parents=True, exist_ok=True); F = {}
    ir, arr = gc.lire_iris(), gc.lire_arrondissements()
    d = pd.read_csv(OUT / "atlas_calculs_iris.csv", dtype={"IRIS": str, "COM": str}); R = json.loads((OUT / "atlas_calculs_synthese.json").read_text(encoding="utf-8"))
    z = ir.merge(d, left_on="iris", right_on="IRIS", how="left")
    car = gc.carreaux(); g = car.groupby("code_insee").apply(lambda q: pd.Series({"lx": np.average(q.x, weights=q.ind_c), "ly": np.average(q.y, weights=q.ind_c)}), include_groups=False)
    arr = arr.merge(g, left_on="arr", right_index=True)
    vir = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

    def planche(h=4.6, gauche=.62, bas=.3):
        fig = plt.figure(figsize=(6.3, h)); return fig, fig.add_axes([.01, bas, .5, .925 - bas]), fig.add_axes([gauche, bas, .985 - gauche, .9 - bas])

    def finir(fig, nom):
        fig.text(.012, .012, f"Sources : {SOURCE}\n{CREDIT}", fontsize=6, color="#555555", linespacing=1.35, va="bottom")
        fig.savefig(dossier / nom, dpi=300, facecolor="white"); F[nom] = fig

    # 1. probabilité d'être dans le décile le plus défavorable
    fig, a0, a1 = planche(4.7, .69)
    P = ["#f2f0f7", "#cbc9e2", "#9e9ac8", "#6a51a3", "#3f007d"]
    couleurs(a0, z, "proba_decile", [0, .01, .1, .5, .9, 1.01], P); fond(a0, arr); a0.set_title("a. Probabilité par IRIS")
    leg(a0, carres(P, ["moins de 1 %", "1 à 10 %", "10 à 50 %", "50 à 90 %", "90 % et plus"]) + [Patch(fc=GRIS, label="non calculé")])
    q = d[d.cumul_20 >= 4].sort_values("proba_decile").reset_index(drop=True); y = np.arange(len(q))
    a1.hlines(y, 0, 100 * q.proba_decile, color="#cccccc", lw=.8); a1.scatter(100 * q.proba_decile, y, s=16, c=[P[4] if v >= .9 else P[2] for v in q.proba_decile], zorder=3)
    a1.axvline(90, color="#555555", lw=.7, ls="--"); a1.set_yticks(y, [f"{n} ({'1er' if c == '13201' else str(int(c[-2:])) + 'e'})" for n, c in zip(q.nom, q.COM)], fontsize=6)
    a1.set(xlim=(0, 103), ylim=(-.8, len(q) - .2), xlabel="Probabilité (%)"); a1.set_title("b. Les 23 IRIS à\nquatre difficultés ou plus")
    finir(fig, "carte_probabilite_cumul.png")

    # 2. régions de contexte
    fig, a0, a1 = planche(5.1, .62, .33)
    for t in z.itertuples():
        a0.add_patch(PathPatch(trace(t.polys), fc=GRIS if pd.isna(t.region) else PAL[int(t.region)], ec="white", lw=.15, zorder=2))
    fond(a0, arr, False); a0.set_title("a. Huit régions d'IRIS contigus")
    a0.legend(handles=[Patch(fc=PAL[k], ec="#777777", lw=.4, label=NOMS[k]) for k in NOMS] + [Patch(fc=GRIS, label="non calculé")], loc="upper left", bbox_to_anchor=(0, -.01), handlelength=1.3, labelspacing=.25, fontsize=6.5)
    c = pd.read_csv(OUT / "atlas_regions_courbe.csv"); r = R["regions"]
    a1.plot(c.k, 100 * c.sans_contrainte, color="#999999", lw=1.1, ls="--"); a1.plot(c.k, 100 * c.contigu, color="#0b5cad", lw=1.5)
    a1.scatter([8], [100 * r["contigu_8"]], s=26, color="#0b5cad", zorder=4); a1.scatter([16], [100 * r["arrondissements"]["variance"]], marker="D", s=28, color="#b2182b", zorder=4)
    a1.scatter([16], [100 * r["hasard"]["moyenne"]], marker="x", s=26, color="#222222", zorder=4)
    for x, v, t, k in ((29, 100 * c.sans_contrainte.iloc[-1] + 2, "sans contrainte", dict(ha="right", va="bottom", color="#666666")), (29, 100 * c.contigu.iloc[-1] - 9, "régions contiguës", dict(ha="right", va="top", color="#0b5cad")),
                       (17.2, 100 * r["arrondissements"]["variance"] + 1, "16 arrondissements", dict(ha="left", va="center", color="#b2182b")), (17.2, 100 * r["hasard"]["moyenne"] - 3, "16 zones tirées\nau hasard (moyenne)", dict(ha="left", va="center", color="#222222")),
                       (8.8, 100 * r["contigu_8"] - 3.5, "8", dict(ha="left", va="center", color="#0b5cad"))):
        a1.text(x, v, t, fontsize=6.5, **k)
    a1.set(xlim=(1, 31), ylim=(0, 100), xlabel="Nombre de zones", ylabel="Variance décrite (%)"); a1.set_title("b. Ce que décrit un découpage")
    finir(fig, "carte_regions_contexte.png")

    # 3. pauvreté et emplois accessibles
    fig, a0, a1 = planche(4.6, .62)
    D = ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"]
    couleurs(a0, z, "r_local", [-1, -.3, -.1, .1, .3, 1], D); fond(a0, arr); a0.set_title("a. Corrélation locale")
    for t in z[z.r_signif == True].itertuples():  # noqa: E712
        a0.add_patch(PathPatch(trace(t.polys), fc="none", ec="#111111", lw=.8, zorder=6))
    leg(a0, carres(D, ["moins de −0,3", "−0,3 à −0,1", "−0,1 à 0,1", "0,1 à 0,3", "plus de 0,3"]) + [Patch(fc="white", ec="#111111", lw=1, label="différente de zéro"), Patch(fc=GRIS, label="non calculé")])
    n = d.COM.str[-2:].astype(int); S = {"1er, 2e, 3e": (n <= 3, "#b2182b", "o"), "13e à 16e": (n >= 13, "#e08214", "^"), "autres": ((n > 3) & (n < 13), "#7a9cb8", "s")}
    for k in ("autres", "13e à 16e", "1er, 2e, 3e"):
        m, coul, mk = S[k]; a1.scatter(d.emplois_tc_45min[m] / 1000, d.tp_complet[m], s=9, c=coul, marker=mk, lw=.2, ec="white", label=k, alpha=.85)
    a1.set(xlabel="Emplois à 45 min en transport\nen commun (milliers)", ylabel="Taux de pauvreté 2021 (%)", ylim=(0, 90)); a1.legend(loc="upper left", ncol=1, handletextpad=.2, borderpad=.1); a1.set_title("b. Les 335 IRIS"); a1.xaxis.set_major_formatter(vir)
    finir(fig, "carte_relation_pauvrete_acces.png")
    return F


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else gc.FIG)
