#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse fractale des contextes résidentiels marseillais (carroyage Insee 200 m,
revenus fiscaux localisés 2010).

Le module décrit la forme de la répartition des ménages, et des ménages à bas
revenus, à travers les échelles, avec deux méthodes classiques de l'analyse
fractale des tissus urbains (Frankhauser, 1994 ; Batty et Longley, 1994 ;
De Keersmaecker, Frankhauser et Thomas, 2003) :

1. la dimension de corrélation pondérée : M(r), nombre moyen de ménages situés à
   moins de r mètres d'un ménage (son propre carreau compris). Si la répartition
   est fractale sur une plage d'échelles, M(r) varie comme r à la puissance D, et D
   est la pente de log M contre log r. D = 2 correspond à un remplissage homogène
   du plan ; plus D est faible, plus la masse est concentrée et lacunaire ;
2. le comptage de boîtes sur l'emprise habitée (nombre de boîtes de côté s
   contenant au moins un carreau habité).

Inférence : les parts de ménages à bas revenus sont permutées entre carreaux
(199 tirages, graine fixe), ce qui conserve la répartition des ménages et la
distribution des parts mais rompt leur organisation spatiale. Sous cette
hypothèse nulle, les ménages à bas revenus se répartissent comme l'ensemble des
ménages, et leurs dimensions coïncident en espérance.

Le module ne mesure pas les discriminations : il décrit la texture des contextes
auxquels les expériences déclarées au questionnaire sont rapportées.

Usage : python src/fractal_marseille.py [--nperm 199]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, SEED, franciser  # noqa: E402

DONNEES = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))
RAYONS = np.array([200 * 2 ** (k / 2) for k in range(2, 12)])   # 400 m à 9 051 m
PLAGES = {"voisinage (800 m à 3,2 km)": (800, 3200), "ville (3,2 à 9 km)": (3200, 9100)}
fr = lambda v, d=2: f"{v:.{d}f}".replace(".", ",")


def pente(r, m, lo, hi):
    k = (r >= lo - 1) & (r <= hi + 1)
    x, y = np.log(r[k]), np.log(m[k])
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, r2, int(k.sum())


def masse(binflat, w, nb):
    """M(r_k) pour tous les rayons : somme cumulée des masses croisées par anneau."""
    anneaux = np.bincount(binflat, weights=np.outer(w, w).ravel(), minlength=nb + 1)[:nb]
    return np.cumsum(anneaux) / w.sum()


def boites(gx, gy, tailles):
    return np.array([len(set(zip(gx // s, gy // s))) for s in tailles])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=199)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    d = pd.read_csv(DONNEES)
    X, Y = d["X"].to_numpy(float) * 100, d["Y"].to_numpy(float) * 100    # mètres (LAEA)
    men = d["men"].to_numpy(float)
    basr = d["men_basr"].to_numpy(float)
    autres = men - basr
    part = np.divide(basr, men, out=np.zeros_like(men), where=men > 0)

    # matrice des distances, rangée par anneaux de rayons croissants
    dist = np.hypot(X[:, None] - X[None, :], Y[:, None] - Y[None, :]).astype(np.float32)
    nb = len(RAYONS)
    bins = np.searchsorted(RAYONS, dist, side="left").astype(np.int16)   # nb = au-delà du dernier rayon
    binflat = bins.ravel()
    del dist, bins

    M = {"ensemble": masse(binflat, men, nb), "bas revenus": masse(binflat, basr, nb),
         "autres": masse(binflat, autres, nb)}
    # part de ménages à bas revenus dans le voisinage d'un ménage à bas revenus
    croise = np.cumsum(np.bincount(binflat, weights=np.outer(basr, men).ravel(), minlength=nb + 1)[:nb])
    propre = np.cumsum(np.bincount(binflat, weights=np.outer(basr, basr).ravel(), minlength=nb + 1)[:nb])
    iso = propre / croise

    tab = pd.DataFrame({"rayon_m": RAYONS.round(0)})
    for k, v in M.items():
        tab[f"M_{k}"] = v
    for k, v in M.items():
        lv = np.log(v)
        tab[f"pente_locale_{k}"] = np.r_[np.nan, np.diff(lv) / np.diff(np.log(RAYONS))]
    tab["part_bas_revenus_voisinage_bas_revenus"] = iso
    tab.to_csv(OUT / "fractal_masse_rayon.csv", index=False)

    # dimensions par plage, permutations des parts entre carreaux
    lignes = []
    for nom, (lo, hi) in PLAGES.items():
        Dt, r2t, n = pente(RAYONS, M["ensemble"], lo, hi)
        Db, r2b, _ = pente(RAYONS, M["bas revenus"], lo, hi)
        Da, r2a, _ = pente(RAYONS, M["autres"], lo, hi)
        nul = []
        for _ in range(a.nperm):
            wp = rng.permutation(part) * men
            nul.append(pente(RAYONS, masse(binflat, wp, nb), lo, hi)[0])
        nul = np.array(nul)
        ecart = Db - Dt
        p = (1 + (np.abs(nul - nul.mean()) >= abs(Db - nul.mean())).sum()) / (a.nperm + 1)
        lignes.append({"plage": nom, "n_rayons": n,
                       "D_ensemble": Dt, "R2_ensemble": r2t,
                       "D_bas_revenus": Db, "R2_bas_revenus": r2b,
                       "D_autres_menages": Da, "R2_autres": r2a,
                       "ecart_bas_revenus_moins_ensemble": ecart,
                       "D_bas_revenus_hypothese_nulle_moyenne": nul.mean(),
                       "D_bas_revenus_hypothese_nulle_2_5pct": np.percentile(nul, 2.5),
                       "D_bas_revenus_hypothese_nulle_97_5pct": np.percentile(nul, 97.5),
                       "p_permutation_bilaterale": p})
    syn = pd.DataFrame(lignes)

    # comptage de boîtes sur l'emprise habitée (pas de 200 m = 2 hectomètres)
    gx = ((d["X"] - d["X"].min()) // 2).to_numpy(int)
    gy = ((d["Y"] - d["Y"].min()) // 2).to_numpy(int)
    tailles = np.array([1, 2, 4, 8, 16, 32])
    N = boites(gx, gy, tailles)
    kb = tailles >= 2                                    # 400 m à 6,4 km
    bb, ab = np.polyfit(np.log(tailles[kb] * 200), np.log(N[kb]), 1)
    yhat = ab + bb * np.log(tailles[kb] * 200)
    yy = np.log(N[kb])
    r2box = 1 - ((yy - yhat) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    pd.DataFrame({"cote_boite_m": tailles * 200, "boites_occupees": N}).to_csv(OUT / "fractal_boites.csv", index=False)
    syn.to_csv(OUT / "fractal_synthese.csv", index=False)

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, c in [("ensemble", "#1f4e79"), ("bas revenus", "#b03a2e"), ("autres", "#7f8c8d")]:
        ax[0].loglog(RAYONS, M[k], "o-", color=c, label=f"ménages : {k}")
        ax[1].plot(RAYONS[1:], np.diff(np.log(M[k])) / np.diff(np.log(RAYONS)), "o-", color=c, label=k)
    ax[0].set_xlabel("rayon (m)"); ax[0].set_ylabel("ménages à moins de r d'un ménage")
    ax[1].axhline(2, color="k", lw=.6, ls=":")
    ax[1].set_xscale("log"); ax[1].set_xlabel("rayon (m)"); ax[1].set_ylabel("pente locale (dimension)")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    for x in ax:
        franciser(x)
    fig.tight_layout(); fig.savefig(FIG / "fractal_marseille.png", dpi=220); plt.close(fig)

    # rapport
    R = []
    R.append("# Analyse fractale des contextes résidentiels : Marseille, carroyage 200 m (RFL 2010)\n")
    mil = lambda v: f"{v:,.0f}".replace(",", "\u202f")
    R.append(f"Généré par `src/fractal_marseille.py` (graine {SEED}, {a.nperm} permutations). "
             f"{mil(len(d))} carreaux habités, {mil(men.sum())} ménages, {mil(basr.sum())} ménages à bas revenus "
             f"({fr(100 * basr.sum() / men.sum(), 1)} %).\n")
    R.append("## Dimension de corrélation pondérée\n")
    R.append("| Plage d'échelles | D ensemble | D bas revenus | D autres ménages | Bas revenus sous H0 (IC 95 %) | p |")
    R.append("|---|---|---|---|---|---|")
    for _, s in syn.iterrows():
        R.append(f"| {s['plage']} | {fr(s['D_ensemble'])} (R² {fr(s['R2_ensemble'], 3)}) | {fr(s['D_bas_revenus'])} "
                 f"(R² {fr(s['R2_bas_revenus'], 3)}) | {fr(s['D_autres_menages'])} | "
                 f"{fr(s['D_bas_revenus_hypothese_nulle_2_5pct'])} à {fr(s['D_bas_revenus_hypothese_nulle_97_5pct'])} | "
                 f"{fr(s['p_permutation_bilaterale'], 3)} |")
    R.append("\n## Pentes locales et part de ménages à bas revenus dans le voisinage d'un ménage à bas revenus\n")
    R.append("| Rayon (m) | pente ensemble | pente bas revenus | part de bas revenus autour d'un ménage à bas revenus |")
    R.append("|---|---|---|---|")
    for _, s in tab.iterrows():
        pe = "" if np.isnan(s["pente_locale_ensemble"]) else fr(s["pente_locale_ensemble"])
        pb = "" if np.isnan(s["pente_locale_bas revenus"]) else fr(s["pente_locale_bas revenus"])
        R.append(f"| {s['rayon_m']:.0f} | {pe} | {pb} | {fr(100 * s['part_bas_revenus_voisinage_bas_revenus'], 1)} % |")
    R.append("\n## Comptage de boîtes sur l'emprise habitée\n")
    R.append("| Côté de la boîte (m) | Boîtes occupées |")
    R.append("|---|---|")
    for s, n in zip(tailles * 200, N):
        R.append(f"| {s} | {n} |")
    R.append(f"\nDimension de boîtes (400 m à 6,4 km) : {fr(-bb)} (R² {fr(r2box, 3)}).\n")
    R.append("## Limites\n")
    R.append("- Données de 2010, non comparables terme à terme avec Filosofi 2021.")
    R.append("- Effet de bord : la commune est bordée par la mer et par des communes non couvertes ; au-delà de "
             "quelques kilomètres, M(r) est sous-estimée et la pente baisse mécaniquement. La plage « ville » est "
             "donc à lire avec prudence ; la plage « voisinage » est la seule interprétable sans réserve.")
    R.append("- Aux petits rayons, la grille de 200 m impose des effets de discrétisation : l'ajustement commence à 800 m.")
    R.append("- Le résultat décrit la forme des contextes, non les discriminations.")
    (OUT / "rapport_fractal.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print("\n".join(R))


if __name__ == "__main__":
    main()
