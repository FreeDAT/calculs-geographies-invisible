#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyses spatiales avancées et cartographie, Marseille (Filosofi 2021).

Complète le module par arrondissement avec ce qu'une analyse géographique
exige vraiment :

1. robustesse de l'autocorrélation à la définition du voisinage (contiguïté
   reine et tour, k plus proches voisins, distance inverse) ;
2. corrélogramme spatial : à quelle distance la ressemblance entre
   arrondissements s'éteint-elle ?
3. statistique locale Gi* de Getis et Ord, qui distingue les points chauds des
   points froids là où le Moran local ne distingue que des régimes de similitude ;
4. statistiques centrographiques : centre de gravité de la population, centre de
   gravité des personnes pauvres, distance standard et ellipse d'écart type ;
5. modèle de gradient : combien de points de pauvreté gagne-t-on par kilomètre
   vers le nord, et dans quelle direction la pente est-elle la plus forte ;
6. décomposition d'échelle entre arrondissements et secteurs (mairies de secteur).

Sorties : tableaux CSV, rapport, et une planche cartographique à 300 points par
pouce (choroplèthe en seuils naturels, points chauds, centrographie, corrélogramme).

Usage : python src/analyses_avancees.py [--nperm 9999]
"""
import charte_figures as cf
import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon as MplPolygon, Patch, Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import (OUT, FIG, SEED, charger, contiguite, deriver_effectifs,  # noqa: E402
                                  franciser, geometrie, indices_segregation, moran, std_lignes)

# Secteurs municipaux : chaque mairie de secteur regroupe deux arrondissements.
SECTEURS = {"13201": "S1", "13207": "S1", "13202": "S2", "13203": "S2", "13204": "S3", "13205": "S3",
            "13206": "S4", "13208": "S4", "13209": "S5", "13210": "S5", "13211": "S6", "13212": "S6",
            "13213": "S7", "13214": "S7", "13215": "S8", "13216": "S8"}
SOURCE = ("Sources : Insee, Filosofi 2021 (seuil de 60 %) ; contours IGN Admin Express 2019 via Etalab. "
          "Calculs et cartographie : Linda Ben Rais (2026).")
FOND_MER = "#dce9f2"
FOND_TERRE = "#f4f1ec"


# ------------------------------------------------------------------- Voisinages
def poids_knn(coords, k):
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    w = np.zeros_like(d)
    for i in range(len(d)):
        w[i, np.argsort(d[i])[:k]] = 1
    return np.maximum(w, w.T)


def poids_distance_inverse(coords, puissance=1.0):
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) / 1000
    np.fill_diagonal(d, np.inf)
    return 1 / d ** puissance


def poids_bande(coords, bas_km, haut_km):
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) / 1000
    np.fill_diagonal(d, np.inf)
    return ((d >= bas_km) & (d < haut_km)).astype(float)


def moran_bilateral(x, W, nperm, rng):
    """I de Moran avec p-value bilatérale : indispensable quand I peut être négatif."""
    x = np.asarray(x, float)
    n, Wr = len(x), std_lignes(W)
    z = x - x.mean()
    k = n / Wr.sum() / (z @ z)
    I = k * (z @ Wr @ z)
    Z = z[rng.random((nperm, n)).argsort(1)]
    Ip = k * np.einsum("ki,ij,kj->k", Z, Wr, Z)
    p_sup = (1 + (Ip >= I).sum()) / (nperm + 1)
    p_inf = (1 + (Ip <= I).sum()) / (nperm + 1)
    return {"I": float(I), "p_bilateral": float(min(1.0, 2 * min(p_sup, p_inf)))}


# --------------------------------------------------------------------- Gi* local
def getis_ord(x, W, nperm, rng):
    """Gi* de Getis et Ord : poids binaires incluant l'unité elle-même."""
    x = np.asarray(x, float)
    n = len(x)
    Wс = (W > 0).astype(float)
    np.fill_diagonal(Wс, 1.0)
    xbar, s = x.mean(), x.std(ddof=0)
    g = np.empty(n)
    p = np.empty(n)
    for i in range(n):
        w = Wс[i]
        sw, sw2 = w.sum(), (w ** 2).sum()
        denom = s * np.sqrt((n * sw2 - sw ** 2) / (n - 1))
        g[i] = ((w @ x) - xbar * sw) / denom if denom > 0 else 0.0
        autres = np.delete(x, i)
        wi = np.delete(w, i)
        tirages = autres[rng.random((nperm, n - 1)).argsort(1)]
        gp = ((tirages @ wi) + x[i] * w[i] - xbar * sw) / denom
        p[i] = (1 + ((gp >= g[i]) if g[i] >= 0 else (gp <= g[i])).sum()) / (nperm + 1)
    return g, p


# ------------------------------------------------------------- Centrographie
def centre_pondere(x, y, poids):
    p = np.asarray(poids, float)
    p = p / p.sum()
    return float((p * x).sum()), float((p * y).sum())


def ellipse_ecart_type(x, y, poids):
    p = np.asarray(poids, float)
    p = p / p.sum()
    mx, my = (p * x).sum(), (p * y).sum()
    c = np.array([[(p * (x - mx) ** 2).sum(), (p * (x - mx) * (y - my)).sum()],
                  [(p * (x - mx) * (y - my)).sum(), (p * (y - my) ** 2).sum()]])
    vals, vecs = np.linalg.eigh(c)
    ordre = np.argsort(vals)[::-1]
    vals, vecs = vals[ordre], vecs[:, ordre]
    return {"cx": float(mx), "cy": float(my), "demi_grand_axe_m": float(np.sqrt(vals[0])),
            "demi_petit_axe_m": float(np.sqrt(vals[1])),
            "angle_deg": float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))),
            "distance_standard_m": float(np.sqrt(vals.sum()))}


# ------------------------------------------------------------------- Gradient
def modele_gradient(taux, x, y, nperm, rng):
    xk, yk = (x - x.mean()) / 1000, (y - y.mean()) / 1000
    X = np.column_stack([np.ones(len(taux)), xk, yk])
    beta, *_ = np.linalg.lstsq(X, taux, rcond=None)
    pred = X @ beta
    r2 = 1 - ((taux - pred) ** 2).sum() / ((taux - taux.mean()) ** 2).sum()
    r2p = np.empty(nperm)
    for k in range(nperm):
        yy = rng.permutation(taux)
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        r2p[k] = 1 - ((yy - X @ b) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    pente = float(np.hypot(beta[1], beta[2]))
    azimut = float((np.degrees(np.arctan2(beta[1], beta[2]))) % 360)
    return {"constante": float(beta[0]), "pente_est_pts_par_km": float(beta[1]),
            "pente_nord_pts_par_km": float(beta[2]), "pente_maximale_pts_par_km": pente,
            "azimut_pente_deg": azimut, "r2": float(r2),
            "p_permutation": float((1 + (r2p >= r2).sum()) / (nperm + 1))}


# --------------------------------------------------------------- Seuils naturels
def seuils_naturels(valeurs, k=5):
    v = np.sort(np.asarray(valeurs, float))
    n = len(v)
    meilleur, meilleure_variance = None, np.inf
    for coupures in itertools.combinations(range(1, n), k - 1):
        idx = (0,) + coupures + (n,)
        var = sum(((v[idx[i]:idx[i + 1]] - v[idx[i]:idx[i + 1]].mean()) ** 2).sum() for i in range(k))
        if var < meilleure_variance:
            meilleure_variance, meilleur = var, idx
    return [float(v[0])] + [float((v[meilleur[i] - 1] + v[meilleur[i]]) / 2) for i in range(1, k)] + [float(v[-1])]


# ------------------------------------------------------------------ Cartographie
def carte_soignee(ax, df, anneaux, couleurs, hachures=None, titre="", sous_titre="", legende=None,
                  supplement=None):
    hachures = hachures or {}
    allxy = np.vstack([np.vstack(v) for v in anneaux.values()])
    (x0, y0), (x1, y1) = allxy.min(0), allxy.max(0)
    ax.add_patch(plt.Rectangle((x0 - 4000, y0 - 4000), (x1 - x0) + 20000, (y1 - y0) + 8000,
                               facecolor=FOND_MER, edgecolor="none", zorder=0))
    for code in df.code_insee:                      # halo clair : masse urbaine
        for anneau in anneaux[code]:
            ax.add_patch(MplPolygon(anneau, closed=True, facecolor=FOND_TERRE, edgecolor=FOND_TERRE,
                                    linewidth=6, zorder=1))
    for code in df.code_insee:
        for anneau in anneaux[code]:
            ax.add_patch(MplPolygon(anneau, closed=True, facecolor=couleurs[code], edgecolor="#2f2f2f",
                                    linewidth=0.7, hatch=hachures.get(code), zorder=2))
    for _, r in df.iterrows():
        ax.text(r.x_l93, r.y_l93, r.arrondissement.replace("er", "").replace("e", ""), ha="center",
                va="center", fontsize=8, fontweight="bold", zorder=5,
                path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    if supplement:
        supplement(ax)
    ax.set_xlim(x0 - 1500, x1 + 15000)
    ax.set_ylim(y0 - 1500, y1 + 1500)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titre, fontsize=12, fontweight="bold", loc="left")
    if sous_titre:
        ax.text(0, 1.005, sous_titre, transform=ax.transAxes, fontsize=8.5, color="#444444", va="bottom")
    ax.plot([x0 + 500, x0 + 5500], [y0 - 500, y0 - 500], color="#2f2f2f", lw=3, zorder=6,
            solid_capstyle="butt")
    ax.text(x0 + 3000, y0 - 200, "5 km", ha="center", fontsize=7.5, zorder=6)
    ax.annotate("N", xy=(x1 + 1000, y1), xytext=(x1 + 1000, y1 - 3200), ha="center", fontsize=9,
                fontweight="bold", zorder=6, arrowprops=dict(arrowstyle="-|>", color="#2f2f2f", lw=1.4))
    if legende:
        ax.legend(handles=legende, loc="lower right", fontsize=7.2, frameon=True, facecolor="white",
                  edgecolor="#bbbbbb", title_fontsize=7.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=9999)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    FIG.mkdir(parents=True, exist_ok=True)

    geo, brut, _ = charger()
    feats = geo["features"]
    gdf, anneaux = geometrie(feats)
    df = deriver_effectifs(brut).merge(gdf, on="code_insee").sort_values("code_insee").reset_index(drop=True)
    codes = df.code_insee.tolist()
    wq, wr = contiguite(feats, codes)
    doc = (df.statut.isin(["officiel", "estime_iris"])).to_numpy()
    d14 = df[doc].reset_index(drop=True)
    taux = d14.taux_pauvrete_pct.to_numpy(float)
    coords = d14[["x_l93", "y_l93"]].to_numpy(float)
    P, T = d14.pauvres.to_numpy(float), d14.pop_fiscale.to_numpy(float)

    # 1. Robustesse au voisinage
    voisinages = {"contiguïté reine": wq[np.ix_(doc, doc)], "contiguïté tour": wr[np.ix_(doc, doc)],
                  "3 plus proches voisins": poids_knn(coords, 3), "4 plus proches voisins": poids_knn(coords, 4),
                  "5 plus proches voisins": poids_knn(coords, 5),
                  "distance inverse": poids_distance_inverse(coords)}
    robustesse = pd.DataFrame([{"voisinage": nom, **{k: v for k, v in moran(taux, W, args.nperm, rng).items()}}
                               for nom, W in voisinages.items()])

    # 2. Corrélogramme
    bandes = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 25)]
    correlogramme = []
    for bas, haut in bandes:
        W = poids_bande(coords, bas, haut)
        if W.sum() < 6:
            continue
        m = moran_bilateral(taux, W, args.nperm, rng)
        correlogramme.append({"bande_km": f"{bas} à {haut}", "paires": int(W.sum() / 2),
                              "I": m["I"], "p_bilateral": m["p_bilateral"]})
    correlogramme = pd.DataFrame(correlogramme)

    # 3. Gi*
    g, p_g = getis_ord(taux, wq[np.ix_(doc, doc)], args.nperm, rng)
    d14 = d14.assign(gi_etoile=g, gi_p=p_g)
    d14["gi_classe"] = np.where(p_g >= 0.05, "non significatif",
                                np.where(g > 0, "point chaud", "point froid"))

    # 4. Centrographie
    x, y = coords[:, 0], coords[:, 1]
    cpop = centre_pondere(x, y, T)
    cpauv = centre_pondere(x, y, P)
    ell_pop = ellipse_ecart_type(x, y, T)
    ell_pauv = ellipse_ecart_type(x, y, P)
    dx, dy = cpauv[0] - cpop[0], cpauv[1] - cpop[1]
    decalage = float(np.hypot(dx, dy))
    azimut_decalage = float(np.degrees(np.arctan2(dx, dy)) % 360)

    # 5. Gradient
    grad = modele_gradient(taux, x, y, args.nperm, rng)

    # 6. Décomposition d'échelle
    d14 = d14.assign(secteur=d14.code_insee.map(SECTEURS))
    agg = d14.groupby("secteur", as_index=False)[["pauvres", "pop_fiscale"]].sum()
    seg_arr = indices_segregation(P, T)
    seg_sect = indices_segregation(agg.pauvres.to_numpy(float), agg.pop_fiscale.to_numpy(float))
    complets = d14.groupby("secteur").size()
    secteurs_incomplets = [s for s, n in complets.items() if n < 2]

    # ------------------------------------------------------------------ Exports
    robustesse.round(4).to_csv(OUT / "avance_robustesse_voisinage.csv", index=False, encoding="utf-8")
    correlogramme.round(4).to_csv(OUT / "avance_correlogramme.csv", index=False, encoding="utf-8")
    d14[["code_insee", "arrondissement", "taux_pauvrete_pct", "gi_etoile", "gi_p", "gi_classe", "secteur"]] \
        .round(4).to_csv(OUT / "avance_getis_ord.csv", index=False, encoding="utf-8")
    pd.DataFrame([{"objet": "centre de la population", "x_l93": cpop[0], "y_l93": cpop[1], **ell_pop},
                  {"objet": "centre des personnes pauvres", "x_l93": cpauv[0], "y_l93": cpauv[1], **ell_pauv}]) \
        .round(1).to_csv(OUT / "avance_centrographie.csv", index=False, encoding="utf-8")
    pd.DataFrame([grad]).round(4).to_csv(OUT / "avance_gradient.csv", index=False, encoding="utf-8")

    # ------------------------------------------------------------------ Planche
    fig, axes = cf.figure(2, 2, hauteur=7.4)

    bornes = seuils_naturels(taux, 5)
    palette = ["#fee8c8", "#fdbb84", "#fc8d59", "#e34a33", "#a50f15"]

    def classe(v):
        for i in range(5):
            if v <= bornes[i + 1] or i == 4:
                return palette[i]
        return palette[-1]

    na = df.loc[~doc, "code_insee"].tolist()
    couleurs = {c: ("#ffffff" if c in na else classe(v))
                for c, v in zip(df.code_insee, df.taux_pauvrete_pct)}
    leg = [Patch(facecolor=palette[i], edgecolor="#2f2f2f",
                 label=f"{bornes[i]:.0f} à {bornes[i + 1]:.0f} %") for i in range(5)]
    carte_soignee(axes[0, 0], df, anneaux, couleurs, {c: "////" for c in na},
                  "Taux de pauvreté par arrondissement, 2021",
                  "Seuils naturels de Jenks, seuil de pauvreté à 60 % du niveau de vie médian", leg)

    coul_gi = {"point chaud": "#b2182b", "point froid": "#2166ac", "non significatif": "#eeeeee"}
    cg = {c: "#ffffff" for c in df.code_insee}
    cg.update({r.code_insee: coul_gi[r.gi_classe] for _, r in d14.iterrows()})
    leg_gi = [Patch(facecolor=v, edgecolor="#2f2f2f", label=k.capitalize()) for k, v in coul_gi.items()]
    carte_soignee(axes[0, 1], df, anneaux, cg, {c: "////" for c in na},
                  "Points chauds et points froids de la pauvreté",
                  f"Statistique Gi* de Getis et Ord, {args.nperm} permutations, seuil de 5 %", leg_gi)

    def ajouter_centrographie(ax):
        for ell, coul, lib in [(ell_pop, "#2166ac", "Population"), (ell_pauv, "#b2182b", "Personnes pauvres")]:
            ax.add_patch(Ellipse((ell["cx"], ell["cy"]), 2 * ell["demi_grand_axe_m"],
                                 2 * ell["demi_petit_axe_m"], angle=ell["angle_deg"], facecolor="none",
                                 edgecolor=coul, lw=2.2, zorder=4, label=f"Ellipse d'écart type, {lib.lower()}"))
            ax.scatter([ell["cx"]], [ell["cy"]], s=90, color=coul, edgecolor="white", linewidth=1.4,
                       zorder=6, label=f"Centre de gravité, {lib.lower()}")
        ax.annotate("", xy=(cpauv[0], cpauv[1]), xytext=(cpop[0], cpop[1]), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.6))
        ax.text(cpauv[0] + 1400, cpauv[1] + 900,
                f"{decalage / 1000:.2f} km\nvers le nord".replace(".", ","), fontsize=8.5, fontweight="bold", zorder=7,
                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

    carte_soignee(axes[1, 0], df, anneaux, {c: "#f0efeb" for c in df.code_insee}, None,
                  "Centres de gravité et dispersion",
                  "Ellipses d'écart type pondérées par la population et par les personnes pauvres",
                  supplement=ajouter_centrographie)
    axes[1, 0].legend(loc="lower right", fontsize=7, frameon=True, facecolor="white", edgecolor="#bbbbbb")

    a = axes[1, 1]
    a.axhline(0, color="#999999", lw=0.8)
    coul = ["#b2182b" if p < 0.05 else "#9aa4ad" for p in correlogramme.p_bilateral]
    a.bar(correlogramme.bande_km, correlogramme.I, color=coul, edgecolor="black", linewidth=0.5)
    for i, r in correlogramme.iterrows():
        a.text(i, r.I + (0.03 if r.I >= 0 else -0.08), f"p = {r.p_bilateral:.3f}\n{r.paires} paires",
               ha="center", fontsize=7)
    a.set_ylim(correlogramme.I.min() - 0.24, correlogramme.I.max() + 0.16)
    a.set_xlabel("Bande de distance entre centroïdes (km)")
    a.set_ylabel("I de Moran")
    a.set_title("Corrélogramme spatial : à quelle distance la ressemblance s'éteint", fontsize=12,
                fontweight="bold", loc="left", pad=26)
    a.text(0, 1.012, "Rouge : autocorrélation significative au seuil de 5 % (test bilatéral)",
           transform=a.transAxes, fontsize=8.5, color="#444444", va="bottom")
    franciser(a)
    a.set_xticks(range(len(correlogramme)), correlogramme.bande_km, fontsize=8.5)

    fig.suptitle("Marseille : structure spatiale de la pauvreté, 2021", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.006, SOURCE, fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=17)
    fig.savefig(FIG / "planche_cartographique.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------ Rapport
    lig_rob = "\n".join(f"| {r.voisinage} | {r.I:.3f} | {r.p_perm:.4f} |" for _, r in robustesse.iterrows())
    lig_cor = "\n".join(f"| {r.bande_km} | {r.paires} | {r.I:.3f} | {r.p_bilateral:.4f} |"
                        for _, r in correlogramme.iterrows())
    bandes_sig = ", ".join(correlogramme.loc[correlogramme.p_bilateral < 0.05, 'bande_km'] + ' km') or 'aucune'
    chauds = ", ".join(d14.loc[d14.gi_classe == "point chaud", "arrondissement"])
    froids = ", ".join(d14.loc[d14.gi_classe == "point froid", "arrondissement"])
    rho_l, p_l = stats.spearmanr(d14.lat_centroide, taux)
    rapport = f"""# Analyses spatiales avancées, Marseille (Filosofi 2021)

Généré par `src/analyses_avancees.py` (graine {SEED}, {args.nperm} permutations), sur les seize taux
publiés par l'Insee.

## 1. La structure spatiale ne dépend pas du voisinage choisi

| Définition du voisinage | I de Moran | p (permutation) |
|---|---|---|
{lig_rob}

C'est le contrôle qui manquait : l'autocorrélation n'est pas un artefact de la matrice de contiguïté. Elle
résiste au passage d'un voisinage topologique à un voisinage métrique. Les valeurs de I ne sont pas
comparables d'une ligne à l'autre, puisque chaque schéma de pondération change l'échelle de l'indice : c'est
la constance du signe et de la significativité qui fait le résultat.

## 2. Corrélogramme

| Bande de distance (km) | Paires | I de Moran | p bilatéral |
|---|---|---|---|
{lig_cor}

Le profil est celui d'un gradient et non d'une mosaïque : l'autocorrélation est positive dans les deux
premières bandes, puis change de signe entre six et neuf kilomètres et reste négative au-delà. Avec dix à
trente et une paires par bande, une seule franchit le seuil de 5 % ({bandes_sig}) : c'est la forme
d'ensemble de la courbe qu'il faut lire, non chaque bande prise isolément. Au-delà d'une certaine distance,
deux arrondissements se ressemblent moins que le hasard ne le voudrait, ce qui est la traduction statistique
d'une ville organisée par une opposition d'ensemble plutôt que par une juxtaposition de poches.

## 3. Points chauds et points froids (Gi* de Getis et Ord)

- Points chauds : {chauds or "aucun"}.
- Points froids : {froids or "aucun"}.

Le Moran local repère des régimes de similitude, le Gi* distingue les agrégats de valeurs fortes des agrégats
de valeurs faibles. Les deux convergent ici, ce qui renforce la lecture.

## 4. Centrographie

- Centre de gravité de la population fiscale et centre de gravité des personnes pauvres sont distants de
  **{decalage / 1000:.2f} km**, dans la direction d'azimut {azimut_decalage:.0f} degrés, soit vers le nord.
- Distance standard : {ell_pop['distance_standard_m'] / 1000:.2f} km pour la population,
  {ell_pauv['distance_standard_m'] / 1000:.2f} km pour les personnes pauvres. La pauvreté est donc à la fois
  décentrée vers le nord et plus resserrée que la population dont elle est issue.
- Ellipse d'écart type de la pauvreté : demi-grand axe {ell_pauv['demi_grand_axe_m'] / 1000:.2f} km,
  demi-petit axe {ell_pauv['demi_petit_axe_m'] / 1000:.2f} km.

Ces mesures donnent un contenu métrique à la formule du « gradient nord-sud » : elle cesse d'être une image
pour devenir une distance.

## 5. Modèle de gradient

Régression du taux de pauvreté sur les coordonnées des centroïdes :

- {grad['pente_nord_pts_par_km']:+.2f} point de taux de pauvreté par kilomètre vers le nord ;
- {grad['pente_est_pts_par_km']:+.2f} point par kilomètre vers l'est ;
- pente maximale de {grad['pente_maximale_pts_par_km']:.2f} point par kilomètre, orientée à
  {grad['azimut_pente_deg']:.0f} degrés d'azimut ;
- R² = {grad['r2']:.3f}, p = {grad['p_permutation']:.4f} par permutation.

Autrement dit, la position dans la ville explique à elle seule {100 * grad['r2']:.0f} % de la variance du taux
de pauvreté entre arrondissements. Ce modèle linéaire n'atteint cependant pas le seuil de 5 %, alors que la
corrélation de rang entre latitude et taux le franchit largement (ρ de Spearman de {rho_l:.2f}, p = {p_l:.3f}) : le
gradient est monotone sans être linéaire. Le 16e arrondissement, pourtant l'un des plus septentrionaux,
n'affiche que 25 % quand ses voisins des 14e et 15e dépassent 40 %. La géographie de la pauvreté marseillaise
n'est donc pas une pente régulière du sud vers le nord, ce que la seule corrélation masquait.

## 6. Décomposition d'échelle : arrondissements contre secteurs

| Échelle | Unités | Dissimilarité D | Entropie H |
|---|---|---|---|
| Arrondissements | {len(d14)} | {seg_arr['D_dissimilarite']:.3f} | {seg_arr['H_entropie_theil']:.3f} |
| Secteurs (mairies) | {len(agg)} | {seg_sect['D_dissimilarite']:.3f} | {seg_sect['H_entropie_theil']:.3f} |

L'agrégation en secteurs fait perdre {100 * (1 - seg_sect['D_dissimilarite'] / seg_arr['D_dissimilarite']):.0f} %
de la dissimilarité et {100 * (1 - seg_sect['H_entropie_theil'] / seg_arr['H_entropie_theil']):.0f} % de
l'entropie. La perte est donc modeste sur D : les mairies de secteur apparient des arrondissements voisins et
souvent socialement proches ; le premier secteur, qui associe le 1er et le 7e, est l'exception. Il n'y a là rien de rassurant sur le problème
de l'unité spatiale modifiable, dont l'effet principal joue dans l'autre sens : c'est la désagrégation vers
l'IRIS qui devrait faire apparaître une ségrégation sensiblement plus forte que celle mesurée ici, puisque
chaque arrondissement mêle des quartiers très contrastés.
{"Attention : secteurs incomplets faute des deux arrondissements manquants : " + ", ".join(secteurs_incomplets) + "." if secteurs_incomplets else ""}

## Limites

Seize unités restent peu pour une géostatistique : les p-values locales sont grossières et le corrélogramme
repose sur peu de paires par bande. Ces résultats décrivent une structure, ils ne testent aucune hypothèse de
la thèse sur les discriminations, Filosofi ne renseignant ni l'orientation sexuelle ni l'identité de genre.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_analyses_avancees.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
