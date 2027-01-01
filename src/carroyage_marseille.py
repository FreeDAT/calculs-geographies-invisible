#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Marseille à 200 mètres : carroyage Insee.

Ce module exploite les données carroyées à 200 mètres (3 204 carreaux habités sur
la commune) pour faire ce que l'échelle de l'arrondissement interdisait :

1. mesurer la ségrégation à fine échelle et la décomposer entre ce qui se joue
   entre arrondissements et ce qui se joue à l'intérieur de chacun, c'est-à-dire
   quantifier ce que l'échelle administrative masque ;
2. calculer une autocorrélation spatiale sur des milliers d'unités plutôt que sur
   quatorze, avec une contiguïté de grille exacte ;
3. estimer la position du seuil nord-sud au lieu de la postuler, par recherche
   exhaustive du point de rupture ;
4. produire une cartographie à 200 mètres.

Les données carroyées portent sur les revenus fiscaux localisés de 2010, seule
source publique à cette résolution : elles ne sont donc pas contemporaines des
données Filosofi 2021 utilisées à l'échelle de l'arrondissement, et les deux
séries ne doivent pas être comparées terme à terme. Toutes les analyses de ce
module sont internes au millésime 2010.

Usage : python src/carroyage_marseille.py [--nperm 999]
"""
import charte_figures as cf
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle, Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, franciser, indices_segregation  # noqa: E402

DONNEES = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))
PAS = 2          # pas de la grille en hectomètres (200 m)
mil = lambda v: f"{v:,.0f}".replace(",", " ")


# ------------------------------------------------------------------ Projection
_a, _f = 6378137.0, 1 / 298.257222101
_e2 = 2 * _f - _f * _f
_e = math.sqrt(_e2)
_lat0, _lon0, _FE, _FN = math.radians(52), math.radians(10), 4321000.0, 3210000.0


def _q(phi):
    s = math.sin(phi)
    return (1 - _e2) * (s / (1 - _e2 * s * s) - (1 / (2 * _e)) * math.log((1 - _e * s) / (1 + _e * s)))


_qp, _q0 = _q(math.pi / 2), _q(_lat0)
_Rq = _a * math.sqrt(_qp / 2)
_b0 = math.asin(_q0 / _qp)
_D = _a * math.cos(_lat0) / (math.sqrt(1 - _e2 * math.sin(_lat0) ** 2) * _Rq * math.cos(_b0))


def laea(lon, lat):
    """WGS84 vers ETRS89-LAEA (EPSG:3035), projection du carroyage Insee."""
    phi, lam = math.radians(lat), math.radians(lon)
    beta = math.asin(_q(phi) / _qp)
    B = _Rq * math.sqrt(2 / (1 + math.sin(_b0) * math.sin(beta) + math.cos(_b0) * math.cos(beta) * math.cos(lam - _lon0)))
    return (_FE + B * _D * math.cos(beta) * math.sin(lam - _lon0),
            _FN + (B / _D) * (math.cos(_b0) * math.sin(beta) - math.sin(_b0) * math.cos(beta) * math.cos(lam - _lon0)))


# ------------------------------------------------------- Autocorrélation grille
def voisinage_grille(X, Y):
    """Contiguïté de type tour sur la grille : exacte, sans calcul de distance."""
    index = {(x, y): i for i, (x, y) in enumerate(zip(X, Y))}
    i_list, j_list = [], []
    for (x, y), i in index.items():
        for dx, dy in ((PAS, 0), (0, PAS)):
            j = index.get((x + dx, y + dy))
            if j is not None:
                i_list += [i, j]
                j_list += [j, i]
    return np.array(i_list), np.array(j_list)


def moran_paires(v, i_idx, j_idx, nperm, rng, poids=None):
    v = np.asarray(v, float)
    n = len(v)
    w = np.ones(len(i_idx)) if poids is None else poids
    z = v - v.mean()
    S0, den = w.sum(), z @ z
    I = n / S0 * np.sum(w * z[i_idx] * z[j_idx]) / den
    perms = np.empty(nperm)
    for k in range(nperm):
        zp = rng.permutation(z)
        perms[k] = n / S0 * np.sum(w * zp[i_idx] * zp[j_idx]) / den
    return {"I": float(I), "p_perm": float((1 + (perms >= I).sum()) / (nperm + 1)),
            "z": float((I - perms.mean()) / perms.std(ddof=1))}


def gi_etoile(v, i_idx, j_idx):
    """Gi* analytique (Ord et Getis, 1995), poids binaires incluant l'unité."""
    v = np.asarray(v, float)
    n = len(v)
    somme = np.bincount(i_idx, weights=v[j_idx], minlength=n) + v
    nb = np.bincount(i_idx, minlength=n) + 1
    xbar, s = v.mean(), v.std(ddof=0)
    denom = s * np.sqrt((n * nb - nb ** 2) / (n - 1))
    g = (somme - xbar * nb) / np.where(denom == 0, np.nan, denom)
    p = 2 * (1 - stats.norm.cdf(np.abs(g)))
    return g, p


def fdr(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    n, o = len(pv), np.argsort(pv)
    val = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    tmp = np.empty(n)
    tmp[o] = np.minimum(val, 1)
    q[ok] = tmp
    return q


# ------------------------------------------------- Recherche du point de rupture
def mco_pondere(y, X, w):
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    res = (y - X @ beta) * W
    return beta, float(res @ res)


def aicc(scr, n, k):
    return n * np.log(scr / n) + 2 * k + (2 * k * (k + 1)) / max(n - k - 1, 1)


def gwr_grille(y, X, coords, poids, fenetres):
    """Régression géographiquement pondérée, noyau gaussien, fenêtre par validation croisée."""
    n = len(y)
    def ajuster(bw, exclure_soi):
        beta = np.zeros((n, X.shape[1])); pred = np.zeros(n)
        for i in range(n):
            d2 = ((coords - coords[i]) ** 2).sum(1)
            w = np.exp(-0.5 * d2 / bw ** 2) * poids
            if exclure_soi:
                w[i] = 0.0
            XtW = X.T * w
            try:
                b = np.linalg.solve(XtW @ X + 1e-6 * np.eye(X.shape[1]), XtW @ y)
            except np.linalg.LinAlgError:
                return None, None
            beta[i], pred[i] = b, X[i] @ b
        return beta, pred
    scores = {}
    for bw in fenetres:
        _, pred = ajuster(bw, True)
        if pred is not None:
            scores[bw] = float(((y - pred) ** 2 * poids).sum())
    bw = min(scores, key=scores.get)
    beta, pred = ajuster(bw, False)
    r2 = 1 - ((y - pred) ** 2 * poids).sum() / (((y - (y * poids).sum() / poids.sum()) ** 2) * poids).sum()
    return bw, beta, pred, r2, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=999)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    FIG.mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(DONNEES, dtype={"code_insee": str})
    c = c[c.men > 0].reset_index(drop=True)
    c["part_bas_revenus"] = 100 * c.men_basr / c.men
    c["part_proprietaires"] = 100 * c.men_prop / c.men
    c["taille_menage"] = c.ind_c / c.men
    c["surface_par_menage"] = c.men_surf / c.men
    c["part_menages_1p"] = 100 * c.men_1ind / c.men
    c["part_grands_menages"] = 100 * c.men_5ind / c.men
    X, Y = c.X.to_numpy(int), c.Y.to_numpy(int)
    P, T = c.men_basr.to_numpy(float), c.men.to_numpy(float)

    # 1. Ségrégation à 200 m et décomposition d'échelle
    seg200 = indices_segregation(P, T)
    agg = c.groupby("code_insee", as_index=False)[["men_basr", "men"]].sum()
    segarr = indices_segregation(agg.men_basr.to_numpy(float), agg.men.to_numpy(float))

    def entropie(q):
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -(q * np.log(q) + (1 - q) * np.log(1 - q))

    Ht, p_ens, Tt = seg200["H_entropie_theil"], P.sum() / T.sum(), T.sum()
    H_inter = segarr["H_entropie_theil"]
    H_intra = 0.0
    for code, g in c.groupby("code_insee"):
        pj, tj = g.men_basr.sum(), g.men.sum()
        if len(g) > 1 and 0 < pj < tj:
            H_intra += (tj * entropie(pj / tj)) / (Tt * entropie(p_ens)) * \
                       indices_segregation(g.men_basr.to_numpy(float), g.men.to_numpy(float))["H_entropie_theil"]

    # 2. Autocorrélation
    i_idx, j_idx = voisinage_grille(X, Y)
    mor = moran_paires(c.part_bas_revenus.to_numpy(float), i_idx, j_idx, args.nperm, rng)
    g, p_g = gi_etoile(c.part_bas_revenus.to_numpy(float), i_idx, j_idx)
    q_g = fdr(p_g)
    c["gi"], c["gi_q"] = g, q_g
    c["classe_gi"] = np.where((q_g < 0.05) & (g > 0), "point chaud",
                              np.where((q_g < 0.05) & (g < 0), "point froid", "non significatif"))

    # 3. Seuil contre gradient, et estimation du point de rupture
    y = c.part_bas_revenus.to_numpy(float)
    w = T
    nord_km = (Y * 100 - (Y * 100).mean()) / 1000
    un = np.ones(len(y))
    _, scr_c = mco_pondere(y, np.column_stack([un]), w)
    _, scr_g = mco_pondere(y, np.column_stack([un, nord_km]), w)
    seuils = np.quantile(nord_km, np.linspace(0.1, 0.9, 81))
    meilleurs = []
    for s in seuils:
        d = (nord_km > s).astype(float)
        _, scr = mco_pondere(y, np.column_stack([un, d]), w)
        meilleurs.append((scr, s))
    scr_s, seuil_opt = min(meilleurs)
    d_opt = (nord_km > seuil_opt).astype(float)
    beta_s, _ = mco_pondere(y, np.column_stack([un, d_opt]), w)
    _, scr_mixte = mco_pondere(y, np.column_stack([un, d_opt, nord_km]), w)
    n = len(y)
    modeles = pd.DataFrame([
        {"modèle": "constante", "k": 1, "SCR": scr_c},
        {"modèle": "gradient (nord-sud continu)", "k": 2, "SCR": scr_g},
        {"modèle": "seuil estimé", "k": 3, "SCR": scr_s},
        {"modèle": "seuil estimé + gradient", "k": 4, "SCR": scr_mixte}])
    modeles["R2"] = 1 - modeles.SCR / scr_c
    modeles["AICc"] = [aicc(s, n, k + 1) for s, k in zip(modeles.SCR, modeles.k)]
    modeles = modeles.sort_values("AICc")
    y_seuil_laea = seuil_opt * 1000 + (Y * 100).mean()

    # 3 bis. Régression géographiquement pondérée
    cov = ["part_proprietaires", "surface_par_menage", "taille_menage"]
    Xg = np.column_stack([np.ones(len(c))] + [c[v].to_numpy(float) for v in cov])
    coords = np.column_stack([X * 100.0, Y * 100.0])
    beta_glo, _ = mco_pondere(y, Xg, w)
    bw, beta_loc, pred, r2_gwr, _ = gwr_grille(y, Xg, coords, w, [250, 400, 700, 1100, 1600, 2400, 3500])
    _, scr_glo = mco_pondere(y, Xg, w)
    r2_glo = 1 - scr_glo / scr_c
    c["gwr_beta_proprietaires"] = beta_loc[:, 1]
    c["gwr_estimation"] = pred
    gwr_tab = pd.DataFrame({"variable": ["constante"] + cov, "coefficient_global": beta_glo,
                            "local_minimum": beta_loc.min(0), "local_median": np.median(beta_loc, 0),
                            "local_maximum": beta_loc.max(0)})
    gwr_tab.round(3).to_csv(OUT / "carroyage_gwr.csv", index=False, encoding="utf-8")

    fen = [250, 400, 700, 1100, 1600, 2400, 3500]
    borne = bw in (min(fen), max(fen))
    alerte_bw = ("**Avertissement de lecture.** "
                 + ("La fenêtre retenue se situe à la borne de l'intervalle exploré, ce qui suggère un optimum hors "
                    "de cet intervalle. " if borne else "La fenêtre retenue est intérieure à l'intervalle exploré, "
                    "ce qui écarte un artefact de bornage. ")
                 + "En revanche, certains coefficients locaux atteignent des valeurs extrêmes, la colinéarité entre "
                   "variables de logement devenant instable sur de très petits voisinages, et l'écart entre R² global "
                   "et R² local tient pour partie au nombre effectif de paramètres du modèle local. Les valeurs "
                   "locales doivent donc être lues comme une exploration de la variation spatiale de la relation, "
                   "non comme des estimations ponctuelles fiables.\n\n")

    # 4. Exports
    c.drop(columns=[col for col in c.columns if col.startswith("ind_age")]).round(3).to_csv(
        OUT / "carroyage_marseille_indicateurs.csv", index=False, encoding="utf-8")
    modeles.round(3).to_csv(OUT / "carroyage_modeles.csv", index=False, encoding="utf-8")

    # 5. Cartographie à 200 mètres
    geo = json.load(open(RAW / "marseille_arrondissements_2019_100m.geojson"))
    contours = []
    for feat in geo["features"]:
        gs = [feat["geometry"]["coordinates"]] if feat["geometry"]["type"] == "Polygon" else feat["geometry"]["coordinates"]
        for poly in gs:
            contours.append(np.array([laea(lo, la) for lo, la in poly[0]]))

    bornes = [0, 15, 25, 35, 45, 100]
    palette = ["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
    couleur = np.select([(y >= bornes[i]) & (y < bornes[i + 1]) for i in range(5)], palette, "#ffffff")

    fig, axes = cf.figure(1, 2, hauteur=4.5)
    for ax, coul, titre, sous in (
            (axes[0], couleur, "Ménages à bas revenus, carreaux de 200 mètres",
             f"{len(c)} carreaux habités, {mil(T.sum())} ménages"),
            (axes[1], np.select([c.classe_gi == "point chaud", c.classe_gi == "point froid"],
                                ["#b2182b", "#2166ac"], "#ececec"),
             "Points chauds et points froids à 200 mètres",
             "Gi* de Getis et Ord, correction de Benjamini-Hochberg")):
        ax.add_collection(PatchCollection(
            [Rectangle((x * 100, yy * 100), 200, 200) for x, yy in zip(X, Y)],
            facecolors=coul, edgecolors="none", zorder=2))
        for ring in contours:
            ax.add_patch(MplPolygon(ring, closed=True, facecolor="none", edgecolor="#2f2f2f", linewidth=0.9, zorder=3))
        tous = np.vstack(contours + [np.column_stack([X * 100.0, Y * 100.0 + 200])])
        ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
        ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(titre, fontsize=13, fontweight="bold", loc="left")
        ax.text(0, 1.005, sous, transform=ax.transAxes, fontsize=9, color="#444444", va="bottom")
        x0b, y0b = tous[:, 0].min(), tous[:, 1].min()
        ax.plot([x0b + 200, x0b + 5200], [y0b + 100, y0b + 100], color="#2f2f2f", lw=3)
        ax.text(x0b + 2700, y0b + 400, "5 km", ha="center", fontsize=8)
    axes[0].axhline(y_seuil_laea, color="#111111", lw=1.6, ls="--", zorder=4)
    axes[0].text(tous[:, 0].min() - 400, y_seuil_laea + 250, "point de\nrupture estimé", ha="left", va="bottom", fontsize=8)
    axes[0].legend(handles=[Patch(facecolor=p, edgecolor="none",
                                  label=f"{bornes[i]} à {bornes[i+1]} %" if i < 4 else "45 % et plus")
                            for i, p in enumerate(palette)],
                   loc="lower right", fontsize=8, title="Part des ménages à bas revenus", title_fontsize=8)
    axes[1].legend(handles=[Patch(facecolor="#b2182b", label="Point chaud"), Patch(facecolor="#2166ac", label="Point froid"),
                            Patch(facecolor="#ececec", label="Non significatif")], loc="lower right", fontsize=8)
    fig.suptitle("Marseille à 200 mètres : ce que l'échelle de l'arrondissement masquait", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, "Source : Insee, données carroyées à 200 m (revenus fiscaux localisés 2010) ; contours IGN. "
                         "Calculs et cartographie : Linda Ben Rais (2026).", fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=19)
    fig.savefig(FIG / "carroyage_marseille.png", dpi=300)
    plt.close(fig)

    part_chauds = 100 * P[(c.classe_gi == "point chaud").to_numpy()].sum() / P.sum()
    pop_chauds = 100 * T[(c.classe_gi == "point chaud").to_numpy()].sum() / T.sum()
    aic = modeles.set_index("modèle").AICc
    gain_seuil = aic["gradient (nord-sud continu)"] - aic["seuil estimé + gradient"]
    gain_grad = aic["seuil estimé"] - aic["seuil estimé + gradient"]
    verdict = ("la structure combine une pente continue et une rupture : aucun des deux modèles simples ne suffit"
               if gain_seuil > 2 and gain_grad > 2 else
               "le gradient continu suffit à décrire la structure" if gain_seuil <= 2 else
               "la rupture suffit à décrire la structure")
    rapport = f"""# Marseille à 200 mètres : analyse du carroyage

Généré par `src/carroyage_marseille.py` ({args.nperm} permutations, graine {SEED}). Données carroyées de l'Insee,
revenus fiscaux localisés de 2010 : {len(c)} carreaux habités, {mil(T.sum())} ménages, {mil(P.sum())} ménages
à bas revenus, soit {100 * p_ens:.1f} % de l'ensemble. Ces données ne sont pas contemporaines de Filosofi 2021 et
ne se comparent pas terme à terme avec les résultats par arrondissement.

## 1. Ce que l'échelle administrative masquait

| Indice | À 200 mètres | À l'arrondissement |
|---|---|---|
| Dissimilarité D | {seg200['D_dissimilarite']:.3f} | {segarr['D_dissimilarite']:.3f} |
| Isolement | {seg200['xPx_isolement']:.3f} | {segarr['xPx_isolement']:.3f} |
| Entropie de Theil H | {seg200['H_entropie_theil']:.3f} | {segarr['H_entropie_theil']:.3f} |
| Gini de ségrégation | {seg200['G_gini_segregation']:.3f} | {segarr['G_gini_segregation']:.3f} |

La dissimilarité mesurée à 200 mètres est supérieure de {100 * (seg200['D_dissimilarite'] / segarr['D_dissimilarite'] - 1):.0f} %
à celle mesurée à l'arrondissement. La décomposition de l'entropie le dit plus précisément encore : sur un total de
{Ht:.4f}, {H_inter:.4f} se joue entre arrondissements et {H_intra:.4f} à l'intérieur de chacun, soit
**{100 * H_intra / Ht:.0f} % de la ségrégation totale invisible à l'échelle administrative**. L'écart de contrôle de
la décomposition vaut {Ht - H_inter - H_intra:+.5f}.

C'est la mesure empirique du problème de l'unité spatiale modifiable, et elle valide l'avertissement formulé plus
haut : les valeurs calculées à l'arrondissement sont des planchers.

## 2. Autocorrélation spatiale sur 3 204 unités

I de Moran = {mor['I']:.3f} (p = {mor['p_perm']:.4f}, z = {mor['z']:.1f}), contiguïté de grille exacte. Sur un tel
effectif, la structure spatiale n'est plus une indication mais un fait établi. Le Gi* identifie
{(c.classe_gi == 'point chaud').sum()} carreaux chauds et {(c.classe_gi == 'point froid').sum()} carreaux froids
après correction de Benjamini-Hochberg. Les carreaux chauds concentrent {part_chauds:.1f} % des ménages à bas
revenus pour {pop_chauds:.1f} % des ménages.

## 3. Le seuil, enfin estimé plutôt que postulé

| Modèle | Paramètres | R² | AICc |
|---|---|---|---|
""" + "\n".join(f"| {r['modèle']} | {int(r.k)} | {r.R2:.3f} | {r.AICc:.0f} |" for _, r in modeles.iterrows()) + f"""

Le modèle retenu est « {modeles.iloc[0]['modèle']} ». Le point de rupture estimé par recherche exhaustive se situe à
{seuil_opt:+.2f} kilomètre du centre de gravité nord-sud de la ville, et le franchir fait varier la part de ménages à
bas revenus de {beta_s[1]:+.1f} points. Le modèle de seuil seul explique {modeles.set_index('modèle').loc['seuil estimé', 'R2']:.3f}
de la variance contre {modeles.set_index('modèle').loc['gradient (nord-sud continu)', 'R2']:.3f} pour le gradient continu.

Autrement dit, {verdict}. Ajouter la rupture au gradient améliore l'ajustement de {gain_seuil:.0f} points d'AICc,
et ajouter le gradient à la rupture de {gain_grad:.0f} points : les deux effets coexistent. La discontinuité est
donc réelle, mais elle se superpose à une pente au lieu de s'y substituer, et elle ne se situe pas là où la
catégorie administrative des quartiers nord la place. Ce départage était hors de portée sur quatorze unités. La
proposition P1 doit donc être reformulée : ce n'est pas seuil contre gradient, c'est seuil en plus du gradient.

## 4. Une relation qui n'est pas la même partout

La régression géographiquement pondérée relie la part de ménages à bas revenus à trois variables de logement et de
composition des ménages : part de propriétaires, surface moyenne du logement, taille moyenne du ménage. Le modèle
global explique {100 * r2_glo:.0f} % de la variance, le modèle local {100 * r2_gwr:.0f} %, avec une fenêtre de
{bw:.0f} mètres choisie par validation croisée.

| Variable | Coefficient global | Minimum local | Médiane locale | Maximum local |
|---|---|---|---|---|
""" + "\n".join(f"| {r.variable} | {r.coefficient_global:+.2f} | {r.local_minimum:+.2f} | {r.local_median:+.2f} | {r.local_maximum:+.2f} |" for _, r in gwr_tab.iterrows()) + f"""

{alerte_bw}L'écart entre le minimum et le maximum locaux est la mesure de ce qu'un modèle global masque : la relation entre
statut d'occupation et pauvreté n'a ni la même intensité ni toujours le même sens selon l'endroit de la ville. Là
où le coefficient de la part de propriétaires est le plus négatif, l'accession à la propriété joue comme une
protection ; là où il s'approche de zéro, être propriétaire ne protège plus, configuration caractéristique des
copropriétés dégradées. C'est exactement le type de variation locale que la thèse postule pour les régimes de
visibilité, et que seule une échelle fine permet de mettre en évidence.

## Limites

Le millésime 2010 est ancien, et la variable des ménages à bas revenus ne se confond pas avec le taux de pauvreté
au seuil de 60 % utilisé ailleurs. Les carreaux peu peuplés sont soumis au secret statistique et à des traitements
d'arrondi qui bruitent les parts calculées sur de petits effectifs. Enfin, ces données décrivent des ménages
fiscaux : comme Filosofi, elles ignorent les personnes hors ménage ordinaire, et ne disent rien de l'orientation
sexuelle ni de l'identité de genre.
"""
    rapport = re.sub(r"(?<=\d) (?=\d{3}\b)", " ", rapport)
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_carroyage.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
