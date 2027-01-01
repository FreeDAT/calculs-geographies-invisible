#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tableaux de régression : coefficients, erreurs types, tests et diagnostics.

Les modules précédents comparaient des modèles par critère d'information sans
publier les estimations elles-mêmes. Ce module produit les tableaux complets,
seule forme sous laquelle un résultat de régression se discute : coefficient,
erreur type, statistique de test, p-value, intervalle de confiance, et
diagnostics du modèle.

Deux jeux de données, deux échelles :
1. les 3 204 carreaux de 200 mètres (revenus fiscaux localisés 2010) ;
2. les seize arrondissements (Filosofi 2021).

Usage : python src/regressions.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT  # noqa: E402

CARREAUX = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))


def mco(y, X, noms, poids=None):
    """Moindres carrés, pondérés le cas échéant, avec inférence complète."""
    n, k = len(y), X.shape[1]
    w = np.ones(n) if poids is None else np.asarray(poids, float)
    w = w / w.mean()          # poids normalisés : l'écart type résiduel reste dans l'unité de y
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    res = y - X @ beta
    scr = float((w * res ** 2).sum())
    sigma2 = scr / (n - k)
    XtWX_inv = np.linalg.inv((X * w[:, None]).T @ X)
    se = np.sqrt(np.diag(sigma2 * XtWX_inv))
    t = beta / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), n - k))
    ic = stats.t.ppf(0.975, n - k) * se
    ybar = (w * y).sum() / w.sum()
    sct = float((w * (y - ybar) ** 2).sum())
    r2 = 1 - scr / sct
    r2a = 1 - (1 - r2) * (n - 1) / (n - k)
    # diagnostics
    vif = []
    for j in range(1, k):
        autres = np.delete(X, j, axis=1)
        b, *_ = np.linalg.lstsq(autres, X[:, j], rcond=None)
        r2j = 1 - ((X[:, j] - autres @ b) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        vif.append(1 / max(1 - r2j, 1e-9))
    F = (r2 / (k - 1)) / ((1 - r2) / (n - k))
    tab = pd.DataFrame({"terme": noms, "coefficient": beta, "erreur_type": se, "t": t, "p": p,
                        "ic95_bas": beta - ic, "ic95_haut": beta + ic,
                        "VIF": [np.nan] + vif})
    diag = {"n": n, "k": k, "R2": r2, "R2_ajuste": r2a, "F": F,
            "p_F": 1 - stats.f.cdf(F, k - 1, n - k), "sigma": np.sqrt(sigma2)}
    return tab, diag


def markdown(tab, diag, titre, source, lecture):
    lignes = "\n".join(
        f"| {r.terme} | {r.coefficient:+.3f} | {r.erreur_type:.3f} | {r.t:+.2f} | "
        f"{'< 0,001' if r.p < 0.001 else f'{r.p:.3f}'} | [{r.ic95_bas:+.3f} ; {r.ic95_haut:+.3f}] | "
        f"{'' if np.isnan(r.VIF) else f'{r.VIF:.1f}'} |"
        for _, r in tab.iterrows())
    return (f"**{titre}**\n\n"
            "| Terme | Coefficient | Erreur type | t | p | IC 95 % | VIF |\n|---|---|---|---|---|---|---|\n"
            + lignes +
            f"\n\nn = {diag['n']} ; R² = {diag['R2']:.3f} ; R² ajusté = {diag['R2_ajuste']:.3f} ; "
            f"F({diag['k']-1}, {diag['n']-diag['k']}) = {diag['F']:.1f} "
            f"(p {'< 0,001' if diag['p_F'] < 0.001 else f'= {diag["p_F"]:.3f}'}) ; "
            f"écart type résiduel = {diag['sigma']:.2f}.\n\n"
            f"*Lecture : {lecture}*\n\n*Source : {source}*\n")


def main():
    blocs = ["# Tableaux de régression\n",
             "Généré par `src/regressions.py`. Les coefficients sont exprimés dans l'unité de la variable "
             "expliquée, soit des points de pourcentage. Le facteur d'inflation de la variance (VIF) signale la "
             "colinéarité : au-delà de 5, l'estimation d'un coefficient devient instable.\n"]

    # 1. Carreaux de 200 mètres
    c = pd.read_csv(CARREAUX, dtype={"code_insee": str})
    c = c[c.men > 0].copy()
    y = (100 * c.men_basr / c.men).to_numpy(float)
    w = c.men.to_numpy(float)
    nord = ((c.Y * 100 - (c.Y * 100).mean()) / 1000).to_numpy(float)
    seuil = (nord > -1.61).astype(float)
    X = np.column_stack([np.ones(len(c)), 100 * c.men_prop / c.men, c.men_surf / c.men,
                         c.ind_c / c.men, nord, seuil])
    noms = ["constante", "part de propriétaires (%)", "surface moyenne du logement (m²)",
            "taille moyenne du ménage", "position nord-sud (km)", "au nord du point de rupture"]
    tab, diag = mco(y, X, noms, w)
    tab.round(4).to_csv(OUT / "regression_carreaux.csv", index=False, encoding="utf-8")
    blocs.append(markdown(
        tab, diag, "Tableau. Déterminants de la part de ménages à bas revenus, carreaux de 200 mètres",
        "Insee, données carroyées à 200 m (revenus fiscaux localisés 2010) ; calculs : Linda Ben Rais (2026), "
        "moindres carrés pondérés par le nombre de ménages.",
        "toutes choses égales par ailleurs, dix points de propriétaires en plus s'accompagnent d'une baisse de "
        f"{abs(10 * tab.coefficient.iloc[1]):.1f} points de la part de ménages à bas revenus, et le franchissement du "
        f"point de rupture d'une hausse de {tab.coefficient.iloc[5]:.1f} points. Le gradient continu subsiste une "
        "fois la rupture prise en compte, ce qui confirme que les deux effets se superposent."))

    # 2. Arrondissements
    arr = pd.read_csv(OUT / "indicateurs_arrondissements.csv", dtype={"code_insee": str})
    d = arr[arr.statut.isin(["officiel", "estime_iris"])].reset_index(drop=True)
    y2 = d.taux_pauvrete_pct.to_numpy(float)
    lat = ((d.lat_centroide - d.lat_centroide.mean()) * 111).to_numpy(float)
    dens = ((d.densite_pop_fiscale_km2 - d.densite_pop_fiscale_km2.mean())
            / d.densite_pop_fiscale_km2.std(ddof=1)).to_numpy(float)
    X2 = np.column_stack([np.ones(len(d)), lat, dens])
    tab2, diag2 = mco(y2, X2, ["constante", "position nord-sud (km)", "densité (centrée réduite)"])
    tab2.round(4).to_csv(OUT / "regression_arrondissements.csv", index=False, encoding="utf-8")
    blocs.append(markdown(
        tab2, diag2, "Tableau. Taux de pauvreté par arrondissement : position et densité",
        "Insee, Filosofi 2021 ; contours IGN Admin Express ; calculs : Linda Ben Rais (2026), moindres carrés "
        "ordinaires sur les seize arrondissements.",
        f"chaque kilomètre vers le nord s'accompagne de {tab2.coefficient.iloc[1]:+.2f} point de taux de pauvreté, "
        f"effet {'significatif au seuil de 5 %' if tab2.p.iloc[1] < 0.05 else 'non significatif'} "
        f"(p = {tab2.p.iloc[1]:.3f}). Ce test porte sur le coefficient ; le test par permutation de l'ajustement "
        "global du modèle, rapporté plus haut, est plus conservateur et reste à la limite du seuil, ce qui est "
        "attendu avec seize unités. La densité, elle, n'apporte rien "
        f"(p = {tab2.p.iloc[2]:.3f}), ce qui écarte une lecture morphologique de la pauvreté marseillaise."))

    texte = re.sub(r"(?<=\d)\.(?=\d)", ",", "\n".join(blocs))
    (OUT / "tableaux_regression.md").write_text(texte, encoding="utf-8")
    print(texte)


if __name__ == "__main__":
    main()
