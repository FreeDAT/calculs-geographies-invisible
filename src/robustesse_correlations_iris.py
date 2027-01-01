#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustesse des corrélations de rang entre IRIS à l'autocorrélation spatiale (section 6.6.2).

Les p-valeurs usuelles d'une corrélation de rang supposent des unités indépendantes. Or les
indicateurs d'IRIS sont fortement autocorrélés (I de Moran de 0,4 à 0,9). Deux contrôles :

 1. ajustement approché de la taille d'échantillon effective, dans l'esprit de Clifford, Richardson
    et Hémon (1989) et de Dutilleul (1993) : n_eff = n (1 - Ix Iy) / (1 + Ix Iy), où Ix et Iy sont
    les I de Moran des rangs (voisinage : six plus proches centroïdes), puis test t à n_eff - 2 ddl.
    C'est une approximation, pas le test exact de ces auteurs, qui exige un estimateur de la
    covariance spatiale ;
 2. test de permutation par translation torique d'une des deux variables (999 translations,
    structure spatiale conservée). Il est plus conservateur : il retire aussi les tendances
    d'ensemble que les deux variables partagent.

Les centroïdes sont la moyenne des sommets des contours IGN (approximation, sans pondération par la
surface). Usage : python src/robustesse_correlations_iris.py. Graine fixe.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

RACINE = Path(__file__).resolve().parent.parent
GRAINE = 20261221
PAIRES = [
    ("part_sans_voiture", "part_ouvriers", "ménages sans voiture et ouvrier·es"),
    ("part_TCOM", "part_ouvriers", "transports en commun et ouvrier·es"),
    ("part_hlm", "taux_chomage", "logement social et chômage"),
    ("part_suroccupes", "part_ouvriers", "suroccupation et ouvrier·es"),
    ("part_sans_voiture", "distance_ressources_km", "ménages sans voiture et distance aux lieux ressources"),
]


def centroide(geom):
    pts = []

    def parcourir(c):
        if isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for x in c:
                parcourir(x)

    parcourir(geom["coordinates"])
    return np.array(pts).mean(0)


def main():
    g = json.load(open(RACINE / "data" / "raw" / "iris_marseille_contours.geojson"))
    cen = pd.DataFrame([{"IRIS": int(f["properties"]["code"]), "lon": centroide(f["geometry"])[0],
                         "lat": centroide(f["geometry"])[1]} for f in g["features"]])
    a = pd.read_csv(RACINE / "outputs" / "iris_multitheme.csv").merge(cen, on="IRIS", how="left")
    a = a[a.lon.notna()].reset_index(drop=True)
    xy = np.column_stack([a.lon * np.cos(np.radians(43.3)), a.lat]) * 111.0
    rng = np.random.default_rng(GRAINE)
    sorties = []
    for x, yv, lab in PAIRES:
        d = a[[x, yv]].dropna()
        idx = d.index.to_numpy()
        xs, ys = d[x].to_numpy(), d[yv].to_numpy()
        m = len(d)
        rho, p = stats.spearmanr(xs, ys)
        X = xy[idx]
        arbre = cKDTree(X)
        _, nb = arbre.query(X, k=7)
        nb = nb[:, 1:]

        def moran(z):
            z = z - z.mean()
            return (z * z[nb].mean(1)).sum() / (z * z).sum()

        Ix, Iy = moran(stats.rankdata(xs)), moran(stats.rankdata(ys))
        neff = m * (1 - Ix * Iy) / (1 + Ix * Iy)
        t = rho * np.sqrt((neff - 2) / (1 - rho ** 2))
        pc = 2 * (1 - stats.t.cdf(abs(t), neff - 2))
        etendue = X.max(0) - X.min(0)
        sim = []
        for _ in range(999):
            dec = rng.uniform(0, 1, 2) * etendue
            q = X.min(0) + ((X - X.min(0) + dec) % etendue)
            _, j = arbre.query(q)
            sim.append(stats.spearmanr(xs, ys[j])[0])
        pt = (1 + (np.abs(np.array(sim)) >= abs(rho)).sum()) / 1000
        sorties.append({"association": lab, "n": m, "rho de Spearman": round(rho, 2), "p nominal": p,
                        "I de Moran des rangs, x": round(Ix, 2), "I de Moran des rangs, y": round(Iy, 2),
                        "taille d'échantillon effective": round(neff), "p avec taille effective": pc,
                        "p par translation torique": pt})
    s = pd.DataFrame(sorties)
    s.to_csv(RACINE / "outputs" / "robustesse_correlations_iris.csv", index=False, encoding="utf-8")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
