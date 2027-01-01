#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
La ligne de rupture freine-t-elle les déplacements domicile-travail ?

Modèle d'interaction spatiale de Poisson entre arrondissements :
    E[F_ij] = exp(b0 + b1 ln(actifs_i) + b2 ln(emplois_j) + b3 ln(d_ij) + b4 franchit_ij)
où franchit_ij vaut 1 si l'origine et la destination sont de part et d'autre de la
ligne de rupture estimée au chapitre 6. exp(b4) mesure le rapport entre les flux qui
franchissent la ligne et ceux qui ne la franchissent pas, à masses et distance égales.

Données : base complète des flux de mobilité du recensement de 2022 (Insee, 2025a), où
les 240 flux entre arrondissements distincts sont tous renseignés. La masse d'origine
est le nombre d'actif·ves occupé·es de l'arrondissement (somme de ses flux). La masse de
destination est mesurée de trois façons, pour éprouver la sensibilité du résultat :
emplois au lieu de travail du recensement de 2022 (Insee, 2025c), somme des flux
entrants de toutes origines en 2022, emplois au lieu de travail de 2023 (Insee, 2026b).
Variante de distance : distance moyenne entre résidences et emplois (IRIS), au lieu de
la distance entre centres de gravité résidentiels.

Erreurs types robustes (sandwich) ; estimation par moindres carrés repondérés.
Usage : python src/gravitaire_ligne.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, RAW  # noqa: E402

EXT = RAW.parent / "externes"
RUPTURE_KM = -1.61
COL = "NBFLUX_C22_ACTOCC15P"


def poisson(y, X, iters=100):
    beta = np.zeros(X.shape[1]); beta[0] = np.log(max(y.mean(), 1e-6))
    for _ in range(iters):
        mu = np.exp(np.clip(X @ beta, -30, 30))
        z = X @ beta + (y - mu) / mu
        XtW = X.T * mu
        nouveau = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(nouveau - beta)) < 1e-10:
            beta = nouveau; break
        beta = nouveau
    mu = np.exp(X @ beta)
    pain = np.linalg.inv((X.T * mu) @ X)
    viande = (X.T * (y - mu) ** 2) @ X
    se = np.sqrt(np.diag(pain @ viande @ pain))
    return beta, se


def donnees():
    """Paires d'arrondissements distincts : flux, distance, franchissement, masses."""
    car = pd.read_csv(RAW / "carreaux_marseille.csv", dtype={"code_insee": str})
    car = car[car.men > 0].copy()
    car["x"], car["y"] = car.X * 100 + 100, car.Y * 100 + 100
    y_rupt = (car.Y * 100 + 100).mean() + RUPTURE_KM * 1000   # centres des carreaux, comme les centres de gravité
    cen = car.groupby("code_insee").apply(lambda g: pd.Series({"x": np.average(g.x, weights=g.men),
                                                                 "y": np.average(g.y, weights=g.men)}), include_groups=False)
    cen["nord"] = cen.y > y_rupt
    codes = sorted(cen.index)
    fl = pd.read_csv(EXT / "flux_domicile_travail_2022_4dep.csv", dtype={"CODGEO": str, "DCLT": str})
    actifs = fl[fl.CODGEO.isin(codes)].groupby("CODGEO")[COL].sum()
    entrants = fl[fl.DCLT.isin(codes)].groupby("DCLT")[COL].sum()
    e22 = pd.read_csv(EXT / "emploi_actifs_communes_2022_4dep.csv", dtype={"CODGEO": str}).set_index("CODGEO").P22_EMPLT.loc[codes]
    e23 = pd.read_csv(RAW / "insee_dossiers_arrondissements_2023.csv", dtype={"code": str}).set_index("code").emplois_2023.loc[codes]
    p = fl[fl.CODGEO.isin(codes) & fl.DCLT.isin(codes) & (fl.CODGEO != fl.DCLT)]
    p = p.rename(columns={"CODGEO": "o", "DCLT": "d", COL: "flux"})[["o", "d", "flux"]].sort_values(["o", "d"]).reset_index(drop=True)
    assert len(p) == len(codes) * (len(codes) - 1), len(p)
    p["dist_km"] = np.hypot(cen.loc[p.o, "x"].to_numpy() - cen.loc[p.d, "x"].to_numpy(),
                            cen.loc[p.o, "y"].to_numpy() - cen.loc[p.d, "y"].to_numpy()) / 1000
    p["franchit"] = (cen.loc[p.o, "nord"].to_numpy() != cen.loc[p.d, "nord"].to_numpy()).astype(float)
    p["actifs"] = actifs.loc[p.o].to_numpy(float)
    p["emplois_2022"] = e22.loc[p.d].to_numpy(float)
    p["entrants_2022"] = entrants.loc[p.d].to_numpy(float)
    p["emplois_2023"] = e23.loc[p.d].to_numpy(float)
    # distance moyenne résidences-emplois entre IRIS, si le module emploi_mobilite_iris a déjà tourné
    f_iris = OUT / "emploi_mobilite_iris.csv"
    if f_iris.exists():
        t = pd.read_csv(f_iris, dtype={"iris": str, "arr": str})
        dre = {}
        for a in codes:
            ra = t[t.arr == a]
            for b in codes:
                if a == b:
                    continue
                rb = t[t.arr == b]
                d = np.hypot(ra.gx.values[:, None] - rb.ex.values[None, :], ra.gy.values[:, None] - rb.ey.values[None, :]) / 1000
                w = np.outer(ra.actocc.fillna(0).values, rb.emplois.values)
                dre[(a, b)] = (d * w).sum() / w.sum()
        p["dist_res_emplois_km"] = [dre[(o, d)] for o, d in zip(p.o, p.d)]
    return p, cen


def estimer(p, masse, dist="dist_km"):
    X = np.column_stack([np.ones(len(p)), np.log(p.actifs), np.log(p[masse]), np.log(p[dist]), p.franchit])
    b, se = poisson(p.flux.to_numpy(float), X)
    return {"paires": len(p), "coef_actifs": b[1], "coef_emplois": b[2], "coef_distance": b[3], "coef_franchissement": b[4],
            "erreur_type": se[4], "rapport_flux": np.exp(b[4]), "ic95_bas": np.exp(b[4] - 1.96 * se[4]),
            "ic95_haut": np.exp(b[4] + 1.96 * se[4]), "p": 2 * stats.norm.sf(abs(b[4] / se[4]))}


def main():
    p, cen = donnees()
    specs = [("emplois au lieu de travail, recensement de 2022", "emplois_2022", "dist_km"),
             ("flux entrants de toutes origines, 2022", "entrants_2022", "dist_km"),
             ("emplois au lieu de travail, recensement de 2023", "emplois_2023", "dist_km")]
    if "dist_res_emplois_km" in p:
        specs.append(("emplois de 2022, distance entre résidences et emplois", "emplois_2022", "dist_res_emplois_km"))
    res = pd.DataFrame([{"masse_destination": lib, **estimer(p, m, d)} for lib, m, d in specs])
    res.to_csv(OUT / "gravitaire_ligne.csv", index=False, encoding="utf-8")
    p.to_csv(OUT / "gravitaire_ligne_paires.csv", index=False, encoding="utf-8")
    ancien = OUT / "gravitaire_ligne_emplois_2023.csv"
    if ancien.exists():
        ancien.unlink()
    synth = {"paires": int(len(p)), "paires_franchissant": int(p.franchit.sum()), "flux_total": float(p.flux.sum()),
             "flux_minimal": float(p.flux.min()), "part_flux_franchissant": float(100 * p.flux[p.franchit == 1].sum() / p.flux.sum()),
             "ic_excluant_1": int((res.ic95_haut < 1).sum()), "specifications": int(len(res))}
    (OUT / "gravitaire_ligne_synthese.json").write_text(json.dumps(synth, ensure_ascii=False, indent=1), encoding="utf-8")

    fr = lambda v, k=2: f"{v:,.{k}f}".replace(",", " ").replace(".", ",").replace("-", "−")
    lig = "\n".join(f"| {r.masse_destination} | {r.paires} | {fr(r.coef_distance)} | {fr(r.rapport_flux)} [{fr(r.ic95_bas)} ; {fr(r.ic95_haut)}] | {fr(r.p, 3)} |"
                    for r in res.itertuples())
    n_ok = int((res.ic95_haut < 1).sum())
    if (res.rapport_flux < 1).all():
        concl = (f"Le rapport de flux est inférieur à 1 dans les {len(res)} spécifications (de {fr(res.rapport_flux.min())} à "
                 f"{fr(res.rapport_flux.max())}) ; son intervalle de confiance exclut l'absence d'effet dans {n_ok} d'entre elles "
                 f"(p de {fr(res.p.min(), 3)} à {fr(res.p.max(), 3)}). L'association est de sens constant et modeste ; sa "
                 "significativité dépend de la mesure des emplois de destination et de la distance.")
    else:
        concl = "Le sens de l'association change selon la spécification : le résultat est non concluant."
    rapport = f"""# La ligne de rupture freine-t-elle les déplacements domicile-travail ?

Modèle d'interaction spatiale de Poisson sur les {len(p)} paires d'arrondissements distincts, toutes renseignées dans la
base complète des flux de 2022 (flux le plus faible : {fr(p.flux.min(), 0)} actif·ves ; total : {fr(p.flux.sum(), 0)}). Le flux
attendu dépend du nombre d'actif·ves occupé·es de l'arrondissement d'origine, des emplois de l'arrondissement de
destination, de la distance et d'une variable signalant le franchissement de la ligne de rupture
({int(p.franchit.sum())} paires la franchissent). Le rapport de flux indique combien de fois plus, ou moins, d'actif·ves
empruntent une liaison qui franchit la ligne qu'une liaison comparable qui ne la franchit pas.

| Mesure des emplois de destination | Paires | Effet de la distance (élasticité) | Rapport de flux au franchissement [IC 95 %] | p |
|---|---|---|---|---|
{lig}

*Sources : Insee, recensement de 2022, base des flux de mobilité domicile-lieu de travail et base communale de l'emploi ;
Insee, recensement de 2023, dossiers complets des arrondissements ; Insee, carroyage 200 m (2010) pour les centres de
gravité résidentiels. Modèle de Poisson, erreurs types robustes ; calculs : Linda Ben Rais (2026).*

{concl}

Limites : le modèle mesure une association entre franchissement et flux, non un effet causal de la ligne, qui coïncide
avec des différences de structure économique que les masses ne captent qu'en partie ; la variante fondée sur les emplois
de 2023 mêle deux millésimes ; les distances sont à vol d'oiseau.
"""
    (OUT / "rapport_gravitaire_ligne.md").write_text(rapport, encoding="utf-8")
    print(rapport)
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
