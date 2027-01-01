#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part de la pauvreté marseillaise couverte par les quartiers prioritaires (QPV 2024).

Le taux de pauvreté de Filosofi 2021 n'est diffusé qu'à l'IRIS, et les périmètres des
QPV, tracés à la parcelle, ne suivent pas les limites des IRIS. La population pauvre de
chaque IRIS est donc répartie à l'intérieur de l'IRIS par interpolation dasymétrique,
en s'appuyant sur le carroyage de 200 m de l'Insee (revenus fiscaux localisés 2010),
puis confrontée aux contours officiels des QPV.

Trois clés de répartition, de la plus fruste à la plus informée :
  A. surface (population supposée uniforme dans l'IRIS) ;
  B. individus du carreau (ind_c) ;
  C. ménages à bas revenus du carreau (men_basr, réparti au prorata ind_c / ind_r).
Les géométries sont croisées sur une grille de points de 20 m (projection LAEA,
EPSG:3035, celle du carroyage) : chaque point reçoit un IRIS, un carreau et un
éventuel QPV, ce qui donne les surfaces d'intersection sans bibliothèque géospatiale.

Contrôles : population estimée des QPV rapportée à la publication de l'Insee (un
habitant sur trois ; 52 500 habitant·es pour le QPV Centre-Ville du 3e arrondissement).

Sensibilité : IRIS au taux non diffusé (trois imputations), arrondi des taux publiés
(Monte-Carlo), choix du dénominateur (population des ménages ou population totale).

Usage : python src/qpv_interpolation.py
"""
import charte_figures as cf
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, RAW, SEED  # noqa: E402
from carroyage_marseille import laea  # noqa: E402

QPV_CSV = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "qpv_2024_amp_contours.csv"))
IRIS_GEO = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "iris_marseille_pe_2026.geojson"))
CARREAUX = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))
PAS = 20.0


def anneaux_laea(geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [[np.array([laea(lo, la) for lo, la in ring]) for ring in poly] for poly in polys]


def dedans(px, py, polys):
    """Pair-impair sur tous les anneaux : gère les trous."""
    res = np.zeros(len(px), bool)
    for poly in polys:
        for ring in poly:
            x, y = ring[:, 0], ring[:, 1]
            for i in range(len(x) - 1):
                y1, y2 = y[i], y[i + 1]
                if y1 == y2:
                    continue
                cross = ((y1 > py) != (y2 > py))
                if cross.any():
                    xi = (x[i + 1] - x[i]) * (py - y1) / (y2 - y1) + x[i]
                    res ^= cross & (px < xi)
    return res


def bbox(polys):
    a = np.vstack([r for p in polys for r in p])
    return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()


def main():
    rng = np.random.default_rng(SEED)
    # --- données attributaires
    f = pd.read_csv(RAW / "filosofi_iris_2021_disp_marseille.csv", sep=";", dtype=str)
    norme = lambda v, n: str(int(float(v))).zfill(n) if pd.notna(v) and str(v).strip() else v
    f["IRIS"], f["COM"] = f.IRIS.map(lambda v: norme(v, 9)), f.COM.map(lambda v: norme(v, 5))
    for c in ["DISP_TP6021", "DISP_INCERT21"]:
        f[c] = pd.to_numeric(f[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    pop = pd.read_csv(RAW / "iris_population_2022_marseille.csv", sep=";", dtype=str)
    for c in ["P22_POP", "P22_PMEN"]:
        pop[c] = pd.to_numeric(pop[c], errors="coerce")
    d = pop[["IRIS", "COM", "P22_POP", "P22_PMEN"]].merge(f[["IRIS", "DISP_TP6021", "DISP_INCERT21"]], on="IRIS", how="left")
    arr = pd.read_csv(RAW / "marseille_filosofi_2021.csv", dtype={"code_insee": str})

    # --- géométries
    geo = json.loads(IRIS_GEO.read_text(encoding="utf-8"))
    iris_polys = {ft["properties"]["code"]: anneaux_laea(ft["geometry"]) for ft in geo["features"]}
    types = {ft["properties"]["code"]: ft["properties"]["type_iris"] for ft in geo["features"]}
    q = pd.read_csv(QPV_CSV, sep=";", dtype=str)
    q = q[q.codeinsee == "13055"].reset_index(drop=True)
    qpv_polys = {r.code_qp: anneaux_laea(json.loads(r.geo_shape)) for r in q.itertuples()}
    qpv_nom = dict(zip(q.code_qp, q.lib_qp))
    qpv_arr = dict(zip(q.code_qp, q.commune_qp))

    # --- grille de points de 20 m
    tous = np.vstack([r for p in iris_polys.values() for pp in p for r in pp])
    x0, x1 = np.floor(tous[:, 0].min() / PAS) * PAS, np.ceil(tous[:, 0].max() / PAS) * PAS
    y0, y1 = np.floor(tous[:, 1].min() / PAS) * PAS, np.ceil(tous[:, 1].max() / PAS) * PAS
    gx = np.arange(x0 + PAS / 2, x1, PAS)
    gy = np.arange(y0 + PAS / 2, y1, PAS)
    GX, GY = np.meshgrid(gx, gy)
    px, py = GX.ravel(), GY.ravel()
    iris_idx = np.full(len(px), -1)
    codes = list(iris_polys)
    for k, code in enumerate(codes):
        bx0, bx1, by0, by1 = bbox(iris_polys[code])
        cand = np.where((iris_idx < 0) & (px >= bx0) & (px <= bx1) & (py >= by0) & (py <= by1))[0]
        if len(cand):
            hit = dedans(px[cand], py[cand], iris_polys[code])
            iris_idx[cand[hit]] = k
    m = iris_idx >= 0
    px, py, iris_idx = px[m], py[m], iris_idx[m]
    qpv_idx = np.full(len(px), -1)
    qcodes = list(qpv_polys)
    for k, code in enumerate(qcodes):
        bx0, bx1, by0, by1 = bbox(qpv_polys[code])
        cand = np.where((qpv_idx < 0) & (px >= bx0) & (px <= bx1) & (py >= by0) & (py <= by1))[0]
        if len(cand):
            hit = dedans(px[cand], py[cand], qpv_polys[code])
            qpv_idx[cand[hit]] = k
    aire_qpv_km2 = (qpv_idx >= 0).sum() * PAS * PAS / 1e6
    aire_commune_km2 = len(px) * PAS * PAS / 1e6

    # --- carreaux (corner inférieur gauche en hectomètres, pas de 200 m)
    c = pd.read_csv(CARREAUX, dtype={"code_insee": str})
    c = c[c.ind_c > 0].reset_index(drop=True)
    key = {(int(xx), int(yy)): i for i, (xx, yy) in enumerate(zip(c.X, c.Y))}
    kx = (np.floor(px / 200) * 2).astype(int)
    ky = (np.floor(py / 200) * 2).astype(int)
    car_idx = np.array([key.get((a, b), -1) for a, b in zip(kx, ky)])
    n_pts_car = np.bincount(car_idx[car_idx >= 0], minlength=len(c))

    # --- morceaux (IRIS x carreau) et poids
    df = pd.DataFrame({"iris": iris_idx, "car": car_idx, "qpv": qpv_idx})
    df["in_q"] = (df.qpv >= 0).astype(int)
    pieces = df.groupby(["iris", "car"]).agg(n=("in_q", "size"), nq=("in_q", "sum")).reset_index()
    pieces["code"] = [codes[i] for i in pieces.iris]
    hab = pieces.car >= 0
    pieces["w_aire"] = pieces.n.astype(float)
    pieces["w_ind"] = 0.0
    pieces["w_basr"] = 0.0
    frac = pieces.loc[hab, "n"].to_numpy() / n_pts_car[pieces.loc[hab, "car"].to_numpy()]
    pieces.loc[hab, "w_ind"] = c.ind_c.to_numpy()[pieces.loc[hab, "car"]] * frac
    pieces.loc[hab, "w_basr"] = c.men_basr.to_numpy()[pieces.loc[hab, "car"]] * frac
    pieces["fq"] = pieces.nq / pieces.n

    def part_qpv(cle):
        """Part de chaque IRIS située en QPV selon la clé de répartition (repli sur la surface si poids nul)."""
        out = {}
        for code, g in pieces.groupby("code"):
            w = g[cle].to_numpy(float)
            if w.sum() <= 0:
                w = g.w_aire.to_numpy(float)
            out[code] = float((w * g.fq.to_numpy()).sum() / w.sum())
        return out

    parts = {k: part_qpv(k) for k in ["w_aire", "w_ind", "w_basr"]}
    for k, v in parts.items():
        d[f"fq_{k[2:]}"] = d.IRIS.map(v).fillna(0.0)

    # --- 2010 : part de ménages à bas revenus par IRIS (pour l'imputation)
    pieces["basr"], pieces["men"] = 0.0, 0.0
    pieces.loc[hab, "basr"] = pieces.loc[hab, "w_basr"]
    pieces.loc[hab, "men"] = c.men.to_numpy()[pieces.loc[hab, "car"]] * frac
    b10 = pieces.groupby("code")[["basr", "men"]].sum()
    b10["part_basr_2010"] = 100 * b10.basr / b10.men.replace(0, np.nan)
    d = d.merge(b10[["part_basr_2010"]], left_on="IRIS", right_index=True, how="left")

    # --- imputations du taux manquant
    obs = d.DISP_TP6021.notna() & d.part_basr_2010.notna()
    sl, ic, r, p, se = stats.linregress(d.loc[obs, "part_basr_2010"], d.loc[obs, "DISP_TP6021"])
    taux_arr = dict(zip(arr.code_insee, arr.taux_pauvrete_pct))
    taux_arr = {k: (v if pd.notna(v) else 10.5) for k, v in taux_arr.items()}   # 7e et 12e : milieu de l'intervalle 5-16 %
    d["tp_imp_arr"] = d.DISP_TP6021.fillna(d.COM.map(taux_arr))
    d["tp_imp_2010"] = d.DISP_TP6021.fillna((ic + sl * d.part_basr_2010).clip(3, 97)).fillna(d.COM.map(taux_arr))
    manquants = d.DISP_TP6021.isna() & (d.P22_PMEN > 0)

    def estimer(tp, denom="P22_PMEN", cle="fq_ind", dd=None):
        dd = d if dd is None else dd
        pauvres = tp / 100 * dd[denom]
        pop_ = dd[denom]
        pq, popq = (pauvres * dd[cle]).sum(), (pop_ * dd[cle]).sum()
        return {"part_pauvres_qpv": 100 * pq / pauvres.sum(), "part_pop_qpv": 100 * popq / pop_.sum(),
                "taux_qpv": 100 * pq / popq, "taux_hors": 100 * (pauvres.sum() - pq) / (pop_.sum() - popq),
                "pauvres_qpv": pq, "pauvres_total": pauvres.sum(), "pop_qpv": popq, "pop_total": pop_.sum()}

    lignes = []
    for cle, lab in [("fq_aire", "A. surface"), ("fq_ind", "B. individus du carreau"), ("fq_basr", "C. ménages à bas revenus du carreau")]:
        for imp, lab_imp in [("obs", "IRIS au taux diffusé seulement"), ("tp_imp_arr", "imputation par l'arrondissement"),
                             ("tp_imp_2010", "imputation par le carroyage 2010")]:
            if imp == "obs":
                dd = d[d.DISP_TP6021.notna()]
                e = estimer(dd.DISP_TP6021, cle=cle, dd=dd)
            else:
                e = estimer(d[imp], cle=cle)
            e.update({"cle": lab, "imputation": lab_imp})
            lignes.append(e)
    res = pd.DataFrame(lignes)
    # dénominateur alternatif
    e_pop = estimer(d.tp_imp_2010, denom="P22_POP", cle="fq_ind")

    # --- Monte-Carlo sur l'arrondi des taux (clé B, imputation 2010)
    tp = d.tp_imp_2010.to_numpy(float)
    demi = np.where(d.DISP_INCERT21 == 2, 1.0, 0.5)
    demi = np.where(d.DISP_TP6021.isna(), 0.0, demi)
    sims = []
    for _ in range(2000):
        t = np.clip(tp + rng.uniform(-1, 1, len(tp)) * demi, 0, 100)
        sims.append(estimer(pd.Series(t, index=d.index))["part_pauvres_qpv"])
    ic_mc = np.percentile(sims, [2.5, 97.5])

    # --- population totale en QPV (contrôle contre l'Insee)
    pop_qpv_tot = (d.P22_POP * d.fq_ind).sum()
    part_pop_tot = 100 * pop_qpv_tot / d.P22_POP.sum()

    # --- par QPV (clé B, population totale et pauvres)
    pieces["pop_w"] = 0.0
    tot_ind_iris = pieces.groupby("code").w_ind.transform("sum")
    tot_aire_iris = pieces.groupby("code").w_aire.transform("sum")
    poids = np.where(tot_ind_iris > 0, pieces.w_ind / tot_ind_iris.replace(0, np.nan), pieces.w_aire / tot_aire_iris)
    pieces["poids"] = np.nan_to_num(poids)
    dq = df[df.qpv >= 0].groupby(["iris", "car", "qpv"]).size().rename("nq_qpv").reset_index()
    dq = dq.merge(pieces[["iris", "car", "n", "poids", "code"]], on=["iris", "car"])
    dq["part_morceau"] = dq.poids * dq.nq_qpv / dq.n
    dq = dq.merge(d[["IRIS", "P22_POP", "P22_PMEN", "tp_imp_2010"]], left_on="code", right_on="IRIS")
    dq["pop"] = dq.part_morceau * dq.P22_POP
    dq["popmen"] = dq.part_morceau * dq.P22_PMEN
    dq["pauvres"] = dq.part_morceau * dq.P22_PMEN * dq.tp_imp_2010 / 100
    parq = dq.groupby("qpv")[["pop", "popmen", "pauvres"]].sum()
    parq["code_qp"] = [qcodes[i] for i in parq.index]
    parq["nom"] = parq.code_qp.map(qpv_nom)
    parq["arrondissement"] = parq.code_qp.map(qpv_arr)
    parq["taux_pauvrete_estime"] = 100 * parq.pauvres / parq.popmen
    parq = parq.sort_values("pop", ascending=False)
    parq[["code_qp", "nom", "arrondissement", "pop", "popmen", "pauvres", "taux_pauvrete_estime"]].round(1).to_csv(
        OUT / "qpv_population_pauvrete_estimees.csv", index=False, encoding="utf-8")

    # --- par arrondissement
    d["pauvres"] = d.tp_imp_2010 / 100 * d.P22_PMEN
    d["pauvres_q"] = d.pauvres * d.fq_ind
    d["pop_q"] = d.P22_PMEN * d.fq_ind
    pa = d.groupby("COM")[["pauvres", "pauvres_q", "P22_PMEN", "pop_q"]].sum()
    pa["part_pauvres_en_qpv"] = 100 * pa.pauvres_q / pa.pauvres
    pa["part_pop_en_qpv"] = 100 * pa.pop_q / pa.P22_PMEN
    pa["part_des_pauvres_de_la_ville"] = 100 * pa.pauvres / pa.pauvres.sum()
    pa["part_des_pauvres_hors_qpv_de_la_ville"] = 100 * (pa.pauvres - pa.pauvres_q) / (pa.pauvres - pa.pauvres_q).sum()
    pa.round(1).to_csv(OUT / "qpv_par_arrondissement.csv", encoding="utf-8")

    # --- efficacité du ciblage : à population égale, que couvrirait un zonage par les IRIS les plus pauvres ?
    base = estimer(d.tp_imp_2010)
    o = d.sort_values("tp_imp_2010", ascending=False)
    cum_pop = o.P22_PMEN.cumsum() / o.P22_PMEN.sum() * 100
    cum_pauv = o.pauvres.cumsum() / o.pauvres.sum() * 100
    cible = base["part_pop_qpv"]
    couv_opt = float(np.interp(cible, cum_pop, cum_pauv))
    # IRIS pauvres (taux >= 40 %) hors QPV
    hors = d.pauvres * (1 - d.fq_ind)
    seuil40 = d.tp_imp_2010 >= 40
    part_pauvres_hors_dans_iris40 = 100 * hors[seuil40].sum() / hors.sum()
    pauvres_hors_tot = hors.sum()
    n_iris_40_peu_qpv = int((seuil40 & (d.fq_ind < 0.5)).sum())
    pop_iris_40_peu_qpv = float(d.loc[seuil40 & (d.fq_ind < 0.5), "P22_PMEN"].sum())
    # concentration : courbe de Lorenz de la pauvreté entre IRIS (Gini de répartition)
    oo = d.sort_values("tp_imp_2010")
    xl = np.concatenate([[0], oo.P22_PMEN.cumsum() / oo.P22_PMEN.sum()])
    yl = np.concatenate([[0], oo.pauvres.cumsum() / oo.pauvres.sum()])
    gini_conc = 1 - np.sum((xl[1:] - xl[:-1]) * (yl[1:] + yl[:-1]))

    # contrôle Centre-Ville 3e
    cv = parq[parq.nom.str.contains("Centre Ville", case=False, na=False) & parq.arrondissement.str.contains("3e", na=False)]

    # --- variantes D (pauvres répartis par les bas revenus, population par les individus) et E (calage sur la couverture Filosofi)
    persons_arr = (arr.nb_pauvres / (arr.taux_pauvrete_pct / 100)).where(arr.nb_pauvres.notna())
    pmen_arr = d.groupby("COM").P22_PMEN.sum()
    k_arr = (pd.Series(persons_arr.values, index=arr.code_insee) / pmen_arr).dropna()
    k_med = float(k_arr.median())
    d["k_cov"] = d.COM.map(k_arr).fillna(k_med)
    tpc = d.tp_imp_2010
    pauvres_D = tpc / 100 * d.P22_PMEN
    pauvres_E = pauvres_D * d.k_cov
    popE = d.P22_PMEN * d.k_cov
    def var(pauv, popu, cle_p, cle_pop, lab):
        pq, popq = (pauv * d[cle_p]).sum(), (popu * d[cle_pop]).sum()
        return {"cle": lab, "imputation": "imputation par le carroyage 2010", "part_pauvres_qpv": 100 * pq / pauv.sum(),
                "part_pop_qpv": 100 * popq / popu.sum(), "taux_qpv": 100 * pq / popq,
                "taux_hors": 100 * (pauv.sum() - pq) / (popu.sum() - popq), "pauvres_qpv": pq, "pauvres_total": pauv.sum(),
                "pop_qpv": popq, "pop_total": popu.sum()}
    res = pd.concat([res, pd.DataFrame([
        var(pauvres_D, d.P22_PMEN, "fq_basr", "fq_ind", "D. pauvres par bas revenus, population par individus"),
        var(pauvres_E, popE, "fq_basr", "fq_ind", "E. D calé sur la couverture de Filosofi par arrondissement")])], ignore_index=True)

    # --- validation externe : taux de pauvreté 2021 publiés par l'Insee pour chaque QPV (Insee Flash PACA n° 106, figure 2)
    insee_tp = {"Château Saint Loup": None, "La Capelette": 37, "Benza": 49, "Saint Thys": 49, "Air Bel": 47, "La Rouguière": 53,
                "Valbarelle Néréïdes Bosquet": 55, "Les Escourtines": 45, "Caillols La Moularde": 43, "Le Petit Séminaire": 47,
                "Malpassé Corot": None, "Balustres Cerisaie": 47, "Frais Vallon": 57, "Le Clos La Rose": 55, "La Marie": None,
                "Les Olives": 43, "Saint Jérôme Les Tilleuls": None, "Canet Arnavaux Jean Jaurès": 58,
                "La Simiane La Paternelle Vieux Moulin": 49, "Saint Gabriel Bon Secours": 58, "Grand Saint Barthélémy": 57,
                "Le Castellas Les Micocouliers": None, "La Visitation - Bassens": 39, "La Viste": None, "Plan d'Aou Saint Antoine": 39,
                "Saint Louis Campagne Lévêque": 51, "Les Aygalades": 63, "Kalliste La Granière La Solidarité": 61,
                "La Savine Bosphore": 43, "Les Tilleuls La Maurelette": 59, "La Castellane La Bricarde": 61,
                "Consolat Ruisseau Mirabeau": 52, "Saint Henri": 37, "Saint André": 35, "Centre Ville 1er et 2e arrondissements": 45,
                "Cap Janet La Cabucelle Les Crottes": 53, "Centre Ville 3e arrondissement": 54, "La Cravache Le Trioulet": 45,
                "La Cayolle": 37, "La Soude Bengale": None, "La Sauvagère": 49}
    # taux estimés par QPV selon les clés B (individus) et D (pauvres par bas revenus)
    pieces["poids_basr"] = 0.0
    tot_b = pieces.groupby("code").w_basr.transform("sum")
    pieces["poids_basr"] = np.nan_to_num(np.where(tot_b > 0, pieces.w_basr / tot_b.replace(0, np.nan), pieces.poids))
    dq2 = df[df.qpv >= 0].groupby(["iris", "car", "qpv"]).size().rename("nq_qpv").reset_index()
    dq2 = dq2.merge(pieces[["iris", "car", "n", "poids", "poids_basr", "code"]], on=["iris", "car"])
    dq2 = dq2.merge(d[["IRIS", "P22_PMEN", "tp_imp_2010", "k_cov"]], left_on="code", right_on="IRIS")
    f_ = dq2.nq_qpv / dq2.n
    dq2["popmen_B"] = dq2.poids * f_ * dq2.P22_PMEN
    dq2["pauv_B"] = dq2.popmen_B * dq2.tp_imp_2010 / 100
    dq2["pauv_D"] = dq2.poids_basr * f_ * dq2.P22_PMEN * dq2.tp_imp_2010 / 100
    dq2["pop_E"] = dq2.popmen_B * dq2.k_cov
    agq = dq2.groupby("qpv")[["popmen_B", "pauv_B", "pauv_D", "pop_E"]].sum()
    agq["nom"] = [qpv_nom[qcodes[i]] for i in agq.index]
    agq["tp_B"] = 100 * agq.pauv_B / agq.popmen_B
    agq["tp_D"] = 100 * agq.pauv_D / agq.popmen_B
    agq["tp_insee"] = agq.nom.map(insee_tp)
    v = agq.dropna(subset=["tp_insee"])
    valid = {}
    for k in ["tp_B", "tp_D"]:
        rho_v, p_v = stats.spearmanr(v[k], v.tp_insee)
        valid[k] = {"n": len(v), "ecart_moyen": float((v[k] - v.tp_insee).mean()), "ecart_absolu_moyen": float((v[k] - v.tp_insee).abs().mean()),
                    "rho": float(rho_v), "p": float(p_v)}
    agq.round(1).to_csv(OUT / "qpv_validation_taux_insee.csv", encoding="utf-8")
    # triangulation externe : taux officiels des QPV appliqués à la population estimée (taux estimé D pour les QPV « nd »)
    tq = agq.tp_insee.fillna(agq.tp_D)
    pauv_ext = (tq / 100 * agq.pop_E).sum()
    total_E = pauvres_E.sum()
    part_ext = 100 * pauv_ext / total_E
    # même calcul avec la population des QPV calée sur l'ordre de grandeur publié (45 % de 539 000, en 2020)
    pop_insee_qpv = 0.45 * 539000
    facteur = pop_insee_qpv / (d.P22_POP * d.fq_ind).sum()
    part_ext_cale = 100 * pauv_ext * facteur / total_E
    taux_global_ext = 100 * pauv_ext / agq.pop_E.sum()
    res.round(2).to_csv(OUT / "qpv_part_pauvrete_couverte.csv", index=False, encoding="utf-8")
    d[["IRIS", "COM", "P22_POP", "P22_PMEN", "DISP_TP6021", "tp_imp_2010", "fq_aire", "fq_ind", "fq_basr", "k_cov", "pauvres"]].round(4).to_csv(
        OUT / "qpv_iris_interpolation.csv", index=False, encoding="utf-8")
    figure(d, iris_polys, qpv_polys, res, agq, synth_fig={"part_pop": float(100 * (d.P22_POP * d.fq_ind).sum() / d.P22_POP.sum()),
                                                        "ext": float(part_ext), "ext_cale": float(part_ext_cale)})
    synth = {
        "n_qpv": len(q), "aire_qpv_km2": round(aire_qpv_km2, 2), "aire_commune_km2": round(aire_commune_km2, 1),
        "n_iris": len(d), "n_iris_taux_manquant_peuples": int(manquants.sum()),
        "pop_iris_taux_manquant": float(d.loc[manquants, "P22_PMEN"].sum()),
        "part_pop_iris_taux_manquant": float(100 * d.loc[manquants, "P22_PMEN"].sum() / d.P22_PMEN.sum()),
        # arrondi à dix décimales : les dernières dépendent de l'ordre des opérations de la bibliothèque de calcul
        "regression_imputation": {"pente": round(float(sl), 10), "constante": round(float(ic), 10), "r": round(float(r), 10), "n": int(obs.sum())},
        "pop_totale_qpv_estimee": float(pop_qpv_tot), "part_pop_totale_qpv": float(part_pop_tot),
        "centre_ville_3e": cv[["nom", "pop", "taux_pauvrete_estime"]].to_dict("records"),
        "estimation_centrale": base, "ic_monte_carlo_arrondi": [float(v) for v in ic_mc],
        "denominateur_pop_totale": e_pop,
        "couverture_optimale_meme_population": couv_opt,
        "part_pauvres_hors_qpv_dans_iris_taux40": float(part_pauvres_hors_dans_iris40),
        "pauvres_hors_qpv": float(pauvres_hors_tot),
        "iris_taux40_majoritairement_hors_qpv": n_iris_40_peu_qpv, "pop_menages_ces_iris": pop_iris_40_peu_qpv,
        "gini_concentration_pauvrete_iris": float(gini_conc),
        "k_couverture_filosofi_par_arrondissement": {k: round(float(v), 3) for k, v in k_arr.items()}, "k_median": k_med,
        "validation_taux_qpv_insee": valid,
        "triangulation_taux_officiels": {"part_pauvres_qpv": float(part_ext), "taux_qpv_implicite": float(taux_global_ext),
                                          "pauvres_qpv": float(pauv_ext), "pauvres_total_cales": float(total_E),
                                          "facteur_population_insee": float(facteur), "part_si_population_calee_insee": float(part_ext_cale)},
    }
    (OUT / "qpv_interpolation_synthese.json").write_text(json.dumps(synth, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(res.round(1).to_string())
    print(agq.round(1).to_string())
    print(json.dumps(synth, ensure_ascii=False, indent=1, default=float)[:3500])
    print(parq.head(12).round(1).to_string())
    print(pa.round(1).to_string())


def figure(d, iris_polys, qpv_polys, res, agq, synth_fig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Patch
    from pipeline_indicateurs import FIG
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(cf.LARGEUR, 7.6))
    ax = fig.add_axes([0.10, 0.465, 0.80, 0.475])
    pal = ["#fef0d9", "#fdcc8a", "#fc8d59", "#e34a33", "#b30000"]
    bornes = [0, 15, 25, 35, 45, 100]
    tpm = dict(zip(d.IRIS, d.tp_imp_2010)); obs = dict(zip(d.IRIS, d.DISP_TP6021.notna())); fq = dict(zip(d.IRIS, d.fq_ind))
    for code, polys in iris_polys.items():
        v = tpm.get(code, np.nan)
        if v != v:
            col, hatch = "#eeeeee", None
        else:
            k = int(np.clip(np.searchsorted(bornes, v, side="right") - 1, 0, 4)); col = pal[k]
            hatch = "////" if (v >= 40 and fq.get(code, 0) < 0.5) else None
        for poly in polys:
            ax.add_patch(MplPolygon(poly[0], closed=True, facecolor=col, edgecolor="#9a9a9a", linewidth=0.25,
                                    hatch=hatch, alpha=1.0 if obs.get(code, False) else 0.75))
    for polys in qpv_polys.values():
        for poly in polys:
            ax.add_patch(MplPolygon(poly[0], closed=True, facecolor="none", edgecolor="#08306b", linewidth=1.3, zorder=5))
    tt = np.vstack([p[0] for v in iris_polys.values() for p in v])
    ax.set_xlim(tt[:, 0].min() - 300, tt[:, 0].max() + 300); ax.set_ylim(tt[:, 1].min() - 300, tt[:, 1].max() + 300)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("a. Taux de pauvreté 2021 par IRIS et quartiers prioritaires 2024", loc="left", fontsize=12, fontweight="bold")
    leg = [Patch(facecolor=pal[i], edgecolor="#9a9a9a", label=f"{bornes[i]} à {bornes[i+1] if i < 4 else 69} %") for i in range(5)]
    leg += [Patch(facecolor="white", edgecolor="#08306b", linewidth=1.3, label="QPV 2024, périmètre officiel"),
            Patch(facecolor="white", edgecolor="#555555", hatch="////", label="IRIS ≥ 40 %, majoritairement hors QPV"),
            Patch(facecolor="#eeeeee", edgecolor="#9a9a9a", label="taux non diffusé (imputé, teinte atténuée)")]
    fig.legend(handles=leg, loc="center", bbox_to_anchor=(0.5, 0.405), ncol=2, fontsize=8, frameon=False)
    # b. part des pauvres en QPV selon la méthode
    ax2 = fig.add_axes([0.27, 0.10, 0.22, 0.19])
    sel = res[res.imputation == "imputation par le carroyage 2010"]
    labs = ["A. surface", "B. individus", "C. bas revenus", "D. mixte", "E. D calé Filosofi"]
    vals = list(sel.part_pauvres_qpv.values[:5])
    labs += ["Taux officiels des QPV", "Taux officiels, population\ncalée sur l'Insee"]
    vals += [synth_fig["ext"], synth_fig["ext_cale"]]
    ypos = np.arange(len(vals))[::-1]
    cols = ["#9ecae1"] * 5 + ["#3182bd", "#08519c"]
    ax2.barh(ypos, vals, color=cols, height=0.62)
    for y_, v_ in zip(ypos, vals):
        ax2.text(v_ + 0.6, y_, f"{v_:.1f} %".replace(".", ","), va="center", fontsize=9)
    ax2.axvline(synth_fig["part_pop"], color="#636363", ls="--", lw=1)
    ax2.set_yticks(ypos); ax2.set_yticklabels(labs, fontsize=9); ax2.set_xlim(0, 62); ax2.set_ylim(-0.6, len(vals) - 0.1)
    ax2.set_xlabel("Part des personnes pauvres résidant en QPV (%)\ntirets : part de la population en QPV (estimée)")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("b. Part de la pauvreté couverte par les QPV, selon la méthode", loc="left", fontsize=12, fontweight="bold")
    # c. validation : taux estimés et taux publiés par l'Insee
    ax3 = fig.add_axes([0.69, 0.10, 0.25, 0.19])
    v = agq.dropna(subset=["tp_insee"])
    ax3.plot([25, 70], [25, 70], color="#bdbdbd", lw=1)
    ax3.scatter(v.tp_insee, v.tp_B, s=26, facecolors="none", edgecolors="#6baed6", label="clé B (individus)")
    ax3.scatter(v.tp_insee, v.tp_D, s=26, color="#08519c", label="clé D (bas revenus)")
    ax3.set_xlim(25, 70); ax3.set_ylim(15, 70)
    ax3.set_xlabel("Taux de pauvreté 2021\npublié par l'Insee (%)"); ax3.set_ylabel("Taux estimé (%)")
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    ax3.legend(frameon=False, fontsize=9, loc="upper left")
    ax3.set_title("c. Contrôle sur les 34 QPV au taux publié", loc="left", fontsize=12, fontweight="bold")
    cf.finaliser(fig, largeur_origine=17, reagencer=False, legendes_dessous=False)
    for a_ in (ax2, ax3):
        a_.tick_params(labelsize=8)
    ax3.set_yticks([20, 30, 40, 50, 60])
    ax3.set_xticks([30, 40, 50, 60])
    fig.savefig(FIG / "qpv_couverture_pauvrete.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
