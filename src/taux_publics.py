#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Taux de pauvreté 2021 des 16 arrondissements, estimés à partir des seules données redistribuables.

1. Les taux d'IRIS non diffusés sont estimés par une régression (logit du taux) sur le recensement 2022,
   validée par blocs : un arrondissement entier est retiré à chaque tour.
2. Les taux d'IRIS, observés ou estimés, sont agrégés avec la population des ménages comme poids.
3. L'agrégat est confronté aux 14 taux connus, puis calé (décalage moyen) ; l'erreur du calage est mesurée
   en retirant chaque arrondissement à son tour, et donne l'intervalle de prévision des 7e et 12e.
4. Les indices à 16 unités sont recalculés dans les deux jeux (estimé partout ; connu + estimé 7e et 12e).
5. Grappes locales de pauvreté à l'IRIS, recours à France Travail (quotients de localisation 2022 et 2025),
   cumul de cinq difficultés à l'IRIS avec épreuve du seuil.

Les valeurs estimées ne remplacent pas la diffusion de l'Insee. Calculs : Linda Ben Rais (2026).
Usage : python src/taux_publics.py   (après emploi_mobilite_iris.py pour l'étape 5)
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import geo_commun as gc
from pipeline_indicateurs import geometrie, contiguite, moran as moran_arr, lisa, fdr_bh, indices_segregation, deriver_effectifs

SEED = 20261230
RAW, EXT, OUT = gc.RAW, gc.EXT, gc.OUT
VARS = {"hlm": "Logement social", "chom": "Chômage (15 à 64 ans)", "sansvoit": "Ménages sans voiture",
        "surocc": "Logements suroccupés", "cadres": "Cadres (15 ans et plus)", "proprio": "Propriétaires"}
EPREUVE = ("13207", "13212")


def table_iris():
    lire = lambda n: pd.read_csv(RAW / n, sep=";", dtype={"IRIS": str, "COM": str})
    lo, ac, so, po = (lire(n) for n in ("base-ic-logement-2022_marseille.csv", "base-ic-activite-residents-2022_marseille.csv",
                                        "iris_marseille_2022.csv", "iris_population_2022_marseille.csv"))
    f = pd.read_csv(RAW / "filosofi_iris_2021_disp_marseille.csv", sep=";", dtype=str)
    f["tp"] = pd.to_numeric(f.DISP_TP6021.str.replace(",", "."), errors="coerce")
    for c in (lo, ac, so, po, f):
        c["IRIS"] = c.IRIS.str.replace(r"\.0$", "", regex=True).str.zfill(9)
    d = po[["IRIS", "COM", "P22_POP", "P22_PMEN"]].merge(f[["IRIS", "tp"]], how="left", on="IRIS")
    a = pd.DataFrame({"IRIS": lo.IRIS, "nom": lo.LIBIRIS, "rp": lo.P22_RP, "hlm": 100 * lo.P22_RP_LOCHLMV / lo.P22_RP,
                      "sansvoit": 100 * (1 - lo.P22_RP_VOIT1P / lo.P22_RP), "proprio": 100 * lo.P22_RP_PROP / lo.P22_RP,
                      "surocc": 100 * (lo.C22_RP_SUROCC_MOD + lo.C22_RP_SUROCC_ACC) / lo.P22_RP})
    b = pd.DataFrame({"IRIS": ac.IRIS, "actifs": ac.P22_ACT1564, "chom": 100 * ac.P22_CHOM1564 / ac.P22_ACT1564})
    c = pd.DataFrame({"IRIS": so.IRIS, "cadres": 100 * so.C22_POP15P_STAT_GSEC13_23 / so.C22_POP15P})
    d = d.merge(a, on="IRIS").merge(b, on="IRIS").merge(c, on="IRIS").replace([np.inf, -np.inf], np.nan)
    d["COM"] = d.IRIS.str[:5]
    return d


logit = lambda p: np.log(p / (100 - p))
expit = lambda z: 100 / (1 + np.exp(-z))


def ajuster(tr, vs):
    mu, sd = tr[vs].mean(), tr[vs].std()
    X = np.column_stack([np.ones(len(tr)), (tr[vs] - mu) / sd])
    y = logit(tr.tp.to_numpy(float))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    XtX = np.linalg.inv(X.T @ X)
    H = np.einsum("ij,jk,ik->i", X, XtX, X)
    V = XtX @ (X.T * (e / (1 - H)) ** 2) @ X @ XtX           # variance robuste HC3
    return dict(b=b, mu=mu, sd=sd, se=np.sqrt(np.diag(V)), s=np.sqrt(s2), r2=1 - e @ e / ((y - y.mean()) @ (y - y.mean())), e=e,
                vif=np.diag(np.linalg.inv(np.corrcoef(X[:, 1:].T))))


def predire(m, d, vs):
    return expit(np.column_stack([np.ones(len(d)), (d[vs] - m["mu"]) / m["sd"]]) @ m["b"])


def agreger(d, col):
    g = d[d[col].notna() & (d.P22_PMEN > 0)]
    return g.groupby("COM").apply(lambda q: np.average(q[col], weights=q.P22_PMEN), include_groups=False)


def ecrire_fichiers_publics(dossier):
    """Fichiers dérivés du dossier public : emplois accessibles agrégés à l'IRIS et populations de l'Insee."""
    em = pd.read_csv(OUT / "emploi_mobilite_iris.csv", dtype={"iris": str})[["iris", "emplois_tc_45min"]]
    em.round(0).to_csv(dossier.parent / "externes" / "emplois_accessibles_45min_iris.csv", index=False)
    p = table_iris().groupby("COM").P22_POP.sum().round().astype(int)
    pd.DataFrame({"code_insee": p.index, "superficie_km2_reference": np.nan, "population_2023_reference": p.values,
                  "source_reference": "Insee, recensement 2022, somme des IRIS"}).to_csv(dossier / "references_controle_qualite.csv", index=False)


def arrondissements(A, off, k, R, rng):
    """Calage, validation et indices à 14 et 16 unités ; complète A sur place."""
    e = A.connu[k] - A.estime_brut[k]
    n = len(e)
    A["cale"] = A.estime_brut + e.mean()
    loo = pd.Series({c: A.estime_brut[c] + e.drop(c).mean() for c in e.index})
    A["cale_loo"] = loo
    el = A.connu[k] - loo
    demi = stats.t.ppf(.975, n - 1) * e.std(ddof=1) * np.sqrt(1 + 1 / n)
    A["bas95"], A["haut95"] = A.cale - demi, A.cale + demi
    R["arrondissements"] = dict(n=n, decalage_moyen=float(e.mean()), ecart_type=float(e.std(ddof=1)), demi_intervalle=float(demi), mae_loo=float(el.abs().mean()),
        max_loo=float(el.abs().max()), r=float(np.corrcoef(A.connu[k], A.estime_brut[k])[0, 1]), rho=float(stats.spearmanr(A.connu[k], A.estime_brut[k])[0]),
        dans_intervalle=int((el.abs() <= demi).sum()), t7=A.loc["13207"].to_dict(), t12=A.loc["13212"].to_dict())

    # indices à 16 unités
    geo = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    G, _ = geometrie(geo["features"]); G = G.set_index("code_insee").loc[A.index]
    Wq, _ = contiguite(geo["features"], list(A.index))
    pf = deriver_effectifs(off.reset_index()).set_index("code_insee").pop_fiscale
    ratio = (pf / A.pop_menages).median()
    T = pf.reindex(A.index).fillna(A.pop_menages * ratio)
    jeux = {"estime_partout_16": A.cale, "connu_et_estime_16": A.connu.fillna(A.cale)}
    lignes = []
    def indices(nom, x, idx):
        i = [list(A.index).index(c) for c in idx]
        mo = moran_arr(x[idx].to_numpy(), Wq[np.ix_(i, i)], 9999, np.random.default_rng(SEED))
        s = indices_segregation(x[idx] / 100 * T[idx], T[idx])
        rho, p = stats.spearmanr(G.lat_centroide[idx], x[idx])
        Z = np.column_stack([np.ones(len(idx)), G.x_l93[idx] / 1000, G.y_l93[idx] / 1000]); y = x[idx].to_numpy()
        r2 = lambda v: 1 - ((v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]) ** 2).sum() / ((v - v.mean()) ** 2).sum()
        rp = np.random.default_rng(SEED); pg = (1 + sum(r2(rp.permutation(y)) >= r2(y) for _ in range(9999))) / 10000
        lignes.append(dict(jeu=nom, n=len(idx), moran_I=mo["I"], p_moran=mo["p_perm"], dissimilarite=s["D_dissimilarite"],
                           taux_ensemble=100 * s["taux_pauvrete_ensemble"], rho_latitude=rho, p_rho=p, pente_nord_pts_par_km=np.linalg.lstsq(Z, y, rcond=None)[0][2], r2_gradient=r2(y), p_gradient=pg))
    indices("connus_14", A.connu, list(A.index[k]))
    for nom, x in jeux.items():
        indices(nom, x, list(A.index))
    indices("officiel_16", A.officiel, list(A.index))
    I = pd.DataFrame(lignes)
    sims = []
    for _ in range(2000):                                    # incertitude des 7e et 12e seuls
        x = A.connu.copy()
        for c in ("13207", "13212"):
            x[c] = np.clip(A.cale[c] + e.std(ddof=1) * np.sqrt(1 + 1 / n) * rng.standard_t(n - 1), 1, 60)
        z = x.to_numpy() - x.mean(); w = Wq / Wq.sum(1, keepdims=True)
        sims.append(((z @ w @ z) / (z @ z), indices_segregation(x / 100 * T, T)["D_dissimilarite"], stats.spearmanr(G.lat_centroide, x)[0]))
    q = np.percentile(np.array(sims), [2.5, 97.5], axis=0)
    R["indices_intervalles_16"] = dict(moran_I=q[:, 0].tolist(), dissimilarite=q[:, 1].tolist(), rho_latitude=q[:, 2].tolist())
    R["epreuve"] = {c: dict(officiel=float(A.officiel[c]), estime=float(A.cale[c]), bas=float(A.bas95[c]), haut=float(A.haut95[c])) for c in EPREUVE}
    I.to_csv(OUT / "taux_publics_indices.csv", index=False)
    A["nom"] = [f"{int(c[-2:])}e" if c != "13201" else "1er" for c in A.index]
    A.rename_axis("code_insee").to_csv(OUT / "taux_publics_arrondissements.csv")
    return I


def main():
    rng = np.random.default_rng(SEED)
    R, vs = {}, list(VARS)
    d = table_iris()
    ok = d[vs].notna().all(axis=1) & (d.P22_PMEN > 0)
    tr = d[ok & d.tp.notna()]
    manq = d[ok & d.tp.isna()]
    R["iris"] = dict(total=len(d), avec_taux=int(d.tp.notna().sum()), estimes=len(manq),
                     peuples_sans_estimation=int(((d.P22_PMEN > 0) & d.tp.isna() & ~ok).sum()),
                     part_population_estimee=float(100 * manq.P22_PMEN.sum() / d.P22_PMEN.sum()),
                     population_mediane_observes=float(tr.P22_PMEN.median()), population_mediane_estimes=float(manq.P22_PMEN.median()))
    m = ajuster(tr, vs)
    cv, base = pd.Series(np.nan, tr.index), pd.Series(np.nan, tr.index)
    for a in sorted(tr.COM.unique()):
        t = tr.COM == a
        cv[t] = predire(ajuster(tr[~t], vs), tr[t], vs)
        base[t] = tr[~t].tp.mean()
    err = cv - tr.tp
    R["modele_iris"] = dict(n=len(tr), r2_logit=m["r2"], validation_blocs=dict(mae=float(err.abs().mean()), rmse=float((err ** 2).mean() ** .5),
        biais=float(err.mean()), r2=float(1 - (err ** 2).sum() / ((tr.tp - base) ** 2).sum()), mae_reference=float((base - tr.tp).abs().mean())))
    xy = gc.lire_iris().set_index("iris")
    W = gc.poids_distance_inverse(xy.cx.reindex(tr.IRIS), xy.cy.reindex(tr.IRIS))
    R["modele_iris"]["moran_residus"] = dict(zip("Ip", map(float, gc.moran(m["e"], W, 9999, SEED))))
    pd.DataFrame({"variable": ["Constante"] + list(VARS.values()), "coefficient_standardise": m["b"], "erreur_type_HC3": m["se"],
                  "ic95_bas": m["b"] - 1.968 * m["se"], "ic95_haut": m["b"] + 1.968 * m["se"], "vif": [np.nan, *m["vif"]]}).to_csv(OUT / "taux_publics_modele_iris.csv", index=False)
    d["tp_estime"] = np.nan
    d.loc[ok, "tp_estime"] = predire(m, d[ok], vs)
    d["tp_complet"] = d.tp.fillna(d.tp_estime)
    d["origine"] = np.where(d.tp.notna(), "Insee", np.where(d.tp_estime.notna(), "estimé", "non estimé"))
    d["cv_blocs"] = cv

    # arrondissements
    A = pd.DataFrame({"estime_brut": agreger(d, "tp_complet"), "observes_seuls": agreger(d, "tp")})
    A["pop_menages"] = d.groupby("COM").P22_PMEN.sum()
    A["part_pop_estimee"] = 100 * d[d.origine == "estimé"].groupby("COM").P22_PMEN.sum() / A.pop_menages
    off = pd.read_csv(RAW / "marseille_filosofi_2021.csv", dtype={"code_insee": str}).set_index("code_insee")
    A["officiel"] = off.taux_pauvrete_pct
    A["connu"] = A.officiel.where(~A.index.isin(EPREUVE))      # deux taux tenus à l'écart : ils servent d'épreuve
    k = A.connu.notna()
    if k.sum() >= 5:
        I = arrondissements(A, off, k, R, rng)
    else:                                                    # dépôt public : aucun taux de référence, donc ni calage ni validation à l'arrondissement
        A["cale"], I = A.estime_brut, None
        A["cale_loo"] = A["bas95"] = A["haut95"] = np.nan
        A["nom"] = [f"{int(c[-2:])}e" if c != "13201" else "1er" for c in A.index]
        A.drop(columns="connu").rename_axis("code_insee").to_csv(OUT / "taux_publics_arrondissements.csv")

    # grappes à l'IRIS
    u = d[d.tp_complet.notna()].copy()
    Wu = gc.poids_distance_inverse(xy.cx.reindex(u.IRIS), xy.cy.reindex(u.IRIS))
    Ig, pg = gc.moran(u.tp_complet, Wu, 9999, SEED)
    ob = u.origine == "Insee"
    Wo = gc.poids_distance_inverse(xy.cx.reindex(u.IRIS[ob]), xy.cy.reindex(u.IRIS[ob]))
    Io, po = gc.moran(u.tp_complet[ob], Wo, 9999, SEED)
    _, p, quad, *_ = lisa(u.tp_complet.to_numpy(), (Wu > 0).astype(float), 9999, rng)
    u["lisa"] = np.where(fdr_bh(p) < .05, quad, "ns")
    R["lisa_iris"] = dict(I=float(Ig), p=float(pg), I_observes=float(Io), p_observes=float(po), n=len(u), classes=u.lisa.value_counts().to_dict())
    d = d.merge(u[["IRIS", "lisa"]], on="IRIS", how="left")

    # inscrits à France Travail : quotients de localisation
    for an in (2022, 2025):
        t = pd.read_csv(EXT / f"defm_iris_marseille_{an}.csv", dtype={"CODGEO": str, "NOTE": str})
        t[f"abc{an}"] = pd.to_numeric(t.ABC, errors="coerce").where(t.NOTE == "0")
        d = d.merge(t[["CODGEO", f"abc{an}"]].rename(columns={"CODGEO": "IRIS"}), on="IRIS", how="left")
    v = (d.actifs >= 200) & d.abc2022.notna() & d.abc2025.notna()
    for an in (2022, 2025):
        d[f"ql{an}"] = ((d[f"abc{an}"] / d.actifs) / (d.loc[v, f"abc{an}"].sum() / d.loc[v, "actifs"].sum())).where(v)
    d["ecart_ql"] = d.ql2025 - d.ql2022
    R["france_travail"] = dict(n=int(v.sum()), abc2022=float(d.loc[v, "abc2022"].sum()), abc2025=float(d.loc[v, "abc2025"].sum()),
        rho_2022_2025=float(stats.spearmanr(d.ql2022[v], d.ql2025[v])[0]), rho_ql2025_pauvrete=float(stats.spearmanr(d.ql2025, d.tp, nan_policy="omit")[0]),
        rho_ecart_pauvrete=float(stats.spearmanr(d.ecart_ql, d.tp, nan_policy="omit")[0]), n_ecart_sup_02=int((d.ecart_ql.abs() > .2).sum()))

    # cumul de difficultés
    f = OUT / "emploi_mobilite_iris.csv"                     # sortie de la chaîne emploi ; à défaut, l'extrait agrégé fourni
    em = pd.read_csv(f if f.exists() else EXT / "emplois_accessibles_45min_iris.csv", dtype={"iris": str})
    d = d.merge(em[["iris", "emplois_tc_45min"]].rename(columns={"iris": "IRIS"}), on="IRIS", how="left")
    dif = {"tp_complet": 1, "ql2025": 1, "surocc": 1, "sansvoit": 1, "emplois_tc_45min": -1}
    c = (d.P22_POP >= 200) & d[list(dif)].notna().all(axis=1)
    R["cumul"] = dict(n=int(c.sum()), seuils={})
    for s in (.20, .25, .33):
        cu = sum(((d[x] * g) >= (d.loc[c, x] * g).quantile(1 - s)).astype(int) for x, g in dif.items()).where(c)
        d[f"cumul_{int(s*100)}"] = cu
        R["cumul"]["seuils"][str(s)] = dict(repartition=cu.value_counts().sort_index().astype(int).to_dict(), n4plus=int((cu >= 4).sum()),
            part_pop_4plus=float(100 * d.loc[cu >= 4, "P22_POP"].sum() / d.loc[c, "P22_POP"].sum()))
    R["cumul"]["correlations"] = d.loc[c, list(dif)].corr(method="spearman").round(2).to_dict()
    R["cumul"]["arr_4plus_20"] = d[d.cumul_20 >= 4].COM.value_counts().to_dict()
    cc = d[c]; Wc = gc.poids_distance_inverse(xy.cx.reindex(cc.IRIS), xy.cy.reindex(cc.IRIS))
    R["cumul"]["moran_20"] = dict(zip("Ip", map(float, gc.moran(cc.cumul_20, Wc, 9999, SEED))))
    d.to_csv(OUT / "taux_publics_iris.csv", index=False)
    (OUT / "taux_publics_synthese.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return d, A, I, R


if __name__ == "__main__":
    d, A, I, R = main()
    print(A.round(2).to_string())
    if I is not None:
        print(I.round(4).to_string())
    print(json.dumps(R, ensure_ascii=False, indent=0, default=str))
    print(pd.read_csv(OUT / "taux_publics_modele_iris.csv").round(3).to_string())
