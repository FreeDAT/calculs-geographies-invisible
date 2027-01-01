#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculs complémentaires à partir des données de l'atlas (sorties de taux_publics.py).

1. Cumul sans poids ni seuil fixés : 20 000 tirages de poids (loi de Dirichlet), de mode de normalisation et, pour les
   taux de pauvreté estimés, d'erreur de prédiction. Résultat : probabilité, pour chaque IRIS, d'être dans le décile le plus défavorable.
2. Régions de contexte : classification ascendante de Ward sous contrainte de contiguïté ; part de la variance expliquée,
   comparée à celle des arrondissements et à des partitions contiguës tirées au hasard.
3. Relation entre pauvreté et emplois accessibles : corrélation de rang locale à noyau adaptatif, 9 999 permutations, correction
   de Benjamini et Hochberg.
4. Complétion des taux d'IRIS : la régression seule contre la régression suivie d'un krigeage des résidus.

Graine 20261231. Calculs : Linda Ben Rais (2026).      Usage : python src/calculs_atlas.py
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
import geo_commun as gc
from pipeline_indicateurs import fdr_bh
from taux_publics import VARS, ajuster, logit, expit

SEED, OUT = 20261231, gc.OUT
DOM = {"tp_complet": "pauvreté", "ql2025": "France Travail", "surocc": "suroccupation", "sansvoit": "sans voiture", "acces": "accès aux emplois (inversé)"}


def donnees():
    d = pd.read_csv(OUT / "taux_publics_iris.csv", dtype={"IRIS": str, "COM": str})
    xy = gc.lire_iris().set_index("iris")
    d["x"], d["y"] = xy.cx.reindex(d.IRIS).to_numpy() / 1000, xy.cy.reindex(d.IRIS).to_numpy() / 1000
    d["acces"] = -d.emplois_tc_45min
    c = (d.P22_POP >= 200) & d[list(DOM)].notna().all(axis=1)
    return d, d[c].reset_index(drop=True), xy


def contiguite(e, xy):
    """Graphe des IRIS qui partagent au moins un sommet ; les composantes isolées sont reliées par leur plus courte distance."""
    som = {}
    for i, p in enumerate(xy.polys.reindex(e.IRIS)):
        for poly in p:
            for r in poly:
                for q in np.round(np.asarray(r), 0):
                    som.setdefault(tuple(q), set()).add(i)
    n = len(e); A = np.zeros((n, n), bool)
    for s in som.values():
        for i in s:
            for j in s:
                A[i, j] = i != j
    D = np.hypot(e.x.to_numpy()[:, None] - e.x.to_numpy(), e.y.to_numpy()[:, None] - e.y.to_numpy())
    while True:
        k, l = connected_components(csr_matrix(A))
        if k == 1:
            return A
        m = l == np.argmin(np.bincount(l))
        i, j = np.unravel_index(np.where(m[:, None] & ~m[None, :], D, np.inf).argmin(), D.shape)
        A[i, j] = A[j, i] = True


def cumul(e, rng, rmse, T=20000):
    X = e[list(DOM)].to_numpy(float); n = len(e); est = (e.origine == "estimé").to_numpy()
    S = np.zeros(n); k = round(.1 * n); poids = np.zeros((T, 5))
    for t in range(T):
        Y = X.copy()
        Y[est, 0] = np.clip(Y[est, 0] + rng.normal(0, rmse, est.sum()), 0, 100)
        Z = (Y - Y.mean(0)) / Y.std(0) if t % 2 else stats.rankdata(Y, axis=0) / n
        poids[t] = rng.dirichlet(np.ones(5))
        S[np.argsort(-(Z @ poids[t]))[:k]] += 1
    return S / T, k


def variance_expliquee(Z, l):
    tot = ((Z - Z.mean(0)) ** 2).sum()
    return 1 - sum(((Z[l == g] - Z[l == g].mean(0)) ** 2).sum() for g in np.unique(l)) / tot


def partition_hasard(A, k, rng):
    """Partition contiguë aléatoire : k germes, croissance d'un voisin tiré au hasard à la fois."""
    n = len(A); l = np.full(n, -1); l[rng.choice(n, k, replace=False)] = np.arange(k)
    while (l < 0).any():
        i, j = np.nonzero(A & (l >= 0)[:, None] & (l < 0)[None, :])
        t = rng.integers(len(i)); l[j[t]] = l[i[t]]
    return l


def correlation_locale(e, rng, m=60, nperm=9999):
    x, y = (stats.rankdata(e[c]) for c in ("emplois_tc_45min", "tp_complet")); n = len(e)
    D = np.hypot(e.x.to_numpy()[:, None] - e.x.to_numpy(), e.y.to_numpy()[:, None] - e.y.to_numpy())
    W = np.maximum(0, 1 - (D / np.sort(D, axis=1)[:, [m]]) ** 2) ** 2
    W /= W.sum(1, keepdims=True)
    def r(xx, yy):
        mx, my = W @ xx, W @ yy
        return (W @ (xx * yy) - mx * my) / np.sqrt((W @ xx ** 2 - mx ** 2) * (W @ yy ** 2 - my ** 2))
    o = r(x, y); c = np.ones(n)
    for _ in range(nperm):
        p = rng.permutation(n)                                 # les couples sont déplacés ensemble : hypothèse d'une relation partout identique
        c += np.abs(r(x[p], y[p]) - np.corrcoef(x, y)[0, 1]) >= np.abs(o - np.corrcoef(x, y)[0, 1])
    z = np.arctanh(o) * np.sqrt(1 / (W ** 2).sum(1) - 3)       # écart à zéro, taille d'échantillon effective du noyau
    return o, c / (nperm + 1), 2 * stats.norm.sf(np.abs(z))


def krigeage(d, rng):
    vs = list(VARS); t = d[d.tp.notna() & d[vs].notna().all(axis=1)].reset_index(drop=True); P = t[["x", "y"]].to_numpy(); n = len(t)
    H = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
    def cov(h, q):
        return np.exp(q[1]) * np.exp(-h / np.exp(q[2])) + np.exp(q[0]) * (h == 0)
    def nll(q, i, e):
        L = np.linalg.cholesky(cov(H[np.ix_(i, i)], q) + 1e-9 * np.eye(len(i))); u = np.linalg.solve(L, e)
        return np.log(np.diag(L)).sum() + u @ u / 2
    def cv(plis):
        a, b = np.zeros(n), np.zeros(n)
        for g in np.unique(plis):
            i, j = np.where(plis != g)[0], np.where(plis == g)[0]
            m = ajuster(t.iloc[i], vs); f = lambda q: np.column_stack([np.ones(len(q)), (q[vs] - m["mu"]) / m["sd"]]) @ m["b"]
            e = m["e"]; o = minimize(nll, np.log([.05, .05, 1.0]), args=(i, e), method="Nelder-Mead", options=dict(maxiter=250))
            a[j] = f(t.iloc[j]); b[j] = a[j] + cov(H[np.ix_(j, i)], o.x) @ np.linalg.solve(cov(H[np.ix_(i, i)], o.x) + 1e-9 * np.eye(len(i)), e)
        return [float(np.abs(expit(v) - t.tp).mean()) for v in (a, b)], o.x
    h, q = cv(rng.permutation(np.arange(n) % 10)); bl, _ = cv(pd.factorize(t.COM)[0])
    return dict(n=n, mae_dix_plis=dict(regression=h[0], regression_krigeage=h[1]), mae_arrondissement_retire=dict(regression=bl[0], regression_krigeage=bl[1]),
                pepite=float(np.exp(q[0])), palier=float(np.exp(q[1])), portee_km=float(3 * np.exp(q[2])))


def main():
    rng = np.random.default_rng(SEED); d, e, xy = donnees(); R = dict(n=len(e))
    rmse = json.loads((OUT / "taux_publics_synthese.json").read_text(encoding="utf-8"))["modele_iris"]["validation_blocs"]["rmse"]
    p, k = cumul(e, rng, rmse); e["proba_decile"] = p; c4 = e.cumul_20 >= 4
    pop = lambda m: float(100 * e.P22_POP[m].sum() / e.P22_POP.sum())
    R["cumul"] = dict(k=k, noyau_90=int((p >= .9).sum()), incertains_10_90=int(((p >= .1) & (p < .9)).sum()), jamais=int((p < .01).sum()), pop_noyau=pop(p >= .9),
        noyau_par_arr=e.COM[p >= .9].value_counts().to_dict(), quatre_et_noyau=int((c4 & (p >= .9)).sum()), quatre=int(c4.sum()),
        quatre_sous_50=int((c4 & (p < .5)).sum()), noyau_sans_quatre=int((~c4 & (p >= .9)).sum()), cv_mc=float(np.sqrt(.25 / 20000)))
    A = contiguite(e, xy); Z = stats.zscore(e[list(DOM)].to_numpy(float))
    courbe = {}
    for g in range(2, 31):
        courbe[g] = variance_expliquee(Z, AgglomerativeClustering(g, connectivity=csr_matrix(A), linkage="ward").fit_predict(Z))
    arr = pd.factorize(e.COM)[0]; va = variance_expliquee(Z, arr); ka = len(np.unique(arr))
    H = [variance_expliquee(Z, partition_hasard(A, ka, rng)) for _ in range(999)]
    libre = {g: variance_expliquee(Z, AgglomerativeClustering(g, linkage="ward").fit_predict(Z)) for g in range(2, 31)}
    eq = next(g for g in courbe if courbe[g] >= va)
    l = AgglomerativeClustering(8, connectivity=csr_matrix(A), linkage="ward").fit_predict(Z)
    reg = lambda M: AgglomerativeClustering(8, connectivity=csr_matrix(A), linkage="ward").fit_predict(M)
    R["stabilite"] = dict(bruit_02=[adjusted_rand_score(l, reg(Z + rng.normal(0, .2, Z.shape))) for _ in range(200)],
        sans_une_variable={v: adjusted_rand_score(l, reg(np.delete(Z, j, 1))) for j, v in enumerate(DOM.values())})
    R["stabilite"]["bruit_02"] = dict(zip(("mediane", "q05"), map(float, np.quantile(R["stabilite"]["bruit_02"], [.5, .05]))))
    ordre = pd.Series(Z.mean(1)).groupby(l).mean().sort_values(ascending=False).index
    e["region"] = pd.Series(l).map({g: i + 1 for i, g in enumerate(ordre)})
    T = e.groupby("region").agg(iris=("IRIS", "size"), population=("P22_POP", "sum"), pauvrete=("tp_complet", "mean"), france_travail=("ql2025", "mean"), suroccupation=("surocc", "mean"),
                                sans_voiture=("sansvoit", "mean"), emplois_45min=("emplois_tc_45min", "mean"), arrondissements=("COM", lambda s: ", ".join(f"{int(a[-2:])}e ({n})" for a, n in s.value_counts().items())))
    T.reset_index().to_csv(OUT / "atlas_regions.csv", index=False)
    R["regions"] = dict(arrondissements=dict(k=ka, variance=va), hasard=dict(moyenne=float(np.mean(H)), q975=float(np.quantile(H, .975)), max=float(max(H)), p=(1 + sum(h >= va for h in H)) / 1000),
        contigu_meme_k=courbe[ka], libre_meme_k=libre[ka], k_equivalent=eq, contigu_8=courbe[8], liens=int(A.sum() / 2), arr_traverses=int((e.groupby("COM").region.nunique() > 1).sum()))
    pd.DataFrame({"k": list(courbe), "contigu": list(courbe.values()), "sans_contrainte": list(libre.values())}).to_csv(OUT / "atlas_regions_courbe.csv", index=False)
    for m in (40, 60, 90):
        r, ph, pz = correlation_locale(e, np.random.default_rng(SEED), m, 9999 if m == 60 else 999)
        s = fdr_bh(pz) < .05
        R[f"local_{m}"] = dict(min=float(r.min()), max=float(r.max()), positifs=int((s & (r > 0)).sum()), negatifs=int((s & (r < 0)).sum()), non_sign=int((~s).sum()), instables=int((fdr_bh(ph) < .05).sum()),
            neg_arr=e.COM[s & (r < 0)].value_counts().to_dict(), pos_arr=e.COM[s & (r > 0)].value_counts().to_dict())
        if m == 60:
            e["r_local"], e["r_signif"], e["r_ecart_signif"] = r, s, fdr_bh(ph) < .05
    R["rho_global"] = float(stats.spearmanr(e.emplois_tc_45min, e.tp_complet)[0])
    R["krigeage"] = krigeage(d, rng)
    e.drop(columns="acces").to_csv(OUT / "atlas_calculs_iris.csv", index=False)
    (OUT / "atlas_calculs_synthese.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return e, R, T


if __name__ == "__main__":
    e, R, T = main()
    print(json.dumps(R, ensure_ascii=False, indent=0, default=str)); print(T.round(1).to_string())
