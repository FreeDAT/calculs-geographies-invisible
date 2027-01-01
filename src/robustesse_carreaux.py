#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustesse des modèles de carreaux (200 m) à l'autocorrélation spatiale des résidus.

Les tableaux 12 et 40 de la thèse estiment, par moindres carrés pondérés (poids : nombre de
ménages), la part de ménages à bas revenus sur 3 204 carreaux. Les erreurs types classiques
supposent des résidus indépendants, alors que la variable expliquée présente un I de Moran de
0,65 : ce module vérifie ce que deviennent la rupture nord-sud (seuil estimé par recherche
exhaustive) et le gradient continu lorsque la dépendance spatiale est prise en compte.

Contrôles produits (outputs/robustesse_carreaux.csv) :
 1. reproduction du tableau 40 (coefficients et erreurs types classiques) ;
 2. I de Moran des résidus (contiguïté par côté, 999 permutations) ;
 3. erreurs types robustes : blocs spatiaux (1, 2 et 4 km) et noyau de Bartlett de Conley (1, 2 et 4 km) ;
 4. test de la rupture corrigé de la recherche du seuil (maximum de |t| sur 81 seuils) sous deux
    hypothèses nulles de dépendance spatiale : (a) translation torique des résidus (structure
    spatiale conservée à toutes les échelles), (b) bootstrap paramétrique d'un modèle à erreur
    spatiale (dépendance de courte portée) ;
 5. validation croisée par blocs de 2 km (10 plis, 10 répétitions, seuil réestimé dans chaque
    pli d'apprentissage) : R² hors bloc de six spécifications ;
 6. incertitude sur la position du seuil : bootstrap par blocs de 2 km.

Usage : python src/robustesse_carreaux.py
Graine fixe : deux exécutions donnent des résultats identiques.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

RACINE = Path(__file__).resolve().parent.parent
SORTIES = RACINE / "outputs"
GRAINE = 20261221
NOMS = ["constante", "part de propriétaires", "surface moyenne", "taille du ménage",
        "position nord-sud", "au nord de la rupture"]

lignes = []


def noter(test, quantite, valeur, precision=""):
    lignes.append({"test": test, "quantité": quantite, "valeur": valeur, "précision": precision})


def wls(yv, Xm, wv):
    sw = np.sqrt(wv)
    b, *_ = np.linalg.lstsq(Xm * sw[:, None], yv * sw, rcond=None)
    return b, yv - Xm @ b


def seuil_optimal(yv, wv, nv):
    """Recherche exhaustive sur 81 quantiles (de 10 % à 90 %), critère : somme pondérée des carrés."""
    meilleur = (np.inf, None)
    for s in np.quantile(nv, np.linspace(0.1, 0.9, 81)):
        d = (nv > s).astype(float)
        _, r = wls(yv, np.column_stack([np.ones(len(yv)), d]), wv)
        scr = (wv * r ** 2).sum()
        if scr < meilleur[0]:
            meilleur = (scr, s)
    return meilleur[1]


def tmax_seuils(yv, wv, nv, X0m):
    """Maximum de |t| du saut sur les 81 seuils, modèle X0 + saut (par projection)."""
    sw = np.sqrt(wv)
    Q, _ = np.linalg.qr(X0m * sw[:, None])
    yw = yv * sw
    yres = yw - Q @ (Q.T @ yw)
    meilleur = 0.0
    for s in np.quantile(nv, np.linspace(0.1, 0.9, 81)):
        dd = (nv > s).astype(float) * sw
        dres = dd - Q @ (Q.T @ dd)
        den = (dres ** 2).sum()
        if den < 1e-9:
            continue
        bd = (dres @ yres) / den
        resid = yres - bd * dres
        s2 = (resid ** 2).sum() / (len(yv) - X0m.shape[1] - 1)
        meilleur = max(meilleur, abs(bd) / np.sqrt(s2 / den))
    return meilleur


def main():
    c = pd.read_csv(SORTIES / "carroyage_marseille_indicateurs.csv")
    c = c[c.men > 0].reset_index(drop=True)
    n = len(c)
    y = (100 * c.men_basr / c.men).to_numpy()
    w = c.men.to_numpy(float)
    X = c.X.to_numpy(int)
    Y = c.Y.to_numpy(int)
    prop = (100 * c.men_prop / c.men).to_numpy()
    surf = (c.men_surf / c.men).to_numpy()
    taille = (c.ind_c / c.men).to_numpy()
    nord = (Y * 100 - (Y * 100).mean()) / 1000.0
    xy = np.column_stack([X * 100.0, Y * 100.0])
    noter("données", "carreaux habités", n)

    # 1. reproduction du tableau 40
    s_opt = seuil_optimal(y, w, nord)
    d = (nord > s_opt).astype(float)
    X0 = np.column_stack([np.ones(n), prop, surf, taille, nord])
    X1 = np.column_stack([X0, d])
    b, r = wls(y, X1, w)
    sig2 = (w * r ** 2).sum() / (n - X1.shape[1])
    se_cl = np.sqrt(np.diag(sig2 * np.linalg.inv(X1.T @ (X1 * w[:, None]))))
    noter("seuil", "position du seuil (km, par rapport à la position nord-sud moyenne)", round(s_opt, 3))
    for i, nom in enumerate(NOMS):
        noter("tableau 40", f"coefficient : {nom}", round(b[i], 3))
        noter("tableau 40", f"erreur type classique : {nom}", round(se_cl[i], 3))
        noter("tableau 40", f"p classique : {nom}",
              float(2 * (1 - stats.t.cdf(abs(b[i] / se_cl[i]), n - 6))), "t de Student, n - 6 ddl")

    # 2. Moran des résidus
    cle = {(int(a), int(bb)): i for i, (a, bb) in enumerate(zip(X, Y))}
    paires = np.array([(i, cle[(int(a) + dx, int(bb) + dy)]) for i, (a, bb) in enumerate(zip(X, Y))
                       for dx, dy in ((2, 0), (0, 2)) if (int(a) + dx, int(bb) + dy) in cle])

    def moran(z):
        z = z - z.mean()
        return (n / (2 * len(paires))) * 2 * (z[paires[:, 0]] * z[paires[:, 1]]).sum() / (z ** 2).sum()

    rng = np.random.default_rng(GRAINE)
    for lab, z in (("variable expliquée", y), ("résidus du tableau 40", r)):
        I = moran(z)
        sim = np.array([moran(rng.permutation(z)) for _ in range(999)])
        noter("Moran", f"I, {lab}", round(I, 3), f"{len(paires)} paires, 999 permutations")
        noter("Moran", f"p par permutation, {lab}", (1 + (sim >= I).sum()) / 1000)

    # 3. erreurs types robustes
    def se_blocs(km):
        blk = (X * 100 // (km * 1000)).astype(int) * 100000 + (Y * 100 // (km * 1000)).astype(int)
        A = np.linalg.inv(X1.T @ (X1 * w[:, None]))
        meat = np.zeros((6, 6))
        for u in np.unique(blk):
            idx = np.where(blk == u)[0]
            s = (X1[idx] * (w[idx] * r[idx])[:, None]).sum(0)
            meat += np.outer(s, s)
        G = len(np.unique(blk))
        adj = G / (G - 1) * (n - 1) / (n - 6)
        return np.sqrt(np.diag(adj * A @ meat @ A)), G

    arbre = cKDTree(xy)

    def se_conley(L):
        s = X1 * (w * r)[:, None]
        sm = arbre.sparse_distance_matrix(arbre, L, output_type="coo_matrix")
        k = 1 - sm.data / L
        meat = np.zeros((6, 6))
        for a in range(6):
            for bb in range(a, 6):
                v = (s[sm.row, a] * s[sm.col, bb] * k).sum() + (s[:, a] * s[:, bb]).sum()
                meat[a, bb] = meat[bb, a] = v
        A = np.linalg.inv(X1.T @ (X1 * w[:, None]))
        return np.sqrt(np.diag(A @ meat @ A * n / (n - 6)))

    for km in (1, 2, 4):
        se, G = se_blocs(km)
        p = 2 * (1 - stats.t.cdf(np.abs(b / se), G - 1))
        for i in (4, 5):
            noter("blocs spatiaux", f"erreur type, blocs de {km} km ({G} blocs) : {NOMS[i]}", round(se[i], 3))
            noter("blocs spatiaux", f"p, blocs de {km} km : {NOMS[i]}", float(p[i]), f"t de Student, {G - 1} ddl")
    for km in (1, 2, 4):
        se = se_conley(km * 1000.0)
        p = 2 * (1 - stats.norm.cdf(np.abs(b / se)))
        for i in (4, 5):
            noter("Conley", f"erreur type, rayon {km} km : {NOMS[i]}", round(se[i], 3))
            noter("Conley", f"p, rayon {km} km : {NOMS[i]}", float(p[i]), "loi normale")

    # 4. test de la rupture corrigé de la recherche du seuil
    b0, r0 = wls(y, X0, w)
    z0 = np.sqrt(w) * r0
    tobs = tmax_seuils(y, w, nord, X0)
    noter("rupture, recherche du seuil", "max |t| observé sur 81 seuils", round(tobs, 2))
    xmin, xmax, ymin, ymax = xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()
    B = 999
    rng = np.random.default_rng(GRAINE + 1)
    ts = []
    for _ in range(B):
        dx, dy = rng.uniform(0, xmax - xmin), rng.uniform(0, ymax - ymin)
        q = np.column_stack([xmin + ((xy[:, 0] - xmin + dx) % (xmax - xmin)),
                             ymin + ((xy[:, 1] - ymin + dy) % (ymax - ymin))])
        _, idx = arbre.query(q)
        ts.append(tmax_seuils(X0 @ b0 + z0[idx] / np.sqrt(w), w, nord, X0))
    ts = np.array(ts)
    noter("rupture, translation torique", "max |t| simulé, médiane", round(float(np.median(ts)), 2), f"{B} translations")
    noter("rupture, translation torique", "max |t| simulé, quantile 95 %", round(float(np.quantile(ts, .95)), 2))
    noter("rupture, translation torique", "p ajusté (recherche du seuil et structure spatiale conservée)",
          (1 + (ts >= tobs).sum()) / (B + 1))

    voisins = {}
    rows, cols = [], []
    for i, (a, bb) in enumerate(zip(X, Y)):
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            j = cle.get((int(a) + dx, int(bb) + dy))
            if j is not None:
                rows.append(i)
                cols.append(j)
    Am = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    deg = np.asarray(Am.sum(1)).ravel()
    deg[deg == 0] = 1
    W = sp.diags(1 / deg) @ Am
    I_ = sp.identity(n, format="csc")

    def ll(lam):
        e = (I_ - lam * W) @ z0
        ld = np.log(np.abs(splu((I_ - lam * W).tocsc()).U.diagonal())).sum()
        return -0.5 * n * np.log((e ** 2).sum() / n) + ld

    grille = np.linspace(0.0, 0.99, 100)
    lam = grille[int(np.argmax([ll(l) for l in grille]))]
    sig = np.std((I_ - lam * W) @ z0)
    noter("rupture, modèle à erreur spatiale", "lambda estimé sur les résidus standardisés", round(float(lam), 2))
    lu = splu((I_ - lam * W).tocsc())
    ts2 = np.array([tmax_seuils(X0 @ b0 + lu.solve(rng.normal(0, sig, n)) / np.sqrt(w), w, nord, X0)
                    for _ in range(B)])
    noter("rupture, modèle à erreur spatiale", "max |t| simulé, médiane", round(float(np.median(ts2)), 2))
    noter("rupture, modèle à erreur spatiale", "max |t| simulé, quantile 95 %", round(float(np.quantile(ts2, .95)), 2))
    noter("rupture, modèle à erreur spatiale", "p ajusté (recherche du seuil, dépendance de courte portée)",
          (1 + (ts2 >= tobs).sum()) / (B + 1))

    # 5. validation croisée par blocs
    blk = ((X * 100 // 2000).astype(int) * 1000 + (Y * 100 // 2000).astype(int))
    ub = np.unique(blk)
    H = np.column_stack([prop, surf, taille])

    def conception(kind, idx, s):
        cols = [np.ones(len(idx))]
        if "H" in kind:
            cols += [H[idx, k] for k in range(3)]
        if "g" in kind:
            cols.append(nord[idx])
        if "d" in kind:
            cols.append((nord[idx] > s).astype(float))
        return np.column_stack(cols)

    modeles = {"constante": "", "gradient": "g", "seuil": "d", "seuil + gradient": "gd",
               "logement": "H", "logement + gradient": "Hg", "logement + seuil": "Hd",
               "logement + gradient + seuil": "Hgd"}
    res = {m: [] for m in modeles}
    seuils_cv = []
    for rep in range(10):
        rc = np.random.default_rng(rep)
        pli = {u: rc.integers(0, 10) for u in ub}
        f = np.array([pli[u] for u in blk])
        num = {m: 0.0 for m in modeles}
        den = 0.0
        for k in range(10):
            te = np.where(f == k)[0]
            tr = np.where(f != k)[0]
            s = seuil_optimal(y[tr], w[tr], nord[tr])
            seuils_cv.append(s)
            mu = (w[tr] * y[tr]).sum() / w[tr].sum()
            den += (w[te] * (y[te] - mu) ** 2).sum()
            for m, kd in modeles.items():
                bb, _ = wls(y[tr], conception(kd, tr, s), w[tr])
                num[m] += (w[te] * (y[te] - conception(kd, te, s) @ bb) ** 2).sum()
        for m in modeles:
            res[m].append(1 - num[m] / den)
    for m in modeles:
        noter("validation croisée par blocs", f"R² hors bloc, {m}", round(float(np.mean(res[m])), 3),
              f"min {np.min(res[m]):.3f}, max {np.max(res[m]):.3f}, 10 plis x 10 répétitions, blocs de 2 km")
    sc = np.array(seuils_cv)
    noter("validation croisée par blocs", "position du seuil réestimée, médiane (km)", round(float(np.median(sc)), 2))
    noter("validation croisée par blocs", "position du seuil réestimée, centiles 10 et 90 (km)",
          f"{np.quantile(sc, .1):.2f} ; {np.quantile(sc, .9):.2f}")

    # 6. incertitude sur la position du seuil
    rb = np.random.default_rng(GRAINE + 2)
    groupes = {u: np.where(blk == u)[0] for u in ub}
    pos = []
    for _ in range(500):
        idx = np.concatenate([groupes[u] for u in rb.choice(ub, len(ub), replace=True)])
        pos.append(seuil_optimal(y[idx], w[idx], nord[idx]))
    pos = np.array(pos)
    noter("bootstrap par blocs de 2 km", "position du seuil, médiane (km)", round(float(np.median(pos)), 2), "500 rééchantillonnages")
    noter("bootstrap par blocs de 2 km", "position du seuil, intervalle 2,5 à 97,5 % (km)",
          f"{np.quantile(pos, .025):.2f} ; {np.quantile(pos, .975):.2f}")

    # 7. comparaison avec la partition administrative des quartiers nord (13e à 16e arrondissements)
    adm = (c.code_insee.astype(int) - 13200).isin([13, 14, 15, 16]).to_numpy().astype(float)

    def r2_pond(Xm):
        bb, rr = wls(y, Xm, w)
        return 1 - (w * rr ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
    un = np.ones(n)
    dn = (nord > s_opt).astype(float)
    noter("partition administrative", "R² pondéré, 13e à 16e arrondissements", round(r2_pond(np.column_stack([un, adm])), 3))
    noter("partition administrative", "R² pondéré, seuil estimé", round(r2_pond(np.column_stack([un, dn])), 3))
    noter("partition administrative", "R² pondéré, 13e à 16e + gradient", round(r2_pond(np.column_stack([un, adm, nord])), 3))
    noter("partition administrative", "R² pondéré, gradient seul", round(r2_pond(np.column_stack([un, nord])), 3))
    noter("partition administrative", "nord minimal des carreaux des 13e à 16e (km, par rapport à la position moyenne)",
          round(float(nord[adm == 1].min()), 2))
    noter("partition administrative", "part de carreaux classés de la même façon par le seuil estimé et par la partition",
          round(float(np.mean((nord > s_opt) == (adm == 1))), 3))

    sortie = pd.DataFrame(lignes)
    sortie.to_csv(SORTIES / "robustesse_carreaux.csv", index=False, encoding="utf-8")
    print(sortie.to_string(index=False, max_colwidth=90))


if __name__ == "__main__":
    main()
