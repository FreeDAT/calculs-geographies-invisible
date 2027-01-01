#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse sociospatiale de Marseille à partir de la base maîtresse des IRIS et des carreaux de 200 m.

A. prix des logements à caractéristiques comparables (modèle hédonique, effets d'IRIS réduits vers la moyenne)
B. trajectoires sociales 2017-2022, avec l'incertitude d'échantillonnage du recensement
C. accès aux services de proximité (flottement en deux temps, E2SFCA) selon la pauvreté du carreau
D. composition sociale des écoles et de leur voisinage (indice de position sociale)
E. ségrégation des ménages pauvres selon l'échelle d'observation (indice d'information spatialisé)
F. modèles spatiaux du prix (erreur, décalage) et relation locale prix-pauvreté (GWR)
G. structure commune des indicateurs (analyse factorielle, analyse parallèle) et profils d'IRIS (stabilité par rééchantillonnage)
Calculs : Linda Ben Rais (2026).
"""
import json
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.spatial import cKDTree
import geo_commun as gc
from base_publique import base, PUB, OUT
from calculs_atlas import contiguite

SEED = 20270101
PRIX = gc.BASE / "data" / "restreintes" / "ventes_logements_2021s2_2026s1.csv"
bh = lambda p: stats.false_discovery_control(np.asarray(p, float))  # noqa: E731


def ols(y, X, groupes=None):
    XtX = np.linalg.pinv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b; n, k = X.shape
    if groupes is None:
        h = np.einsum("ij,jk,ik->i", X, XtX, X); V = XtX @ (X.T * (e / (1 - h)) ** 2) @ X @ XtX
    else:
        S = pd.DataFrame(X * e[:, None]).groupby(np.asarray(groupes)).sum().values; G = len(S)
        V = XtX @ (S.T @ S) @ XtX * G / (G - 1) * (n - 1) / (n - k)
    return b, np.sqrt(np.diag(V)), e, 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))


# ------------------------------------------------------------------ A. prix
def ventes(ir):
    d = pd.read_csv(PRIX, sep=";", dtype={"com": str}); n0 = len(d)
    d["pm2"] = d.prix / d.surface; d["pieces"] = d.pieces.clip(1, 8)
    d = d[(d.vefa == 0) & d.surface.between(9, 300) & d.pm2.between(500, 15000)].copy()
    d["x"], d["y"] = gc.laea_vect(d.lon, d.lat); d["IRIS"] = gc.affecter(d.x, d.y, ir, "iris"); d = d[d.IRIS.notna()]
    d["sem"] = d.mois.str[:4] + "S" + np.where(d.mois.str[5:].astype(int) <= 6, "1", "2")
    return d, n0


def hedonique(d):
    ls = np.log(d.surface); y = np.log(d.pm2).values
    Z = pd.concat([ls - ls.mean(), (ls - ls.mean()) ** 2, (d.type == "M").astype(float), (d.type == "M") * (ls - ls.mean()), pd.get_dummies(d.sem, dtype=float).iloc[:, 1:]], axis=1).values
    g = d.IRIS.values; dm = lambda M: M - pd.DataFrame(M).groupby(g).transform("mean").values  # noqa: E731
    b = np.linalg.lstsq(dm(Z), dm(y[:, None])[:, 0], rcond=None)[0]; r = pd.Series(y - Z @ b)
    q = r.groupby(g).agg(["mean", "size"]); s2 = ((r - r.groupby(g).transform("mean")) ** 2).sum() / (len(r) - len(q) - len(b)); v = s2 / q["size"]
    m = np.average(q["mean"], weights=1 / (v + .05)); t2 = max(q["mean"].var() - v.mean(), 1e-6)
    k = t2 / (t2 + v); eb = m + k * (q["mean"] - m); et = np.sqrt(k * v)
    e = pd.DataFrame({"ventes": q["size"], "prix_ajuste": np.exp(eb), "prix_bas": np.exp(eb - 1.96 * et), "prix_haut": np.exp(eb + 1.96 * et), "prix_median": d.groupby("IRIS").pm2.median()})
    ech = np.median(d.pm2) / np.exp(np.average(np.log(e.prix_ajuste), weights=e.ventes))
    for c in ("prix_ajuste", "prix_bas", "prix_haut"):
        e[c] *= ech
    r2 = 1 - (r - r.groupby(g).transform("mean")).var() / y.var()
    return e.where(e.ventes >= 11), dict(r2=r2, r2_iris_seul=1 - dm(y[:, None]).var() / y.var())


def evolution(d):
    """Évolution du prix à IRIS constant, 2e semestre 2021 et 2022 contre 2025 et 1er semestre 2026, par arrondissement."""
    d = d.copy(); d["fin"] = d.mois.ge("2025-01").astype(float); d = d[(d.mois < "2023-01") | (d.mois >= "2025-01")]; ls = np.log(d.surface); ls -= ls.mean(); R = []
    for a, q in list(d.groupby("com")) + [("13055", d)]:
        X = np.column_stack([q.fin, ls[q.index], ls[q.index] ** 2, (q.type == "M").astype(float)]); g = q.IRIS.values
        dm = lambda M: M - pd.DataFrame(M).groupby(g).transform("mean").values  # noqa: E731
        b, s, _, _ = ols(dm(np.log(q.pm2).values[:, None])[:, 0], dm(X), g); c = 1.96 if a == "13055" else stats.t.ppf(.975, len(set(g)) - 1)
        R.append(dict(COM=a, ventes=len(q), evolution=100 * (np.exp(b[0]) - 1), bas=100 * (np.exp(b[0] - c * s[0]) - 1), haut=100 * (np.exp(b[0] + c * s[0]) - 1)))
    return pd.DataFrame(R)


# ------------------------------------------------------------------ B. trajectoires
def trajectoires(b, taux=.4, plan=2.0):
    """Écart d'évolution à la ville ; erreur approchée d'un sondage de 40 % des logements, effet de plan de 2."""
    T = pd.DataFrame(index=b.index)
    for v, n22, n17 in (("sup", "n_dip22", "n_dip17"), ("chomage", "actifs", "actifs17")):
        ok = b.habitat & b[v].notna() & b[v + "17"].notna() & (b[n22] >= 300) & (b[n17] >= 300); q = b[ok]; p1, p0 = q[v] / 100, q[v + "17"] / 100
        ville = np.average(p1, weights=q[n22]) - np.average(p0, weights=q[n17])
        se = lambda p, n: (np.maximum(p * (1 - p), .01) / (taux * n) * (1 - taux) * plan)  # noqa: E731
        s = np.sqrt(se(p1, q[n22]) + se(p0, q[n17])); z = (p1 - p0 - ville) / s
        T.loc[q.index, f"d_{v}"] = 100 * (p1 - p0); T.loc[q.index, f"ecart_{v}"] = 100 * (p1 - p0 - ville); T.loc[q.index, f"et_{v}"] = 100 * s
        T.loc[q.index, f"q_{v}"] = bh(2 * stats.norm.sf(abs(z)))
    bas = b.sup17 < np.average(b.sup17[b.habitat & b.sup17.notna()], weights=b.n_dip17[b.habitat & b.sup17.notna()])
    sig, plus = T.q_sup < .10, T.ecart_sup > 0
    T["trajectoire"] = np.select([T.d_sup.isna(), ~sig, bas & plus, ~bas & plus, bas & ~plus], [None, "non distinguable", "rattrapage", "renforcement", "décrochage"], "ralentissement")
    return T


# ------------------------------------------------------------------ C. accès aux services
SERV = {"generalistes": (["D265"], "médecins généralistes"), "pharmacies": (["D307"], "pharmacies"), "supermarches": (["B104", "B105"], "supermarchés et hypermarchés"),
        "creches": (["D502", "D509"], "établissements d'accueil du jeune enfant"), "sport": (["F111", "F121"], "gymnases et terrains de jeux")}


def e2sfca(car, off, poids, rayon):
    """Offre pour 10 000 personnes ; décroissance gaussienne ramenée à zéro au rayon."""
    f = lambda d: (np.exp(-.5 * (d / rayon) ** 2) - np.exp(-.5)) / (1 - np.exp(-.5)) * (d <= rayon)  # noqa: E731
    C, O = cKDTree(car[["x", "y"]].values), cKDTree(off); M = O.sparse_distance_matrix(C, rayon, output_type="coo_matrix"); w = f(M.data); P = poids.values
    dem = np.bincount(M.row, w * P[M.col], len(off)); r = np.where(dem > 0, 1 / np.where(dem > 0, dem, 1), 0)
    return 1e4 * np.bincount(M.col, w * r[M.row], len(car))


def acces(car):
    e = pd.read_csv(PUB / "bpe_2025_services.csv", sep=";", dtype={"TYPEQU": str})
    x, y = lambert93_laea(e.LAMBERT_X.astype(float).values, e.LAMBERT_Y.astype(float).values); e["x"], e["y"] = x, y; R = []
    car["part_pauvre"] = car.men_pauv / car.men; o = car.sort_values("part_pauvre").index; cum = car.loc[o, "ind"].cumsum() / car.ind.sum()
    car["quintile"] = pd.cut(cum, [0, .2, .4, .6, .8, 1.0001], labels=False).reindex(car.index) + 1
    for s, (codes, lib) in SERV.items():
        off = e.loc[e.TYPEQU.isin(codes), ["x", "y"]].values; dem = car.ind_0_3 if s == "creches" else car.ind
        for ray in (800, 1200, 1600):
            a = e2sfca(car, off, dem, ray); m = car.assign(a=a, w=dem).groupby("quintile").apply(lambda q: np.average(q.a, weights=q.w), include_groups=False)
            rg = (cum - .5 * car.loc[o, "ind"] / car.ind.sum()).reindex(car.index); w = dem / dem.sum(); mu = (w * a).sum(); rgw = (dem[o].cumsum() - .5 * dem[o]).reindex(car.index) / dem.sum()
            R.append(dict(service=lib, code=s, rayon=ray, lieux=len(off), moyenne=mu, indice_concentration=2 * (w * (a - mu) * (rgw - .5)).sum() / mu, sans_acces=100 * w[a == 0].sum(), **{f"q{int(i)}": v for i, v in m.items()}))
            if ray == 1200:
                car["acc_" + s] = a
    bl = pd.factorize(car.idcar_1km)[0]; nb = bl.max() + 1; rng = np.random.default_rng(SEED); q5 = (car.quintile == 5).values; IC = {}
    for s in SERV:                                     # rapport du cinquième le plus pauvre aux quatre autres, blocs de 1 km
        a = car["acc_" + s].values; dem = (car.ind_0_3 if s == "creches" else car.ind).values; f = lambda w: (np.average(a[q5], weights=(w * dem)[q5]) / np.average(a[~q5], weights=(w * dem)[~q5]))  # noqa: E731,E702
        IC[s] = [f(np.ones(len(a))), *np.percentile([f(np.bincount(rng.integers(0, nb, nb), minlength=nb)[bl]) for _ in range(2000)], [2.5, 97.5])]
    e["i"] = gc.affecter(e.x, e.y, gc.lire_iris(), "iris"); k = e.DCIRIS.astype(str).str.fullmatch(r"\d{9}"); IC["concordance_iris_bpe"] = float((e.i[k] == e.DCIRIS[k].astype(str)).mean())
    return pd.DataFrame(R), IC


def lambert93_laea(X, Y):
    """RGF93 Lambert-93 (EPSG:2154) vers ETRS89-LAEA (EPSG:3035)."""
    a, f_ = 6378137.0, 1 / 298.257222101; e = np.sqrt(2 * f_ - f_ ** 2); r = np.radians
    m = lambda p: np.cos(p) / np.sqrt(1 - (e * np.sin(p)) ** 2); t = lambda p: np.tan(np.pi / 4 - p / 2) / ((1 - e * np.sin(p)) / (1 + e * np.sin(p))) ** (e / 2)  # noqa: E731,E702
    p0, p1, p2 = r(46.5), r(44.0), r(49.0); n = (np.log(m(p1)) - np.log(m(p2))) / (np.log(t(p1)) - np.log(t(p2))); F = m(p1) / (n * t(p1) ** n); r0 = a * F * t(p0) ** n
    dx, dy = X - 700000, r0 - (Y - 6600000); rho = np.hypot(dx, dy); T = (rho / (a * F)) ** (1 / n); th = np.arctan2(dx, dy); phi = np.pi / 2 - 2 * np.arctan(T)
    for _ in range(8):
        phi = np.pi / 2 - 2 * np.arctan(T * ((1 - e * np.sin(phi)) / (1 + e * np.sin(phi))) ** (e / 2))
    return gc.laea_vect(np.degrees(th / n + r(3.0)), np.degrees(phi))


# ------------------------------------------------------------------ D. écoles
def ecoles(car, rng, rayon=600):
    i = pd.read_csv(PUB / "ips_ecoles.csv", sep=";", dtype=str); i["ips"] = pd.to_numeric(i.ips, errors="coerce")
    d = i.pivot_table(index=["uai", "secteur"], columns="rentree_scolaire", values="ips").reset_index(); an = sorted(i.rentree_scolaire.unique()); der = an[-1]
    a = pd.read_csv(PUB / "annuaire_etablissements.csv", sep=";", dtype=str).drop_duplicates("identifiant_de_l_etablissement"); tot = int(d[der].notna().sum())
    d = d[d[der].notna()].merge(a, left_on="uai", right_on="identifiant_de_l_etablissement"); d = d[d.latitude.notna()].copy()
    d["x"], d["y"] = gc.laea_vect(d.longitude.astype(float), d.latitude.astype(float)); K = cKDTree(car[["x", "y"]].values)
    L = K.query_ball_point(d[["x", "y"]].values, rayon); p = lambda c: np.array([car[c].values[j].sum() for j in L])  # noqa: E731
    d["enfants"] = p("ind_6_10"); d["pauvre_voisinage"] = 100 * p("men_pauv") / np.maximum(p("men"), 1e-9); d["ips"] = d[der]; d = d[p("men") >= 50].reset_index(drop=True)
    pub = d.secteur.str.lower().str.startswith("public"); X = np.column_stack([np.ones(len(d)), d.pauvre_voisinage - 25, ~pub, (~pub) * (d.pauvre_voisinage - 25)]).astype(float)
    b, s, e, r2 = ols(d.ips.values, X); q = d[pub]; rp = stats.linregress(q.pauvre_voisinage, q.ips); d.loc[pub, "residu"] = q.ips - rp.intercept - rp.slope * q.pauvre_voisinage
    W = gc.poids_distance_inverse(q.x, q.y, 6); I, pI = gc.moran(d.loc[pub, "residu"].values, W); ap = d.appartenance_education_prioritaire.fillna("hors éducation prioritaire")
    bt = [np.corrcoef(*q.iloc[rng.integers(0, len(q), len(q))][["pauvre_voisinage", "ips"]].values.T)[0, 1] for _ in range(2000)]
    R = dict(annees=an, ecoles_ips=tot, retenues=len(d), publiques=int(pub.sum()), privees=int((~pub).sum()), coef=dict(zip(["constante_25pct", "pente_publique", "ecart_prive_25pct", "difference_pente"], [[round(u, 3), round(v, 3)] for u, v in zip(b, s)])), r2=r2,
             mediane_publique=q.ips.median(), mediane_privee=d[~pub].ips.median(), r_publique=rp.rvalue, r_ic=np.percentile(bt, [2.5, 97.5]).tolist(), r2_publique=rp.rvalue ** 2, ecart_type_residu=float(d.residu.std()), moran_residu=[I, pI], moins80_pub=float((q.ips < 80).mean()), moins80_prive=float((d[~pub].ips < 80).mean()),
             priorite=d[pub].groupby(ap[pub]).agg(n=("ips", "size"), ips=("ips", "median"), voisinage=("pauvre_voisinage", "median")).round(1).to_dict("index"),
             stabilite=float(d[[an[0], der]].corr(method="spearman").iloc[0, 1]))
    return d, R


# ------------------------------------------------------------------ E. ségrégation selon l'échelle
def segregation(car, rng, rayons=(0, 250, 500, 1000, 2000, 4000), B=200):
    XY = car[["x", "y"]].values; D = np.hypot(XY[:, None, 0] - XY[None, :, 0], XY[:, None, 1] - XY[None, :, 1]).astype(np.float32); t, p = car.men.values, car.men_pauv.values; P = p.sum() / t.sum()
    H2 = lambda q: -(np.where(q > 0, q * np.log2(np.maximum(q, 1e-12)), 0) + np.where(q < 1, (1 - q) * np.log2(np.maximum(1 - q, 1e-12)), 0)); E = H2(P); R, cour = [], []  # noqa: E731,E702
    for r in rayons:
        K = np.eye(len(t), dtype=np.float32) if r == 0 else np.where(D < r, (1 - (D / r) ** 2) ** 2, 0); K = K.astype(np.float32); den = K @ t
        h = lambda pp: 1 - (t * H2(np.clip((K @ pp) / den, 0, 1))).sum() / (t.sum() * E)  # noqa: E731
        nul = [h(rng.binomial(np.maximum(np.round(t).astype(int), 1), P) * t / np.maximum(np.round(t), 1)) for _ in range(B)]
        obs = h(p); bl = pd.factorize(car.idcar_1km)[0]; nb = bl.max() + 1; bo = []
        q = np.clip((K @ p) / den, 0, 1)
        for _ in range(500):
            k_ = np.bincount(rng.integers(0, nb, nb), minlength=nb)[bl]; w = k_ * t; bo.append(1 - (w * H2(q)).sum() / (w.sum() * H2((k_ * p).sum() / w.sum())))
        R.append(dict(rayon=r, H=obs, bas=np.percentile(bo, 2.5), haut=np.percentile(bo, 97.5), H_hasard=np.mean(nul))); cour.append(q)
    return pd.DataFrame(R), P


# ------------------------------------------------------------------ F. modèles spatiaux
def modele_spatial(y, X, W):
    n, k = X.shape; ev = np.linalg.eigvals(W).real; b, s, e, r2 = ols(y, X); s2 = e @ e / n; M = np.eye(n) - X @ np.linalg.pinv(X); T = np.trace(W @ W + W.T @ W)
    WXb = W @ X @ b; nJ = (WXb @ M @ WXb) / s2 + T; le, ly = (e @ W @ e / s2), (e @ W @ y / s2)
    lm = dict(LM_erreur=le ** 2 / T, LM_decalage=ly ** 2 / nJ, LM_erreur_robuste=(le - T / nJ * ly) ** 2 / (T * (1 - T / nJ)), LM_decalage_robuste=(ly - le) ** 2 / (nJ - T))
    I0 = np.eye(n); lb = 1 / ev.min() + 1e-3
    def nll(l, erreur):
        A = I0 - l * W; Y = A @ y; Z = A @ X if erreur else X; bb = np.linalg.lstsq(Z, Y, rcond=None)[0]; u = Y - Z @ bb; return n / 2 * np.log(u @ u / n) - np.log(np.abs(1 - l * ev)).sum(), bb, u, Z
    out = {}
    for nom, er in (("erreur", True), ("decalage", False)):
        o = optimize.minimize_scalar(lambda l: nll(l, er)[0], bounds=(max(lb, -.99), .995), method="bounded"); l = o.x; v, bb, u, Z = nll(l, er); s2_ = u @ u / n
        h = 1e-3; ses = 1 / np.sqrt(max((nll(l + h, er)[0] - 2 * v + nll(l - h, er)[0]) / h ** 2, 1e-9)); V = s2_ * np.linalg.inv(Z.T @ Z)
        if not er:                                     # hessienne complète (beta, rho) du modèle de décalage
            G = np.linalg.solve(I0 - l * W, W); WXb = G @ X @ bb; H = np.zeros((k + 2, k + 2)); H[:k, :k] = X.T @ X / s2_; H[:k, k] = H[k, :k] = X.T @ WXb / s2_
            H[k, k] = np.trace(G @ G + G.T @ G) + WXb @ WXb / s2_; H[k, k + 1] = H[k + 1, k] = np.trace(G) / s2_; H[k + 1, k + 1] = n / (2 * s2_ ** 2); IV = np.linalg.inv(H); V = IV[:k, :k]; ses = np.sqrt(IV[k, k])
        ll = -v - n / 2 * (np.log(2 * np.pi) + 1); out[nom] = dict(coef=bb, se=np.sqrt(np.diag(V)), lam=l, se_lam=ses, AIC=2 * (k + 2) - 2 * ll, moran=gc.moran(u, W, 999)[0:2])
    llo = -n / 2 * (np.log(2 * np.pi * s2) + 1); out["ols"] = dict(coef=b, se=s, AIC=2 * (k + 1) - 2 * llo, r2=r2, moran=gc.moran(e, W, 999)); out["tests"] = {a: [c, stats.chi2.sf(c, 1)] for a, c in lm.items()}
    return out


def gwr(y, x, xy, fixes=(60, 100)):
    n = len(y); D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); X = np.column_stack([np.ones(n), x]); o = np.sort(D, 1)
    def un(m):
        h = o[:, m - 1] * 1.0001; w = np.where(D < h[:, None], (1 - (D / h[:, None]) ** 2) ** 2, 0); B, S, C = np.zeros((n, 2)), np.zeros((n, n)), np.zeros(n)
        for i in range(n):
            A = np.linalg.solve(X.T @ (w[i][:, None] * X), X.T * w[i]); B[i] = A @ y; S[i] = X[i] @ A; C[i] = (A[1] ** 2).sum()
        e = y - S @ y; tr = np.trace(S); s2 = e @ e / (n - 2 * tr + np.trace(S.T @ S)); return n * np.log(e @ e / n) + n * np.log(2 * np.pi) + n * (n + tr) / (n - 2 - tr), B, np.sqrt(C * s2), tr, 1 - e @ e / ((y - y.mean()) ** 2).sum()
    G = {m: un(m)[0] for m in [*range(14, 60, 2), *range(60, n, 20)]}; m = min(G, key=G.get); a, B, se, tr, r2 = un(m); al = .05 * 2 / tr; V = {}
    for f in (m, *fixes):
        a_, B_, se_, tr_, r_ = un(f); t_ = B_[:, 1] / se_; c = stats.norm.isf(.05 / tr_); V[f] = dict(AICc=a_, params=tr_, r2=r_, effets=[100 * (np.exp(np.percentile(B_[:, 1], u)) - 1) for u in (0, 10, 50, 90, 100)], signif_neg=int((t_ < -c).sum()), signif_pos=int((t_ > c).sum()))
    m = fixes[0]; a, B, se, tr, r2 = un(m); al = .05 * 2 / tr
    return dict(voisins=m, AICc=a, params=tr, r2=r2, seuil=stats.norm.isf(al / 2), optimum=min(G, key=G.get), variantes=V), B[:, 1], B[:, 1] / se


# ------------------------------------------------------------------ G. structure et profils
VAR = {"pauvrete": "taux de pauvreté", "sans_diplome": "sans diplôme", "france_travail25": "inscrit·es à France Travail", "monoparentales": "familles monoparentales", "suroccupation": "logements suroccupés", "c2s": "complémentaire santé solidaire",
       "hlm": "logements HLM", "sans_voiture": "ménages sans voiture", "vacants": "logements vacants", "prix_ajuste": "prix des logements", "emplois_45min": "emplois accessibles en 45 minutes", "acc_generalistes": "accès aux généralistes", "ips_voisinage": "position sociale des écoles publiques"}


def structure(b, rng):
    q = b[b.habitat][list(VAR)].dropna(); Z = q.apply(lambda s: stats.norm.ppf((s.rank() - .5) / len(s))); Z = (Z - Z.mean()) / Z.std(ddof=0); R = np.corrcoef(Z.values.T); w, v = np.linalg.eigh(R); w, v = w[::-1], v[:, ::-1]
    nul = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rng.normal(size=Z.shape).T)))[::-1] for _ in range(1000)]); k = int((w > np.percentile(nul, 95, 0)).cumprod().sum())
    L = v[:, :k] * np.sqrt(w[:k]); T = np.eye(k)
    for _ in range(200):
        B = L @ T; U, _, Vt = np.linalg.svd(L.T @ (B ** 3 - B * (B ** 2).mean(0))); T = U @ Vt
    L2 = L @ T; o = np.argsort(-(L2 ** 2).sum(0)); T = T[:, o]; L2 = L2[:, o]; sg = np.sign(L2[np.abs(L2).argmax(0), range(k)]); T, L2 = T * sg, L2 * sg; F = Z.values @ v[:, :k] / np.sqrt(w[:k]) @ T
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score as ari
    S = {}
    for c in range(2, 9):
        km = KMeans(c, n_init=30, random_state=SEED).fit(F); a = []
        for i in range(100):
            j = rng.integers(0, len(F), len(F)); a.append(ari(km.labels_, KMeans(c, n_init=5, random_state=i).fit(F[j]).predict(F)))
        S[c] = [float(np.median(a)), float(1 - km.inertia_ / ((F - F.mean(0)) ** 2).sum())]
    return q.index, Z, w, np.percentile(nul, 95, 0), k, pd.DataFrame(L2, index=list(VAR), columns=[f"axe{i + 1}" for i in range(k)]), F, S


def main():
    rng = np.random.default_rng(SEED); b, _ = base(); ir = gc.lire_iris(); R = {}
    if PRIX.exists():
        d, n0 = ventes(ir); px, R["hedonique"] = hedonique(d); R["hedonique"].update(ventes_collectees=n0, ventes_retenues=len(d), concordance_commune=float((d.IRIS.str[:5] == d.com).mean()), iris_avec_prix=int(px.prix_ajuste.notna().sum())); ev = evolution(d)
        px.dropna().round(2).rename_axis("IRIS").to_csv(PUB / "prix_logements_iris.csv"); ev.round(3).to_csv(PUB / "prix_evolution_arrondissements.csv", index=False)
        (PUB / "prix_modele.json").write_text(json.dumps(R["hedonique"], indent=1, default=float), encoding="utf-8")
    else:                                                    # dossier public : prix déjà agrégés par IRIS (onze ventes au moins)
        ev = pd.read_csv(PUB / "prix_evolution_arrondissements.csv", dtype={"COM": str}); R["hedonique"] = json.loads((PUB / "prix_modele.json").read_text(encoding="utf-8"))
    px = pd.read_csv(PUB / "prix_logements_iris.csv", dtype={"IRIS": str}).set_index("IRIS"); b = b.join(px); ev.round(3).to_csv(OUT / "prix_evolution_arrondissements.csv", index=False)
    b = b.join(trajectoires(b)); R["trajectoires"] = {k: int(v) for k, v in b.trajectoire.value_counts().items()}
    q = b[b.d_sup.notna()]; m = (q.sup + q.sup17) / 2; lg = lambda p: np.log(p.clip(1, 99) / (100 - p.clip(1, 99))); R["convergence"] = dict(ville_sup=[float(np.average(q.sup17, weights=q.n_dip17)), float(np.average(q.sup, weights=q.n_dip22))], ville_chomage=[float(np.average(q.chomage17, weights=q.actifs17)), float(np.average(q.chomage, weights=q.actifs))], rho_niveau_moyen=list(map(float, stats.spearmanr(m, q.d_sup))),
        ecart_type=[float(q.sup17.std()), float(q.sup.std())], rho_logit=list(map(float, stats.spearmanr((lg(q.sup) + lg(q.sup17)) / 2, lg(q.sup) - lg(q.sup17)))), moran=list(gc.moran(q.ecart_sup.values, gc.poids_distance_inverse(ir.set_index("iris").cx[q.index], ir.set_index("iris").cy[q.index]))), chomage_signif=int((q.q_chomage < .1).sum()), rho_chom_sup=list(map(float, stats.spearmanr(q.ecart_sup, q.ecart_chomage, nan_policy='omit'))))
    R["persistance_pauvrete"] = {a: [float(b[[f"pauvrete{a}", "pauvrete"]].dropna().corr(method="spearman").iloc[0, 1]), int(b[[f"pauvrete{a}", "pauvrete"]].dropna().shape[0])] for a in (18, 19, 20)}
    car = pd.read_csv(PUB / "filosofi_2021_carreaux_200m.csv"); xy = car.idcar_200m.str.extract(r"N(\d+)E(\d+)").astype(float); car["x"], car["y"] = xy[1] + 100, xy[0] + 100; car = car.drop_duplicates("idcar_200m").reset_index(drop=True); car["IRIS"] = gc.affecter(car.x, car.y, ir, "iris")
    A, R['acces_q5_sur_autres'] = acces(car); A.round(4).to_csv(OUT / "acces_services.csv", index=False); R["carreaux"] = dict(n=len(car), imputes=float(car.i_est_200.mean()), menages_imputes=float(car.men[car.i_est_200 == 1].sum() / car.men.sum()))
    g = car.dropna(subset=["IRIS"]).groupby("IRIS"); b = b.join(g.apply(lambda q: pd.Series({c: np.average(q[c], weights=q.ind) for c in car if c.startswith("acc_")}), include_groups=False))
    ec, R["ecoles"] = ecoles(car, rng); ec[["uai", "nom_etablissement", "secteur", "code_commune", "latitude", "longitude", "ips", "pauvre_voisinage", "residu", "appartenance_education_prioritaire"]].round(3).to_csv(OUT / "ecoles_voisinage.csv", index=False)
    p = ec[ec.secteur.str.lower().str.startswith("public")]; c = ir.set_index("iris"); cc = car.dropna(subset=["IRIS"]).groupby("IRIS").apply(lambda q: pd.Series({"gx": np.average(q.x, weights=q.ind), "gy": np.average(q.y, weights=q.ind)}), include_groups=False); dd, j = cKDTree(p[["x", "y"]].values).query(cc.values, 3)
    b = b.join(pd.Series(p.ips.values[j].mean(1), index=cc.index, name="ips_voisinage"))
    S, P = segregation(car, rng); S.round(5).to_csv(OUT / "segregation_echelles.csv", index=False); S2, _ = segregation(car[car.i_est_200 == 0].reset_index(drop=True), rng, B=20); R["segregation"] = dict(part_menages_pauvres=float(P), macro=float(S.H[4] / S.H[1]), sans_imputes=S2.H.round(4).tolist())
    # modèle du prix
    lo = pd.read_csv(gc.RAW / "base-ic-logement-2022_marseille.csv", sep=";", dtype={"IRIS": str}).set_index("IRIS"); b["ancien"] = 100 * (lo.P22_RP_ACH1919 + lo.P22_RP_ACH1945) / lo.P22_RP_ACHTOT
    co = ["pauvrete", "emplois_45min", "parc_social", "ancien", "vacants"]; q = b[b.habitat & b.prix_ajuste.notna()].dropna(subset=co); iq = ir.set_index("iris").loc[q.index].reset_index(); XY = iq[["cx", "cy"]].values
    W = gc.poids_distance_inverse(XY[:, 0], XY[:, 1], 6); Xz = np.column_stack([np.ones(len(q)), ((q[co] - q[co].mean()) / q[co].std()).values]); y = np.log(q.prix_ajuste.values); M = modele_spatial(y, Xz, W); t = []
    for nom in ("ols", "erreur", "decalage"):
        t += [dict(modele=nom, variable=v, coef=c_, se=s_, effet_pct=100 * (np.exp(c_) - 1), p=2 * stats.norm.sf(abs(c_ / s_))) for v, c_, s_ in zip(["constante"] + co, M[nom]["coef"], M[nom]["se"])]
    pd.DataFrame(t).round(5).to_csv(OUT / "prix_modeles_spatiaux.csv", index=False); R["modele_prix"] = dict(n=len(q), ecarts_types=q[co].std().round(2).to_dict(), tests=M["tests"], **{k: {a: (list(map(float, u)) if isinstance(u, tuple) else float(u)) for a, u in M[k].items() if a not in ("coef", "se")} for k in ("ols", "erreur", "decalage")}, r_prix_pauvrete=float(stats.spearmanr(q.pauvrete, q.prix_ajuste)[0]))
    G, be, tt = gwr(y, q.pauvrete.values / 10, XY); b.loc[q.index, "gwr_effet"] = 100 * (np.exp(be) - 1); b.loc[q.index, "gwr_t"] = tt; sg = abs(tt) > G["seuil"]; R["gwr"] = dict(**G, min=float(b.gwr_effet.min()), mediane=float(b.gwr_effet.median()), max=float(b.gwr_effet.max()), signif_neg=int((sg & (be < 0)).sum()), signif_pos=int((sg & (be > 0)).sum())); b.loc[q.index, "gwr_signif"] = sg
    ix, Z, vp, nul, k, L, F, St = structure(b, rng); L.round(3).to_csv(OUT / "structure_axes.csv"); R["structure"] = dict(n=len(ix), valeurs_propres=vp.round(3).tolist(), hasard95=nul.round(3).tolist(), axes=k, variance=float(vp[:k].sum() / vp.sum()), stabilite=St)
    for i in range(k):
        b.loc[ix, f"axe{i + 1}"] = F[:, i]
    from sklearn.cluster import KMeans
    lab = KMeans(4, n_init=50, random_state=SEED).fit_predict(F); b.loc[ix, "profil"] = lab; pr = b.loc[ix].groupby("profil"); o = pr.axe1.mean().sort_values(ascending=False).index
    b["profil"] = b.profil.map({k_: i + 1 for i, k_ in enumerate(o)}); pr = b[b.profil.notna()].groupby("profil"); T4 = pr[list(VAR) + ["axe1", "axe2", "acc_creches"]].median().join(pr["pop"].agg(["size", "sum"])); T4.round(3).to_csv(OUT / "profils_iris.csv"); print(T4.T.round(2).to_string())
    print(pd.crosstab(b.profil, b.COM.str[-2:]).to_string()); q = b[b.profil.notna()]
    R["structure"]["var_inter_arrondissement"] = [float(1 - ((q[c] - q.groupby("COM")[c].transform("mean")) ** 2).sum() / ((q[c] - q[c].mean()) ** 2).sum()) for c in ("axe1", "axe2")]
    b.round(4).to_csv(OUT / "analyse_iris.csv"); car[["idcar_200m", "x", "y", "IRIS", "ind", "men", "men_pauv", "part_pauvre", "quintile", "i_est_200"] + [c for c in car if c.startswith("acc_")]].round(4).to_csv(OUT / "analyse_carreaux.csv", index=False)
    (OUT / "analyse_synthese.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=None, default=float)); print(ev.round(1).to_string()); print(A.round(3).to_string()); print(S.round(4).to_string()); print(pd.DataFrame(t).round(3).to_string()); print(L.round(2).to_string())


if __name__ == "__main__":
    main()
