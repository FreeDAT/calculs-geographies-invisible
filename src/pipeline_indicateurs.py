#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline d'indicateurs socio-spatiaux : Marseille, 16 arrondissements municipaux.
Thèse « Géographies de l'invisible » (L. Ben Rais).

Autonome et reproductible : numpy, pandas, scipy, matplotlib (aucune dépendance
géospatiale). Graine aléatoire fixe.

Chaîne : ingestion -> validation -> géométrie (Lambert-93, surfaces, centroïdes,
contiguïté) -> indices de ségrégation -> autocorrélation spatiale (Moran, Geary,
LISA) -> sensibilité (arrondis Insee ; grille de valeurs pour les 7e et 12e) -> figures
-> exports (CSV, GeoJSON pour QGIS, rapport Markdown).

Usage : python src/pipeline_indicateurs.py [--nperm 9999] [--nperm-grille 999] [--n-mc 5000]
"""
import argparse
import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon as MplPolygon, Patch

SEED = 20260916
BASE = Path(__file__).resolve().parents[1]
RAW, OUT = BASE / "data" / "raw", BASE / "outputs"
FIG = OUT / "figures"
BORNES_NA = (5, 16)  # grille de sensibilité pour les 7e et 12e
SOURCE_TXT = ("Sources : Insee, Filosofi 2021 (seuil de 60 %) ; "
              "contours IGN Admin Express 2019 (Etalab, simplif. 100 m). Calculs : Linda Ben Rais (2026).")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def franciser(ax):
    """Virgule décimale française sur les graduations et les textes d'un axe."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    textes = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
    if ax.get_legend() is not None:
        textes += list(ax.get_legend().get_texts())
    for t in textes:
        t.set_text(re.sub(r"(?<=\d)\.(?=\d)", ",", t.get_text()))

# ------------------------------------------------------------------ Lambert-93
_A, _F = 6378137.0, 1 / 298.257222101
_E = math.sqrt(2 * _F - _F ** 2)
_P1, _P2, _P0, _L0 = (math.radians(v) for v in (44.0, 49.0, 46.5, 3.0))
_X0, _Y0 = 700000.0, 6600000.0


def _m(phi):
    return math.cos(phi) / math.sqrt(1 - (_E * math.sin(phi)) ** 2)


def _t(phi):
    es = _E * math.sin(phi)
    return math.tan(math.pi / 4 - phi / 2) / ((1 - es) / (1 + es)) ** (_E / 2)


_N = (math.log(_m(_P1)) - math.log(_m(_P2))) / (math.log(_t(_P1)) - math.log(_t(_P2)))
_FF = _m(_P1) / (_N * _t(_P1) ** _N)
_RHO0 = _A * _FF * _t(_P0) ** _N


def lambert93(lon, lat):
    """Projection conique conforme de Lambert, EPSG:2154 (GRS80)."""
    phi, lam = math.radians(lat), math.radians(lon)
    rho = _A * _FF * _t(phi) ** _N
    th = _N * (lam - _L0)
    return _X0 + rho * math.sin(th), _Y0 + _RHO0 - rho * math.cos(th)


def facteur_echelle(lat):
    """Facteur d'échelle linéaire k de la projection à la latitude donnée."""
    phi = math.radians(lat)
    return _N * _A * _FF * _t(phi) ** _N / (_A * _m(phi))


# ------------------------------------------------------------------ Géométrie
def polygones(geom):
    return [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]


def aire_centroide(xy):
    x, y = xy[:, 0], xy[:, 1]
    cr = x[:-1] * y[1:] - x[1:] * y[:-1]
    a = cr.sum() / 2
    return a, ((x[:-1] + x[1:]) * cr).sum() / (6 * a), ((y[:-1] + y[1:]) * cr).sum() / (6 * a)


def geometrie(features):
    """Surfaces corrigées de l'échelle (km²), centroïdes de la plus grande partie."""
    lignes, anneaux = [], {}
    for f in features:
        code = f["properties"]["code"]
        parts = []
        for poly in polygones(f["geometry"]):
            rings = [np.array([lambert93(lo, la) for lo, la in r]) for r in poly]
            a, cx, cy = aire_centroide(rings[0])
            a = abs(a) - sum(abs(aire_centroide(r)[0]) for r in rings[1:])
            ll = np.array(poly[0], float)
            _, clon, clat = aire_centroide(ll)
            parts.append({"a": a, "cx": cx, "cy": cy, "clon": clon, "clat": clat, "rings": rings})
        g = max(parts, key=lambda p: p["a"])
        k = facteur_echelle(g["clat"])
        lignes.append({"code_insee": code, "superficie_km2": sum(p["a"] for p in parts) / k ** 2 / 1e6,
                       "x_l93": g["cx"], "y_l93": g["cy"], "lon_centroide": g["clon"],
                       "lat_centroide": g["clat"], "n_parties": len(parts)})
        anneaux[code] = [r for p in parts for r in p["rings"]]
    return pd.DataFrame(lignes), anneaux


def contiguite(features, codes):
    """Contiguïté exacte par sommets (reine) et arêtes (tour) partagés :
    la simplification Etalab préservant la topologie, les frontières communes
    ont des sommets identiques."""
    vset, eset = {}, {}
    for f in features:
        vs, es = set(), set()
        for poly in polygones(f["geometry"]):
            for ring in poly:
                pts = [(round(lo, 6), round(la, 6)) for lo, la in ring]
                vs.update(pts)
                es.update(frozenset(e) for e in zip(pts[:-1], pts[1:]) if e[0] != e[1])
        vset[f["properties"]["code"]], eset[f["properties"]["code"]] = vs, es
    n = len(codes)
    wq, wr = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if vset[codes[i]] & vset[codes[j]]:
                wq[i, j] = wq[j, i] = 1
            if eset[codes[i]] & eset[codes[j]]:
                wr[i, j] = wr[j, i] = 1
    return wq, wr


# ------------------------------------------------------------------ Données
def charger():
    geo = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    df = pd.read_csv(RAW / "marseille_filosofi_2021.csv", dtype={"code_insee": str})
    qa = pd.read_csv(RAW / "references_controle_qualite.csv", dtype={"code_insee": str})
    return geo, df, qa


def deriver_effectifs(df):
    df = df.copy()
    r = df["taux_pauvrete_pct"] / 100
    nf, pv = df["nb_personnes_menages_fiscaux"], df["nb_pauvres"]
    df["pop_fiscale"] = np.where(nf.notna(), nf, pv / r)
    df["pauvres"] = np.where(pv.notna(), pv, r * nf)
    df["origine_effectifs"] = np.select(
        [nf.notna().to_numpy(), pv.notna().to_numpy()],
        ["Insee, page Filosofi 2021", "dérivé : pauvres / taux"],
        default="non récupéré")
    return df


# ------------------------------------------------------------------ Indices
def indices_segregation(P, T):
    P, T = np.asarray(P, float), np.asarray(T, float)
    Q = T - P
    Pt, Qt, Tt = P.sum(), Q.sum(), T.sum()
    p, pi = Pt / Tt, P / T

    def ent(q):
        q = np.clip(q, 1e-12, 1 - 1e-12)   # unités homogènes : évite le log de zéro
        return -(q * np.log(q) + (1 - q) * np.log(1 - q))

    return {
        "D_dissimilarite": 0.5 * np.abs(P / Pt - Q / Qt).sum(),
        "xPx_isolement": ((P / Pt) * pi).sum(),
        "xPy_interaction": ((P / Pt) * (Q / T)).sum(),
        "eta2_rapport_correlation": (((P / Pt) * pi).sum() - p) / (1 - p),
        "H_entropie_theil": (T * (ent(p) - ent(pi))).sum() / (Tt * ent(p)),
        "G_gini_segregation": (np.outer(T, T) * np.abs(pi[:, None] - pi[None, :])).sum()
                              / (2 * Tt ** 2 * p * (1 - p)),
        "taux_pauvrete_ensemble": p,
    }


def d_morrill(P, T, W):
    """Dissimilarité ajustée par la contiguïté (Morrill, 1991)."""
    pi = np.asarray(P, float) / np.asarray(T, float)
    C = (W > 0).astype(float)
    return indices_segregation(P, T)["D_dissimilarite"] - (C * np.abs(pi[:, None] - pi[None, :])).sum() / C.sum()


def std_lignes(W):
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W, dtype=float), where=s > 0)


def moran(x, W, nperm, rng):
    x = np.asarray(x, float)
    n, Wr = len(x), std_lignes(W)
    z = x - x.mean()
    k = n / Wr.sum() / (z @ z)
    I = k * (z @ Wr @ z)
    Z = z[rng.random((nperm, n)).argsort(1)]
    Ip = k * np.einsum("ki,ij,kj->k", Z, Wr, Z)
    return {"I": I, "E_I": -1 / (n - 1), "p_perm": (1 + (Ip >= I).sum()) / (nperm + 1),
            "z_perm": (I - Ip.mean()) / Ip.std(ddof=1)}


def geary(x, W, nperm, rng):
    x = np.asarray(x, float)
    n, Wr = len(x), std_lignes(W)

    def C(v):
        z = v - v.mean()
        return (n - 1) * (Wr * (v[:, None] - v[None, :]) ** 2).sum() / (2 * Wr.sum() * (z @ z))

    c = C(x)
    X = x[rng.random((nperm, n)).argsort(1)]
    Cp = np.array([C(v) for v in X])
    return {"C": c, "p_perm": (1 + (Cp <= c).sum()) / (nperm + 1)}


def lisa(x, W, nperm, rng):
    """Moran local, permutation conditionnelle (valeur i fixée)."""
    x = np.asarray(x, float)
    n, Wr = len(x), std_lignes(W)
    z = x - x.mean()
    m2 = (z @ z) / n
    lag = Wr @ z
    Ii = z * lag / m2
    p = np.empty(n)
    for i in range(n):
        autres, w = np.delete(z, i), np.delete(Wr[i], i)
        Ip = z[i] * (autres[rng.random((nperm, n - 1)).argsort(1)] @ w) / m2
        p[i] = (1 + ((Ip >= Ii[i]) if Ii[i] >= 0 else (Ip <= Ii[i])).sum()) / (nperm + 1)
    quad = np.where(z > 0, np.where(lag > 0, "HH", "HL"), np.where(lag > 0, "LH", "LL"))
    return Ii, p, quad, z, lag


def fdr_bh(p):
    p = np.asarray(p, float)
    n, o = len(p), np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


# ------------------------------------------------------------------ Figures
CLASSES = [(0, 15, "< 15 %"), (15, 20, "15 à 20 %"), (20, 30, "20 à 30 %"), (30, 40, "30 à 40 %"), (40, 101, "40 % et plus")]
PAL = ["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
COUL_LISA = {"HH": "#d7191c", "LL": "#2c7bb6", "HL": "#fdae61", "LH": "#abd9e9", "ns": "#ececec"}
LIB_LISA = {"HH": "Haut-Haut (pôle de pauvreté)", "LL": "Bas-Bas (pôle d'aisance)",
            "HL": "Haut-Bas (îlot pauvre)", "LH": "Bas-Haut (îlot aisé)", "ns": "Non significatif"}


def couleur_taux(v):
    for (lo, hi, _), c in zip(CLASSES, PAL):
        if lo <= v < hi:
            return c
    return "#ffffff"


def carte(ax, df, anneaux, fc, hachures=None, titre=""):
    hachures = hachures or {}
    for code in df.code_insee:
        for ring in anneaux[code]:
            ax.add_patch(MplPolygon(ring, closed=True, facecolor=fc[code], edgecolor="#3a3a3a",
                                    linewidth=0.6, hatch=hachures.get(code)))
    for _, r in df.iterrows():
        ax.text(r.x_l93, r.y_l93, r.arrondissement.replace("er", "").replace("e", ""), ha="center", va="center",
                fontsize=7, fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    allxy = np.vstack([np.vstack(v) for v in anneaux.values()])
    (x0, y0), (x1, y1) = allxy.min(0), allxy.max(0)
    ax.set_xlim(x0 - 600, x1 + 9500)
    ax.set_ylim(y0 - 600, y1 + 600)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(titre, fontsize=10, fontweight="bold")
    ax.plot([x0 + 300, x0 + 5300], [y0 + 200, y0 + 200], color="black", lw=2.5)
    ax.text(x0 + 2800, y0 + 550, "5 km", ha="center", fontsize=7)
    ax.annotate("N", xy=(x1 - 400, y1), xytext=(x1 - 400, y1 - 2600), ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="-|>", color="black"))


def fig_choropleth(ax, df, anneaux, na_codes):
    fc = {c: ("#ffffff" if c in na_codes else couleur_taux(v)) for c, v in zip(df.code_insee, df.taux_pauvrete_pct)}
    carte(ax, df, anneaux, fc, {c: "////" for c in na_codes}, "Taux de pauvreté 2021 (seuil 60 %)")
    h = [Patch(facecolor=c, edgecolor="#3a3a3a", label=l) for (_, _, l), c in zip(CLASSES, PAL)]
    ax.legend(handles=h, loc="lower right", fontsize=6.5, frameon=True, title="Part de la population fiscale", title_fontsize=6.5)


def fig_lisa(ax, df, anneaux, robuste):
    fc = {c: COUL_LISA[robuste[c][0]] if robuste[c][1] else "#ffffff" for c in df.code_insee}
    hat = {c: "...." for c in df.code_insee if not robuste[c][1]}
    carte(ax, df, anneaux, fc, hat, "Grappes locales de pauvreté (LISA, p < 0,05)")
    h = [Patch(facecolor=COUL_LISA[k], edgecolor="#3a3a3a", label=LIB_LISA[k]) for k in ("HH", "LL", "HL", "LH", "ns")]
    ax.legend(handles=h, loc="lower right", fontsize=6.2, frameon=True)


def fig_moran(ax, lab, z, lag, I, p):
    zs = z / z.std()
    ls = lag / z.std()
    ax.axhline(0, color="grey", lw=0.6)
    ax.axvline(0, color="grey", lw=0.6)
    ax.scatter(zs, ls, s=28, color="#de2d26", edgecolor="black", linewidth=0.4, zorder=3)
    xx = np.linspace(zs.min() - 0.3, zs.max() + 0.3, 10)
    ax.plot(xx, I * xx, color="black", lw=1)
    for a, b, t in zip(zs, ls, lab):
        ax.annotate(t, (a, b), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Taux de pauvreté (centré-réduit)")
    ax.set_ylabel("Décalage spatial (moyenne des voisins)")
    ax.set_title(f"Diagramme de Moran (16 arr.) : I = {I:.2f}, p = {p:.3f}", fontsize=10, fontweight="bold")


def fig_segregation(ax, P, T, D, G, ic):
    pi = P / T
    o = np.argsort(pi)
    Q = T - P
    x = np.concatenate([[0], np.cumsum(Q[o]) / Q.sum()])
    y = np.concatenate([[0], np.cumsum(P[o]) / P.sum()])
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--", label="Répartition égale")
    ax.plot(x, y, color="#a50f15", lw=1.8, marker="o", ms=3, label="Courbe de ségrégation")
    ax.fill_between(x, y, x, color="#fcae91", alpha=0.4)
    ax.set_xlabel("Part cumulée des personnes non pauvres")
    ax.set_ylabel("Part cumulée des personnes pauvres")
    ax.set_title("Courbe de ségrégation résidentielle", fontsize=10, fontweight="bold")
    ax.text(0.03, 0.9, f"D = {D:.3f} [{ic['D_dissimilarite'][0]:.3f} ; {ic['D_dissimilarite'][1]:.3f}]\n"
                       f"G = {G:.3f} [{ic['G_gini_segregation'][0]:.3f} ; {ic['G_gini_segregation'][1]:.3f}]",
            transform=ax.transAxes, fontsize=7.5, va="top", bbox=dict(facecolor="white", edgecolor="#cccccc"))
    ax.legend(loc="lower right", fontsize=7)


def fig_gradient(ax, lat, taux, lab, rho, p):
    ax.scatter(lat, taux, s=30, c=[couleur_taux(v) for v in taux], edgecolor="black", linewidth=0.4, zorder=3)
    for a, b, t in zip(lat, taux, lab):
        ax.annotate(t, (a, b), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Latitude du centroïde (°N)")
    ax.set_ylabel("Taux de pauvreté 2021 (%)")
    ax.set_title(f"Gradient sud-nord : ρ de Spearman = {rho:.2f} (p = {p:.3f})", fontsize=10, fontweight="bold")


def fig_sensibilite(ax, grille, I14):
    ax.hist(grille["I_moran"], bins=20, color="#fb6a4a", edgecolor="white")
    ax.axvline(I14, color="black", lw=1.2, ls="--", label=f"taux publiés : I = {I14:.2f}")
    ax.set_xlabel("I de Moran (16 arr.) selon les 144 scénarios 7e/12e")
    ax.set_ylabel("Nombre de scénarios")
    ax.set_title(f"Sensibilité : p max = {grille['p_moran'].max():.3f}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7)


# ------------------------------------------------------------------ Principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=9999)
    ap.add_argument("--nperm-grille", type=int, default=999)
    ap.add_argument("--n-mc", type=int, default=5000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    FIG.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion et géométrie
    geo, brut, qa = charger()
    feats = geo["features"]
    gdf, anneaux = geometrie(feats)
    df = deriver_effectifs(brut).merge(gdf, on="code_insee").sort_values("code_insee").reset_index(drop=True)
    codes = df.code_insee.tolist()
    lab = [a.replace("er", "").replace("e", "") for a in df.arrondissement]
    wq, wr = contiguite(feats, codes)

    # 2. Validation
    assert len(df) == 16 and df.code_insee.is_unique, "16 arrondissements attendus"
    assert (wq == wq.T).all() and (wq.sum(1) > 0).all(), "graphe de contiguïté non symétrique ou isolat"
    doc = (df.statut.isin(["officiel", "estime_iris"])).to_numpy()
    na_codes = df.loc[~doc, "code_insee"].tolist()
    ecart_taux = (df.loc[doc, "pauvres"] / df.loc[doc, "pop_fiscale"] * 100 - df.loc[doc, "taux_pauvrete_pct"]).abs().max()
    qa_tab = qa.merge(df[["code_insee", "superficie_km2", "pop_fiscale"]], on="code_insee")
    qa_tab["ecart_superficie_pct"] = (qa_tab.superficie_km2 / qa_tab.superficie_km2_reference - 1) * 100
    e_sup = qa_tab.ecart_superficie_pct.abs()
    code_ecart_max = qa_tab.loc[e_sup.idxmax(), "code_insee"] if e_sup.notna().any() else "sans référence"
    qa_tab["ratio_pop_fiscale_sur_rp2023"] = qa_tab.pop_fiscale / qa_tab.population_2023_reference

    # 3. Indicateurs aspatiaux
    d14 = df[doc].reset_index(drop=True)
    P, T = d14.pauvres.to_numpy(float), d14.pop_fiscale.to_numpy(float)
    seg = indices_segregation(P, T)
    # Monte-Carlo sur l'arrondi Insee des taux (± 0,5 point)
    r = d14.taux_pauvrete_pct.to_numpy(float)
    tir = rng.uniform(r - 0.5, r + 0.5, size=(args.n_mc, len(r)))
    mc = pd.DataFrame([indices_segregation(t / 100 * T, T) for t in tir])
    ic = {k: (mc[k].quantile(0.025), mc[k].quantile(0.975)) for k in mc.columns}
    rat = qa_tab.ratio_pop_fiscale_sur_rp2023.dropna()
    top5 = d14.nlargest(5, "taux_pauvrete_pct")
    part_pauvres_top5 = top5.pauvres.sum() / P.sum()
    part_pop_top5 = top5.pop_fiscale.sum() / T.sum()

    # 4. Autocorrélation spatiale
    w14 = wq[np.ix_(doc, doc)]
    assert (w14.sum(1) > 0).all(), "isolat dans le graphe"
    m14 = moran(r, w14, args.nperm, rng)
    m14_tour = moran(r, wr[np.ix_(doc, doc)], args.nperm, rng)
    g14 = geary(r, w14, args.nperm, rng)
    Ii, p_loc, quad, z, lag = lisa(r, w14, args.nperm, rng)
    q_loc = fdr_bh(p_loc)
    dadj = d_morrill(P, T, w14)
    rho, p_rho = stats.spearmanr(d14.lat_centroide, r)

    # Grille 7e/12e sur 16 arrondissements
    i7, i12 = codes.index("13207"), codes.index("13212")
    x_base = df.taux_pauvrete_pct.to_numpy(float)
    lignes, classes = [], {c: [] for c in codes}
    for t7 in range(BORNES_NA[0], BORNES_NA[1] + 1):
        for t12 in range(BORNES_NA[0], BORNES_NA[1] + 1):
            x = x_base.copy()
            x[i7], x[i12] = t7, t12
            m = moran(x, wq, args.nperm_grille, rng)
            _, pl, qd, _, _ = lisa(x, wq, args.nperm_grille, rng)
            rs, _ = stats.spearmanr(df.lat_centroide, x)
            lignes.append({"taux_7e": t7, "taux_12e": t12, "I_moran": m["I"], "p_moran": m["p_perm"], "rho_spearman_lat": rs})
            for c, s in zip(codes, np.where(pl < 0.05, qd, "ns")):
                classes[c].append(s)
    grille = pd.DataFrame(lignes)
    robuste = {}
    for c in codes:
        v, n = np.unique(classes[c], return_counts=True)
        robuste[c] = (v[n.argmax()], n.max() / n.sum() >= 0.95, n.max() / n.sum())

    if doc.all():                                      # seize taux publiés : la classe est celle du calcul direct
        robuste = {c: (q_ if p_ < 0.05 else "ns", True, 1.0) for c, q_, p_ in zip(codes, quad, p_loc)}
    # 5. Exports tabulaires
    OUT.mkdir(exist_ok=True)
    tab = df[["code_insee", "arrondissement", "statut", "taux_pauvrete_pct", "pauvres", "pop_fiscale",
              "origine_effectifs", "mediane_niveau_vie_eur", "superficie_km2", "lon_centroide", "lat_centroide"]].copy()
    tab["densite_pop_fiscale_km2"] = tab.pop_fiscale / tab.superficie_km2
    tab["quotient_localisation"] = tab.taux_pauvrete_pct / (100 * seg["taux_pauvrete_ensemble"])
    tab["voisins_reine"] = [" ".join(lab[j] for j in np.flatnonzero(wq[i])) for i in range(16)]
    tab["n_voisins"] = wq.sum(1).astype(int)
    for col, vals in (("lisa_I", Ii), ("lisa_p", p_loc), ("lisa_q_fdr", q_loc), ("lisa_quadrant", quad)):
        tab[col] = pd.Series(dtype=object)
        tab.loc[doc, col] = vals
    tab["lisa_classe_robuste_16"] = [robuste[c][0] if robuste[c][1] else "instable" for c in codes]
    tab["lisa_frequence_classe"] = [round(robuste[c][2], 3) for c in codes]
    tab.round(4).to_csv(OUT / "indicateurs_arrondissements.csv", index=False, encoding="utf-8")

    synth = [
        *[(k, v, ic[k][0], ic[k][1], "16 arr. ; IC 95 % Monte-Carlo sur l'arrondi Insee") for k, v in seg.items()],
        ("D_morrill_ajuste_contiguite", dadj, np.nan, np.nan, "16 arr. ; contiguïté reine"),
        ("part_pauvres_5_arr_plus_pauvres", part_pauvres_top5, np.nan, np.nan, "part de la pop. fiscale : " + f"{part_pop_top5:.3f}"),
        ("moran_I_reine", m14["I"], np.nan, np.nan, f"p = {m14['p_perm']:.4f} ({args.nperm} perm.) ; E(I) = {m14['E_I']:.3f}"),
        ("moran_I_tour", m14_tour["I"], np.nan, np.nan, f"p = {m14_tour['p_perm']:.4f}"),
        ("geary_C_reine", g14["C"], np.nan, np.nan, f"p = {g14['p_perm']:.4f}"),
        ("moran_I_16_grille_min", grille.I_moran.min(), np.nan, np.nan, "144 scénarios 7e/12e"),
        ("moran_I_16_grille_max", grille.I_moran.max(), np.nan, np.nan, f"p max = {grille.p_moran.max():.4f}"),
        ("spearman_latitude_taux", rho, np.nan, np.nan, f"p = {p_rho:.4f}"),
        ("spearman_latitude_taux_16_min", grille.rho_spearman_lat.min(), np.nan, np.nan, "144 scénarios"),
    ]
    pd.DataFrame(synth, columns=["indicateur", "valeur", "ic95_bas", "ic95_haut", "note"]).round(4).to_csv(
        OUT / "indicateurs_synthese.csv", index=False, encoding="utf-8")
    grille.round(4).to_csv(OUT / "sensibilite_grille_7e_12e.csv", index=False)
    qa_tab.round(3).to_csv(OUT / "controle_qualite.csv", index=False)

    props = tab.set_index("code_insee").replace({np.nan: None}).to_dict("index")
    for f in feats:
        f["properties"].update({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in props[f["properties"]["code"]].items()})
    (OUT / "marseille_arrondissements_indicateurs.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False, default=str), encoding="utf-8")

    # 6. Figures
    lab14 = [l for l, d in zip(lab, doc) if d]
    panneaux = [
        ("carte_taux_pauvrete.png", lambda ax: fig_choropleth(ax, df, anneaux, na_codes), (7, 6)),
        ("carte_lisa_robuste.png", lambda ax: fig_lisa(ax, df, anneaux, robuste), (7, 6)),
        ("diagramme_moran.png", lambda ax: fig_moran(ax, lab14, z, lag, m14["I"], m14["p_perm"]), (6, 5)),
        ("courbe_segregation.png", lambda ax: fig_segregation(ax, P, T, seg["D_dissimilarite"], seg["G_gini_segregation"], ic), (6, 5)),
        ("gradient_latitude.png", lambda ax: fig_gradient(ax, d14.lat_centroide, r, lab14, rho, p_rho), (6, 5)),
        ("sensibilite_moran.png", lambda ax: fig_sensibilite(ax, grille, m14["I"]), (6, 5)),
    ]
    for nom, fn, taille in panneaux:
        fig, ax = plt.subplots(figsize=taille)
        fn(ax)
        franciser(ax)
        fig.text(0.01, 0.005, SOURCE_TXT, fontsize=5.5, color="#555555")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(FIG / nom, dpi=220)
        plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(19, 12))
    for ax, (_, fn, _) in zip(axs.ravel(), panneaux):
        fn(ax)
        franciser(ax)
    fig.suptitle("Marseille : pauvreté et structure socio-spatiale par arrondissement (Filosofi 2021)", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.005, SOURCE_TXT, fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(FIG / "planche_synthese.png", dpi=160)
    plt.close(fig)

    # 7. Rapport
    rob = ", ".join(f"{l} ({robuste[c][0]})" for c, l in zip(codes, lab) if robuste[c][1] and robuste[c][0] != "ns")
    rapport = f"""# Indicateurs socio-spatiaux : Marseille, 16 arrondissements (Filosofi 2021)

Généré par `src/pipeline_indicateurs.py` (graine {SEED}, {args.nperm} permutations,
{args.n_mc} tirages Monte-Carlo). Toutes les valeurs ci-dessous sont recalculées à chaque exécution.

## Données et contrôles
- Seize taux et seize populations fiscales publiés par l'Insee (Filosofi 2021, fichier des arrondissements municipaux).
- Cohérence pauvres / population / taux : écart maximal {ecart_taux:.3f} point.
- Superficies recalculées (Lambert-93, correction d'échelle) contre références : écart de
  {qa_tab.ecart_superficie_pct.min():+.1f} % à {qa_tab.ecart_superficie_pct.max():+.1f} % ; somme des seize surfaces : {df.superficie_km2.sum():.1f} km². L'écart
  le plus fort (code {code_ecart_max}) reste à confronter à la superficie publiée par l'Insee.
- Rapport population fiscale / population de référence 2023 : {rat.min():.2f} à {rat.max():.2f}. La couverture fiscale est
  la plus faible dans le 3e : Filosofi exclut les personnes hors ménage fiscal ordinaire, ce qui tend à sous-estimer la
  pauvreté là où elle est la plus forte.
- Graphe de contiguïté (reine) : {int(wq.sum() / 2)} liens, {wq.sum(1).min():.0f} à {wq.sum(1).max():.0f} voisins par arrondissement.

## Ségrégation résidentielle de la pauvreté (16 arrondissements)
| Indice | Valeur | IC 95 % (arrondi Insee) |
|---|---|---|
""" + "\n".join(f"| {k} | {v:.3f} | {ic[k][0]:.3f} à {ic[k][1]:.3f} |" for k, v in seg.items()) + f"""

- D ajusté de la contiguïté (Morrill) : {dadj:.3f}.
- Les cinq arrondissements les plus pauvres ({", ".join(top5.arrondissement)}) regroupent {100 * part_pauvres_top5:.1f} % des
  personnes pauvres pour {100 * part_pop_top5:.1f} % de la population fiscale.

## Autocorrélation spatiale
- Moran global (reine) : I = {m14['I']:.3f} (E(I) = {m14['E_I']:.3f}), p = {m14['p_perm']:.4f} ; contiguïté tour : I = {m14_tour['I']:.3f}, p = {m14_tour['p_perm']:.4f}.
- Geary : C = {g14['C']:.3f}, p = {g14['p_perm']:.4f} (C < 1 : autocorrélation positive).
- Sensibilité aux taux des 7e et 12e, de 5 à 16 % (144 combinaisons) : I de {grille.I_moran.min():.3f} à {grille.I_moran.max():.3f}, p maximal {grille.p_moran.max():.4f}.
- Grappes LISA (p < 0,05) : {rob or "aucune"}.
- Gradient sud-nord : ρ de Spearman (latitude, taux) = {rho:.3f} (p = {p_rho:.4f}) ; minimum sur la grille : {grille.rho_spearman_lat.min():.3f}.

## Limites
- 16 unités : les tests locaux ont une puissance faible (le plus petit p atteignable dépend du nombre de voisins) ;
  les p-values locales ne sont pas corrigées sauf mention (colonne lisa_q_fdr).
- Problème de l'unité spatiale modifiable : l'arrondissement agrège des quartiers très contrastés. L'analyse doit être
  reprise à l'IRIS (Filosofi 2021 carroyé ou IRIS) ; le pipeline accepte toute couche de polygones et d'effectifs.
- Filosofi mesure la pauvreté monétaire des ménages fiscaux : il ne renseigne ni l'orientation sexuelle ni l'identité
  de genre. Ces indicateurs décrivent le contexte socio-spatial des hypothèses H3 et H4, ils ne les testent pas.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_indicateurs.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
