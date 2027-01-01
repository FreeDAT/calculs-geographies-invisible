#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Approfondissement : emboîtement des échelles, profil de ségrégation, dimensions comparées.

Trois analyses que les données réunies rendent désormais possibles.

1. Décomposition emboîtée sur quatre niveaux à Marseille. Chaque carreau de 200
   mètres est rattaché à son IRIS par test d'appartenance, l'IRIS à son grand
   quartier par le référentiel officiel, le grand quartier à son arrondissement.
   La même variable traverse donc quatre échelles, ce qui permet de dire où se
   joue la ségrégation plutôt que de le supposer.

2. Profil de ségrégation spatiale. Plutôt que de choisir une échelle, on calcule
   l'indice d'information de Theil pour des voisinages de rayon croissant
   (Reardon et O'Sullivan, 2004). La courbe obtenue dit à quelle distance la
   ségrégation s'estompe, sans dépendre d'un découpage administratif.

3. Les cinq dimensions de la ségrégation (Massey et Denton, 1988) calculées pour
   les trois terrains : égalité de répartition, exposition, concentration,
   centralisation et agrégation. Jusqu'ici seules les deux premières étaient
   mesurées.

Usage : python src/approfondissement.py
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import charte_figures as cf
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, franciser, indices_segregation  # noqa: E402
from carroyage_marseille import laea  # noqa: E402

CARREAUX = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))
REFERENTIEL = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "reference_IRIS_geo2026.xlsx"))


def entropie(q):
    q = np.clip(np.asarray(q, float), 1e-12, 1 - 1e-12)
    return -(q * np.log(q) + (1 - q) * np.log(1 - q))


def H_theil(P, T):
    P, T = np.asarray(P, float), np.asarray(T, float)
    p, Tt = P.sum() / T.sum(), T.sum()
    return float((T * (entropie(p) - entropie(P / T))).sum() / (Tt * entropie(p)))


def dans_polygone(px, py, ring):
    x, y = ring[:, 0], ring[:, 1]
    x1, y1, x2, y2 = x[:-1], y[:-1], x[1:], y[1:]
    res = np.zeros(len(px), bool)
    for i in range(len(x1)):
        res ^= ((y1[i] > py) != (y2[i] > py)) & (px < (x2[i] - x1[i]) * (py - y1[i]) / (y2[i] - y1[i] + 1e-12) + x1[i])
    return res


# ------------------------------------------- 1. Emboîtement des quatre échelles
def emboitement():
    c = pd.read_csv(CARREAUX, dtype={"code_insee": str})
    c = c[c.men > 0].reset_index(drop=True)
    cx, cy = c.X.to_numpy(float) * 100 + 100, c.Y.to_numpy(float) * 100 + 100
    geo = json.loads((RAW / "iris_marseille_contours.geojson").read_text(encoding="utf-8"))
    c["iris"] = None
    for f in geo["features"]:
        code = f["properties"]["code"]
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        for poly in polys:
            ring = np.array([laea(lo, la) for lo, la in poly[0]])
            bx, by = ring[:, 0], ring[:, 1]
            cand = (c.iris.isna().to_numpy() & (cx >= bx.min()) & (cx <= bx.max())
                    & (cy >= by.min()) & (cy <= by.max()))
            if cand.sum():
                dedans = np.zeros(len(c), bool)
                dedans[cand] = dans_polygone(cx[cand], cy[cand], ring)
                c.loc[dedans, "iris"] = code
    rattaches = c.iris.notna()
    ref = pd.read_excel(REFERENTIEL, sheet_name="Emboitements_IRIS", dtype=str, skiprows=5)
    ref = ref[ref.DEPCOM.str.startswith("132")][["CODE_IRIS", "GRD_QUART", "TYP_IRIS"]]
    c = c.merge(ref, left_on="iris", right_on="CODE_IRIS", how="left")
    d = c[rattaches.to_numpy() & c.GRD_QUART.notna()].copy()

    P, T = d.men_basr.to_numpy(float), d.men.to_numpy(float)
    niveaux = {}
    for nom, cle in (("carreau de 200 m", None), ("IRIS", "iris"),
                     ("grand quartier", "GRD_QUART"), ("arrondissement", "code_insee")):
        if cle is None:
            niveaux[nom] = {"unites": len(d), "H": H_theil(P, T), "D": indices_segregation(P, T)["D_dissimilarite"]}
        else:
            a = d.groupby(cle, as_index=False)[["men_basr", "men"]].sum()
            Pa, Ta = a.men_basr.to_numpy(float), a.men.to_numpy(float)
            niveaux[nom] = {"unites": len(a), "H": H_theil(Pa, Ta),
                            "D": indices_segregation(Pa, Ta)["D_dissimilarite"]}
    return d, niveaux, int(rattaches.sum()), len(c)


# ----------------------------------------------- 2. Profil de ségrégation H(r)
def profil(d, rayons):
    P, T = d.men_basr.to_numpy(float), d.men.to_numpy(float)
    xy = np.column_stack([d.X.to_numpy(float) * 100 + 100, d.Y.to_numpy(float) * 100 + 100])
    p_ens, Tt, E = P.sum() / T.sum(), T.sum(), entropie(P.sum() / T.sum())
    dist2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    out = []
    for r in rayons:
        v = (dist2 <= r ** 2).astype(float)
        Tl, Pl = v @ T, v @ P
        H = float((T * (E - entropie(Pl / Tl))).sum() / (Tt * E))
        out.append({"rayon_m": r, "H": H, "voisins_moyens": float(v.sum(1).mean())})
    return pd.DataFrame(out)


# ------------------------------ 3. Cinq dimensions de Massey et Denton (1988)
def cinq_dimensions(P, T, aire_km2, x, y):
    P, T, A = np.asarray(P, float), np.asarray(T, float), np.asarray(aire_km2, float)
    X, Y_, At, Tt = P.sum(), (T - P).sum(), A.sum(), T.sum()
    D = 0.5 * np.abs(P / X - (T - P) / Y_).sum()
    xPx = ((P / X) * (P / T)).sum()
    delta = 0.5 * np.abs(P / X - A / At).sum()                       # concentration
    # centralisation : unités ordonnées par distance au centre de gravité de la population
    cx, cy = (T * x).sum() / Tt, (T * y).sum() / Tt
    ordre = np.argsort(np.hypot(x - cx, y - cy))
    Xc, Ac = np.cumsum(P[ordre]) / X, np.cumsum(A[ordre]) / At
    ace = float((Xc[:-1] * Ac[1:]).sum() - (Xc[1:] * Ac[:-1]).sum())  # centralisation absolue
    # agrégation : indice de proximité spatiale (White, 1983), noyau exponentiel
    d_km = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) / 1000
    c_ij = np.exp(-d_km)
    Pxx = (P[:, None] * P[None, :] * c_ij).sum() / X ** 2
    Pyy = ((T - P)[:, None] * (T - P)[None, :] * c_ij).sum() / Y_ ** 2
    Ptt = (T[:, None] * T[None, :] * c_ij).sum() / Tt ** 2
    sp = float((X * Pxx + Y_ * Pyy) / (Tt * Ptt))
    return {"égalité de répartition (D)": D, "exposition (isolement)": xPx,
            "concentration (delta)": delta, "centralisation (ACE)": ace, "agrégation (SP)": sp}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d, niveaux, rattaches, total = emboitement()
    rayons = [200, 400, 800, 1600, 3200, 6400]
    prof = profil(d, rayons)

    # Les trois terrains, mêmes dimensions
    arr = pd.read_csv(OUT / "indicateurs_arrondissements.csv", dtype={"code_insee": str})
    m = arr[arr.statut.isin(["officiel", "estime_iris"])].copy()
    xm, ym = zip(*[laea(lo, la) for lo, la in zip(m.lon_centroide, m.lat_centroide)])
    villes = {"Marseille (16 arrondissements, pauvreté)":
              cinq_dimensions(m.pauvres, m.pop_fiscale, m.superficie_km2, np.array(xm), np.array(ym))}
    casa = OUT / "casablanca_indicateurs_spatiaux.csv"
    if casa.exists():
        c = pd.read_csv(casa)
        villes["Casablanca (16 arrondissements, étranger·es)"] = cinq_dimensions(
            c.etrangers_2014, c.population_2014, c.superficie_km2, c.x.to_numpy(float), c.y.to_numpy(float))
    sth = OUT / "stockholm_indicateurs_spatiaux.csv"
    if sth.exists():
        s = pd.read_csv(sth)
        groupe = s.pop_2024 * s.part_extra_europeenne / 100
        villes["Stockholm (11 arrondissements, origine extra-européenne)"] = cinq_dimensions(
            groupe, s.pop_2024, s.superficie_km2, s.x.to_numpy(float), s.y.to_numpy(float))
    dims = pd.DataFrame(villes).T
    dims.round(3).to_csv(OUT / "cinq_dimensions.csv", encoding="utf-8")
    prof.round(4).to_csv(OUT / "profil_segregation.csv", index=False, encoding="utf-8")
    pd.DataFrame(niveaux).T.round(4).to_csv(OUT / "emboitement_echelles.csv", encoding="utf-8")

    # Figures
    fig = plt.figure(figsize=(6.3, 6.0)); gs = fig.add_gridspec(2, 2)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    noms = list(niveaux)
    axes[0].bar(range(4), [niveaux[n]["H"] for n in noms], color=["#a50f15", "#de2d26", "#fb6a4a", "#fdbb84"],
                edgecolor="black", linewidth=0.5)
    for i, n in enumerate(noms):
        axes[0].text(i, niveaux[n]["H"] + 0.004, f"{niveaux[n]['H']:.3f}".replace(".", ","), ha="center", fontsize=9)
        axes[0].text(i, 0.004, f"n = {niveaux[n]['unites']}", ha="center", fontsize=8, color="white")
    axes[0].set_xticks(range(4), [n.replace(" de 200 m", "\nde 200 m").replace(" quartier", "\nquartier") for n in noms])
    axes[0].set_ylabel("Entropie de ségrégation H")
    axes[0].set_title("a. Quatre échelles emboîtées", fontsize=11, fontweight="bold")

    axes[0].set_ylim(0, .165)
    axes[1].plot(prof.rayon_m, prof.H, marker="o", color="#a50f15", lw=2)
    for _, r in prof.iterrows():
        axes[1].annotate(f"{abs(r.H) if abs(r.H) < .005 else r.H:.2f}".replace(".", ","), (r.rayon_m, r.H), xytext=(6, 6),
                         textcoords="offset points", fontsize=8)
    axes[1].set_ylim(-.01, .13); axes[1].set_xlim(160, 11000)
    axes[1].set_xscale("log")
    axes[1].minorticks_off()
    axes[1].set_xlabel("Rayon du voisinage (m, échelle logarithmique)")
    axes[1].set_ylabel("H(r)")
    axes[1].set_title("b. Selon le rayon du voisinage", fontsize=11, fontweight="bold")

    libs = list(dims.columns)
    larg = 0.8 / len(dims)
    for k, (ville, ligne) in enumerate(dims.iterrows()):
        axes[2].bar(np.arange(len(libs)) + k * larg, ligne.values, width=larg,
                    label=ville.split(" (")[0], edgecolor="black", linewidth=0.4)
    axes[2].set_xticks(np.arange(len(libs)) + larg, [l.split(" (")[0].replace(" ", "\n") for l in libs], fontsize=8)
    axes[2].set_ylabel("Valeur de l'indice")
    axes[2].set_title("c. Cinq dimensions, trois villes", fontsize=11, fontweight="bold")
    axes[2].legend(fontsize=8)
    for ax in axes:
        franciser(ax)
    axes[0].set_xticks(range(4), [n.replace(" de 200 m", "\nde 200 m").replace(" quartier", "\nquartier") for n in noms],
                       fontsize=9)
    axes[2].set_xticks(np.arange(len(libs)) + larg, [l.split(" (")[0].replace(" ", "\n") for l in libs], fontsize=8)
    axes[1].set_xticks(prof.rayon_m, [f"{int(r)}" for r in prof.rayon_m]); axes[1].minorticks_off()
    cf.compacter(fig, 0.75)
    fig.text(0.01, 0.01, "Sources : Insee (carroyage 200 m, Filosofi, recensement), IGN, HCP, Stockholms stad.\n"
                         "Calculs : Linda Ben Rais (2026).", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(FIG / "approfondissement.png", dpi=300)
    plt.close(fig)

    lig_niv = "\n".join(f"| {n} | {v['unites']} | {v['H']:.3f} | {v['D']:.3f} |" for n, v in niveaux.items())
    lig_prof = "\n".join(f"| {int(r.rayon_m)} | {r.H:.3f} | {r.voisins_moyens:.0f} |" for _, r in prof.iterrows())
    lig_dim = "\n".join("| " + ville + " | " + " | ".join(f"{v:.3f}" for v in ligne.values) + " |"
                        for ville, ligne in dims.iterrows())
    cent_mars = dims.iloc[0]['centralisation (ACE)']
    cent_sthlm = dims.iloc[-1]['centralisation (ACE)']
    perte = 100 * (1 - niveaux["arrondissement"]["H"] / niveaux["carreau de 200 m"]["H"])
    rapport = f"""# Approfondissements : emboîtement des échelles, profil continu, dimensions comparées

Généré par `src/approfondissement.py`. {rattaches} carreaux sur {total} ont été rattachés à un IRIS par test
d'appartenance ; les autres tombent hors des contours ou dans un IRIS écarté.

## 1. Une même variable, quatre échelles emboîtées

| Niveau | Unités | Entropie H | Dissimilarité D |
|---|---|---|---|
{lig_niv}

Lecture : la ségrégation mesurée décroît régulièrement à mesure que l'on agrège, et l'arrondissement n'en restitue
que {100 - perte:.0f} %. Autrement dit, **{perte:.0f} % de la ségrégation marseillaise est invisible à l'échelle
administrative**, et le grand quartier, pourtant plus fin, en manque encore une part substantielle. Ce résultat
donne une mesure à ce que la littérature appelle le problème de l'unité spatiale modifiable, au lieu de s'en
tenir à une mise en garde.

*Source : Insee, données carroyées à 200 m (revenus fiscaux localisés 2010) ; contours IRIS de l'IGN ; référentiel
des emboîtements de l'Insee. Calculs : Linda Ben Rais (2026).*

## 2. Profil de ségrégation : se passer du découpage

| Rayon du voisinage (m) | H(r) | Carreaux voisins en moyenne |
|---|---|---|
{lig_prof}

Plutôt que de choisir une maille, on mesure la ségrégation dans des voisinages de rayon croissant centrés sur
chaque carreau (Reardon et O'Sullivan, 2004). La courbe décroît de {prof.H.iloc[0]:.3f} à {prof.H.iloc[-1]:.3f} :
la ségrégation marseillaise est d'abord un phénomène de voisinage immédiat, qui se dilue à mesure que l'on
élargit la fenêtre. À {rayons[2]} mètres, soit la distance d'une marche de dix minutes, il en subsiste encore
{100 * prof.H.iloc[2] / prof.H.iloc[0]:.0f} % ; à {rayons[-1] // 1000} kilomètres, {100 * prof.H.iloc[-1] / prof.H.iloc[0]:.0f} %.
C'est une façon de dire que la frontière sociale se joue d'abord à l'échelle où les gens se croisent. La valeur
très légèrement négative au rayon le plus large est un artefact numérique : à cette distance, chaque voisinage
recouvre presque toute la ville et l'indice tend vers zéro, c'est-à-dire vers l'absence de ségrégation mesurable
à cette échelle.

*Source : Insee, données carroyées à 200 m. Calculs : Linda Ben Rais (2026).*

## 3. Les cinq dimensions de la ségrégation dans les trois villes

| Terrain | {" | ".join(dims.columns)} |
|---|{"---|" * len(dims.columns)}
{lig_dim}

Massey et Denton (1988) distinguent cinq dimensions irréductibles, et le tableau montre qu'elles ne vont pas
ensemble. Marseille est la ville où la centralisation est la plus forte ({cent_mars:.2f}) : la pauvreté y est plus
centrale que la surface de la ville, ce qui recoupe le résultat obtenu plus haut, à savoir que les arrondissements
les plus pauvres ne sont pas les quartiers nord mais le centre ancien. Stockholm présente au contraire une
centralisation négative ({cent_sthlm:.2f}) : sa population d'origine extra-européenne est plus périphérique que la
ville elle-même, configuration des grands ensembles de la couronne. Casablanca, enfin, combine la dissimilarité la
plus élevée et l'exposition la plus faible, ce qui n'a rien de contradictoire : un groupe très minoritaire peut
être fortement séparé sans jamais être isolé, puisqu'il reste partout en petit nombre.

Une tension mérite d'être signalée plutôt que lissée. L'indice d'agrégation place Stockholm en tête (1,15) alors
que son indice de Moran était faible et non significatif. Les deux mesures ne disent pas la même chose : le Moran
porte sur la ressemblance entre unités voisines, l'indice de proximité sur la distance moyenne entre membres d'un
même groupe, et il est sensible à la taille des unités. Avec onze arrondissements très étendus, la seconde mesure
capte un regroupement que la première ne voit pas. Les deux premières étaient déjà mesurées, les
trois autres exigeaient des géométries, désormais disponibles pour les trois terrains. La lecture se fait colonne
par colonne, et non ligne par ligne : les variables diffèrent d'une ville à l'autre, mais la forme de la
ségrégation se compare.

*Sources : Insee Filosofi 2021 et contours IGN pour Marseille ; HCP et contours OpenStreetMap pour Casablanca ;
Stockholms stad et SCB pour Stockholm. Calculs : Linda Ben Rais (2026).*

## Limites

Le rattachement des carreaux aux IRIS repose sur le centre du carreau : un carreau à cheval sur deux IRIS est
attribué entièrement à l'un d'eux. Le profil de ségrégation emploie un voisinage uniforme, et non un noyau
décroissant, ce qui en fait une approximation de la formulation originale. Enfin, les cinq dimensions sont
calculées sur des variables différentes selon les villes : elles décrivent des formes, non des niveaux
comparables.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_approfondissement.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
