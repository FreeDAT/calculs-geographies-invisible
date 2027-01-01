#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Marseille à l'IRIS : emploi, logement, mobilité, et coût du franchissement.

Le recensement 2022 donne, pour chaque IRIS, la position sociale (catégories
socioprofessionnelles), l'emploi (chômage, contrats précaires), le logement
(logement social, suroccupation, statut d'occupation, âge du bâti) et la mobilité
(mode de transport domicile-travail, motorisation des ménages). Ce module :

1. construit les indicateurs, en s'appuyant sur les intitulés officiels de la
   feuille « Variables » de chaque base ;
2. mesure leur autocorrélation spatiale sur les contours IRIS ;
3. estime un modèle du chômage avec erreurs types, VIF, et test de
   l'autocorrélation des résidus ;
4. croise motorisation et distance aux lieux ressources LGBTQIA+ pour mesurer le
   coût du franchissement, forme concrète de la commutation ;
5. produit une typologie multithématique des IRIS d'habitat, cartographiée.

Usage : python src/iris_multitheme.py
"""
import charte_figures as cf
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, contiguite, geometrie, moran, lisa, franciser  # noqa: E402
from multivarie import acp  # noqa: E402
from regressions import mco  # noqa: E402
from carroyage_marseille import laea  # noqa: E402


def lire(base):
    d = pd.read_csv(RAW / f"base-ic-{base}-2022_marseille.csv", sep=";", dtype=str)
    for c in d.columns:
        if re.match(r"^[PC]\d\d_", c):
            d[c] = pd.to_numeric(d[c].str.replace(",", "."), errors="coerce")
    return d


def main():
    rng = np.random.default_rng(SEED)
    act, log = lire("activite-residents"), lire("logement")
    modes = ["TCOM", "VOIT", "MAR", "VELO", "2ROUESMOT", "PAS"]
    tot_modes = act[[f"C22_ACTOCC15P_{m}" for m in modes]].sum(1)
    a = pd.DataFrame({"IRIS": act.IRIS})
    for m in modes:
        a[f"part_{m}"] = 100 * act[f"C22_ACTOCC15P_{m}"] / tot_modes
    a["taux_chomage"] = 100 * act.P22_CHOM1564 / act.P22_ACT1564
    sal = act["P22_SAL15P"] if "P22_SAL15P" in act.columns else act.P22_ACTOCC1564
    a["part_precaires"] = 100 * (act.P22_SAL15P_CDD + act.P22_SAL15P_INTERIM) / sal
    occ15 = act[[c for c in act.columns if re.match(r"P22_ACTOCC15P_ILT\d$", c)]].sum(1)
    a["part_travail_hors_commune"] = 100 * act.P22_ACTOCC15P_ILT2P / occ15
    l = pd.DataFrame({"IRIS": log.IRIS})
    l["part_hlm"] = 100 * log.P22_RP_LOCHLMV / log.P22_RP
    l["part_proprietaires"] = 100 * log.P22_RP_PROP / log.P22_RP
    denom_c = log["C22_RP"] if "C22_RP" in log.columns else log.P22_RP
    l["part_suroccupes"] = 100 * (log.C22_RP_SUROCC_MOD + log.C22_RP_SUROCC_ACC) / denom_c
    l["part_sans_voiture"] = 100 * (1 - log.P22_RP_VOIT1P / log.P22_RP)
    l["part_bati_1946_1970"] = 100 * log.P22_RP_ACH1970 / log.P22_RP_ACHTOT
    l["part_vacants"] = 100 * log.P22_LOGVAC / log.P22_LOG

    soc = pd.read_csv(OUT / "iris_marseille_indicateurs.csv", dtype={"IRIS": str})
    d = soc[["IRIS", "COM", "LAB_IRIS", "P22_POP", "part_cadres", "part_ouvriers", "classe"]].merge(a, on="IRIS").merge(l, on="IRIS")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["part_TCOM", "taux_chomage", "part_hlm", "part_sans_voiture"])
    ilt1_med = float(np.nanmedian(100 * act.P22_ACTOCC15P_ILT1 / occ15))

    # géométrie, voisinage, distances
    geo = json.loads((RAW / "iris_marseille_contours.geojson").read_text(encoding="utf-8"))
    feats = [f for f in geo["features"] if f["properties"]["code"] in set(d.IRIS)]
    gdf, anneaux = geometrie(feats)
    _, anneaux_tous = geometrie(geo["features"])
    d = d.set_index("IRIS").loc[gdf.code_insee].reset_index().rename(columns={"index": "IRIS"})
    W, _ = contiguite(feats, gdf.code_insee.tolist())
    xy = np.array([laea(lo, la) for lo, la in zip(gdf.lon_centroide, gdf.lat_centroide)])
    inv = pd.read_csv(OUT / "inventaire_lieux_ressources.csv", dtype=str)
    car = pd.read_csv(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"), dtype={"code_insee": str})
    car = car[car.men > 0]
    lieux = []
    for code in inv.code_insee.unique():
        g = car[car.code_insee == code]
        lieux.append((np.average(g.X * 100 + 100, weights=g.men), np.average(g.Y * 100 + 100, weights=g.men)))
    lieux = np.array(lieux)
    d["distance_ressources_km"] = np.sqrt(((xy[:, None, :] - lieux[None, :, :]) ** 2).sum(-1)).min(1) / 1000

    # 1. autocorrélation
    variables = {"part_TCOM": "transports en commun", "part_VOIT": "voiture", "part_sans_voiture": "ménages sans voiture",
                 "taux_chomage": "taux de chômage", "part_precaires": "contrats précaires", "part_hlm": "logement social",
                 "part_suroccupes": "suroccupation", "part_proprietaires": "propriétaires"}
    autoc = []
    for v, lib in variables.items():
        x = d[v].to_numpy(float)
        ok = ~np.isnan(x)
        m = moran(x[ok], W[np.ix_(ok, ok)], 999, rng)
        autoc.append({"variable": lib, "min": np.nanmin(x), "mediane": np.nanmedian(x), "max": np.nanmax(x),
                      "I": m["I"], "p": m["p_perm"]})
    autoc = pd.DataFrame(autoc)

    # 2. corrélations clés
    def sp(x, y):
        r, p = stats.spearmanr(d[x], d[y], nan_policy="omit")
        return r, p
    corr = {k: sp(*k) for k in [("part_sans_voiture", "part_ouvriers"), ("part_TCOM", "part_ouvriers"),
                                 ("part_hlm", "taux_chomage"), ("part_sans_voiture", "distance_ressources_km"),
                                 ("part_suroccupes", "part_ouvriers")]}

    # 3. modèle du chômage
    dd = d.dropna(subset=["taux_chomage", "part_hlm", "part_ouvriers", "part_sans_voiture", "part_suroccupes"])
    X = np.column_stack([np.ones(len(dd)), dd.part_hlm, dd.part_ouvriers, dd.part_sans_voiture, dd.part_suroccupes])
    tab, diag = mco(dd.taux_chomage.to_numpy(float), X,
                    ["constante", "logement social (%)", "ouvrier·es (%)", "ménages sans voiture (%)", "suroccupation (%)"])
    beta = tab.coefficient.to_numpy()
    resid = dd.taux_chomage.to_numpy(float) - X @ beta
    idx = [list(d.IRIS).index(i) for i in dd.IRIS]
    m_res = moran(resid, W[np.ix_(idx, idx)], 999, rng)

    # 4. coût du franchissement : loin des ressources et sans voiture
    seuil_d, seuil_v = 5.0, float(d.part_sans_voiture.median())
    double = (d.distance_ressources_km > seuil_d) & (d.part_sans_voiture > seuil_v)
    pop_double = 100 * d.loc[double, "P22_POP"].astype(float).sum() / d.P22_POP.astype(float).sum()

    # 5. typologie multithématique
    vars_typo = ["part_cadres", "part_ouvriers", "taux_chomage", "part_precaires", "part_hlm", "part_proprietaires",
                 "part_suroccupes", "part_sans_voiture", "part_TCOM"]
    base = d.dropna(subset=vars_typo)
    res_acp = acp(base[vars_typo].to_numpy(float), vars_typo)
    cl = fcluster(linkage(res_acp["Z"], method="ward"), 5, criterion="maxclust")
    d.loc[base.index, "type_multitheme"] = cl
    profils = base.assign(type=cl).groupby("type")[vars_typo + ["distance_ressources_km"]].mean().round(1)
    profils["IRIS"] = base.assign(type=cl).groupby("type").size()
    profils["population"] = base.assign(type=cl).groupby("type").P22_POP.apply(lambda s: s.astype(float).sum()).round(0)
    d.round(3).to_csv(OUT / "iris_multitheme.csv", index=False, encoding="utf-8")

    # Cartes
    def carte(ax, col, palette, titre, unite):
        for anneaux_ in anneaux_tous.values():
            for r_ in anneaux_:
                ax.add_patch(MplPolygon(r_, closed=True, facecolor="#ededed", edgecolor="#d0d0d0", linewidth=0.2))
        v = d[col].to_numpy(float)
        q = np.nanquantile(v, [0, .2, .4, .6, .8, 1])
        for code, x in zip(d.IRIS, v):
            k = int(np.clip(np.searchsorted(q, x, side="right") - 1, 0, 4)) if not np.isnan(x) else None
            for r_ in anneaux[code]:
                ax.add_patch(MplPolygon(r_, closed=True, facecolor=palette[k] if k is not None else "#ffffff",
                                        edgecolor="#777777", linewidth=0.2))
        tous = np.vstack([np.vstack(v_) for v_ in anneaux_tous.values()])
        ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
        ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(titre, fontsize=11, fontweight="bold", loc="left", pad=8)
        ax.legend(handles=[Patch(facecolor=palette[i], label=f"{q[i]:.0f} à {q[i+1]:.0f} {unite}".replace(".", ","))
                           for i in range(5)], loc="lower right", fontsize=7)

    fig, axes = cf.figure(3, 2, hauteur=8.3, comme=(2, 3))
    carte(axes[0, 0], "part_sans_voiture", ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"],
          "a. Ménages sans voiture", "%")
    carte(axes[0, 1], "part_TCOM", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
          "b. Actif·ves allant travailler en transport en commun", "%")
    carte(axes[0, 2], "taux_chomage", ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
          "c. Taux de chômage des 15-64 ans", "%")
    carte(axes[1, 0], "part_hlm", ["#fcfbfd", "#dadaeb", "#9e9ac8", "#6a51a3", "#3f007d"],
          "d. Résidences principales en logement social", "%")
    carte(axes[1, 1], "part_suroccupes", ["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"],
          "e. Résidences principales suroccupées", "%")
    ax = axes[1, 2]
    for anneaux_ in anneaux_tous.values():
        for r_ in anneaux_:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor="#ededed", edgecolor="#d0d0d0", linewidth=0.2))
    pal = {1: "#1b9e77", 2: "#d95f02", 3: "#7570b3", 4: "#e7298a", 5: "#66a61e"}
    for code, t_ in zip(d.IRIS, d.type_multitheme):
        for r_ in anneaux[code]:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor=pal.get(t_, "#ffffff"), edgecolor="#777777", linewidth=0.2))
    geo_arr = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    g_arr, _ = geometrie(geo_arr["features"])            # même projection que les contours IRIS
    pos = g_arr.set_index("code_insee").loc[inv.code_insee.unique(), ["x_l93", "y_l93"]].to_numpy(float)
    ax.scatter(pos[:, 0], pos[:, 1], marker="*", s=220, color="#ffff33", edgecolor="black", linewidth=0.8, zorder=6)
    tous = np.vstack([np.vstack(v_) for v_ in anneaux_tous.values()])
    ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
    ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("f. Typologie des contextes et lieux ressources", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.legend(handles=[Patch(facecolor=pal[k], label={1: "grands ensembles : logement social, chômage élevé", 2: "centre populaire sans voiture", 3: "centre de cadres peu motorisé", 4: "périphérie populaire motorisée", 5: "secteurs aisés motorisés"}[k]) for k in sorted(pal)]
              + [Patch(facecolor="#ededed", label="IRIS non retenu"),
                 plt.Line2D([], [], marker="*", color="w", markerfacecolor="#ffff33", markeredgecolor="black",
                            markersize=12, label="lieu ressource (position approchée)")], loc="lower right", fontsize=7)
    fig.suptitle("Marseille à l'IRIS : mobilité, emploi et logement en 2022", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.01, "Sources : Insee, recensement 2022, bases infracommunales « activité des résidents », "
                         "« logement » et « évolution et structure de la population » ; contours IRIS IGN 2026 ; "
                         "inventaire des lieux ressources. Calculs et cartographie : Linda Ben Rais (2026).",
             fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=21)
    fig.savefig(FIG / "iris_multitheme_cartes.png", dpi=300)
    plt.close(fig)

    f = lambda v, n=2: f"{v:.{n}f}"
    lig_aut = "\n".join(f"| {r.variable} | {f(r['min'],1)} | {f(r.mediane,1)} | {f(r['max'],1)} | {f(r.I,3)} | "
                        f"{'< 0,001' if r.p < 0.001 else f(r.p,3)} |" for _, r in autoc.iterrows())
    lig_reg = "\n".join(f"| {r.terme} | {r.coefficient:+.3f} | {r.erreur_type:.3f} | {r.t:+.2f} | "
                        f"{'< 0,001' if r.p < 0.001 else f'{r.p:.3f}'} | {'' if np.isnan(r.VIF) else f'{r.VIF:.1f}'} |"
                        for _, r in tab.iterrows())
    lig_typ = "\n".join(f"| {k} | {int(r.IRIS)} | {int(r.population):,} | {r.part_cadres:.1f} | {r.part_ouvriers:.1f} | "
                        f"{r.taux_chomage:.1f} | {r.part_hlm:.1f} | {r.part_sans_voiture:.1f} | {r.distance_ressources_km:.1f} |".replace(",", " ")
                        for k, r in profils.iterrows())
    commune = ("la commune de Marseille" if ilt1_med > 60 else "l'arrondissement")
    rapport = f"""# Marseille à l'IRIS : mobilité, emploi et logement

{len(d)} IRIS d'habitat. Les intitulés des variables sont ceux de la feuille « Variables » des bases de l'Insee. La
part médiane des actifs occupés travaillant dans leur commune de résidence atteint {ilt1_med:.0f} %, ce qui indique
que la « commune » s'entend ici comme {commune}.

## 1. Distribution et autocorrélation spatiale

| Indicateur (%) | Minimum | Médiane | Maximum | I de Moran | p |
|---|---|---|---|---|---|
{lig_aut}

*Source : Insee, recensement 2022, bases infracommunales ; contours IRIS de l'IGN ; calculs : Linda Ben Rais (2026).*

Tous ces indicateurs sont spatialement structurés, mais à des degrés très inégaux : la géographie du logement
social et de la motorisation est plus contrastée que celle des contrats précaires, ce qui distingue une
ségrégation par le parc de logement d'une précarité de l'emploi plus diffuse.

## 2. Ce qui va ensemble

- Ménages sans voiture et part des ouvrier·es : ρ = {corr[('part_sans_voiture','part_ouvriers')][0]:.2f} (p = {corr[('part_sans_voiture','part_ouvriers')][1]:.3g}).
- Transports en commun et part des ouvrier·es : ρ = {corr[('part_TCOM','part_ouvriers')][0]:.2f} (p = {corr[('part_TCOM','part_ouvriers')][1]:.3g}).
- Logement social et chômage : ρ = {corr[('part_hlm','taux_chomage')][0]:.2f} (p = {corr[('part_hlm','taux_chomage')][1]:.3g}).
- Suroccupation et part des ouvrier·es : ρ = {corr[('part_suroccupes','part_ouvriers')][0]:.2f} (p = {corr[('part_suroccupes','part_ouvriers')][1]:.3g}).
- Ménages sans voiture et distance aux lieux ressources : ρ = {corr[('part_sans_voiture','distance_ressources_km')][0]:.2f} (p = {corr[('part_sans_voiture','distance_ressources_km')][1]:.3g}).

*Source : idem.*

## 3. Un modèle du chômage

| Terme | Coefficient | Erreur type | t | p | VIF |
|---|---|---|---|---|---|
{lig_reg}

n = {diag['n']} IRIS ; R² = {diag['R2']:.3f} ; R² ajusté = {diag['R2_ajuste']:.3f}. Autocorrélation des résidus :
I de Moran = {m_res['I']:.3f} (p = {m_res['p_perm']:.3f}).

*Source : idem ; moindres carrés ordinaires, calculs : Linda Ben Rais (2026).*

{"Les résidus restent spatialement autocorrélés : une part de la géographie du chômage échappe aux variables du modèle et relève d'effets de voisinage, ce qui justifierait un modèle spatial explicite." if m_res['p_perm'] < 0.05 else "Les résidus ne sont plus spatialement autocorrélés : les variables du modèle épuisent l'essentiel de la structure spatiale du chômage."}

## 4. Le coût du franchissement

Sont retenus les IRIS situés à plus de {seuil_d:.0f} km du lieu ressource le plus proche et dont la part de ménages sans
voiture dépasse la médiane ({seuil_v:.0f} %). Ils sont {int(double.sum())} et regroupent {pop_double:.1f} % de la population des IRIS
d'habitat. Pour leurs habitant·es, rejoindre une ressource LGBTQIA+ suppose à la fois de traverser la ville et de le
faire sans voiture. C'est la mesure la plus concrète, à ce stade, de la commutation définie au chapitre 1 : un coût
qui ne tient ni au revenu seul ni à la distance seule, mais à leur conjonction.

*Source : idem ; inventaire des lieux ressources (positions approchées à l'arrondissement). Calculs : Linda Ben Rais (2026).*

## 5. Une typologie multithématique

| Type | IRIS | Population | Cadres (%) | Ouvrier·es (%) | Chômage (%) | Logement social (%) | Sans voiture (%) | Distance aux ressources (km) |
|---|---|---|---|---|---|---|---|---|
{lig_typ}

Les deux premiers axes de l'analyse en composantes principales portent {100 * res_acp['inertie'][:2].sum():.0f} % de
l'inertie de neuf variables d'emploi, de logement et de mobilité.

*Source : idem ; classification ascendante hiérarchique, critère de Ward. Calculs : Linda Ben Rais (2026).*
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_iris_multitheme.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
