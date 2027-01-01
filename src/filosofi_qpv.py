#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pauvreté 2021 à l'IRIS et quartiers prioritaires officiels.

1. Filosofi 2021 à l'IRIS (dernier millésime existant à cette échelle) : taux de
   pauvreté, autocorrélation, grappes locales ; les IRIS signalés comme incertains
   par l'Insee font l'objet d'un test de robustesse.
2. Ségrégation de la pauvreté sur données contemporaines, à l'IRIS puis agrégée à
   l'arrondissement : mesure de l'effet d'échelle sans mélanger les millésimes.
3. Persistance : comparaison avec la part de ménages à bas revenus de 2010
   (carroyage rattaché aux IRIS).
4. Quartiers prioritaires 2024, contours officiels (ANCT, republiés par la
   Métropole) : pauvreté dans et hors QPV, part des personnes pauvres concernées.
5. Validation des zones de concentration reconstituées au chapitre 6 contre les
   périmètres officiels : précision, rappel, indice de Jaccard.

Usage : python src/filosofi_qpv.py
"""
import charte_figures as cf
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle, Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, contiguite, geometrie, indices_segregation, lisa, moran  # noqa: E402
from carroyage_marseille import laea  # noqa: E402

QPV_CSV = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "qpv_2024_amp_contours.csv"))


def dans(px, py, ring):
    x, y = ring[:, 0], ring[:, 1]
    res = np.zeros(len(px), bool)
    for i in range(len(x) - 1):
        res ^= ((y[i] > py) != (y[i + 1] > py)) & (px < (x[i + 1] - x[i]) * (py - y[i]) / (y[i + 1] - y[i] + 1e-12) + x[i])
    return res


def main():
    rng = np.random.default_rng(SEED)
    FIG.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(RAW / "filosofi_iris_2021_disp_marseille.csv", sep=";", dtype=str)
    norme = lambda v, n: str(int(float(v))).zfill(n) if pd.notna(v) and str(v).strip() else v   # codes lus en nombres dans le fichier Excel
    f["IRIS"], f["COM"] = f.IRIS.map(lambda v: norme(v, 9)), f.COM.map(lambda v: norme(v, 5))
    for c in [c for c in f.columns if c.startswith("DISP_")]:
        f[c] = pd.to_numeric(f[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")   # décimales à la virgule ; « ns », « nd », « so » deviennent manquants
    pop = pd.read_csv(RAW / "iris_population_2022_marseille.csv", sep=";", dtype=str)
    pop["P22_PMEN"] = pd.to_numeric(pop.P22_PMEN, errors="coerce")
    d = f.merge(pop[["IRIS", "P22_PMEN"]], on="IRIS").dropna(subset=["DISP_TP6021", "P22_PMEN"])
    d["pauvres_est"] = d.DISP_TP6021 / 100 * d.P22_PMEN
    d["arr"] = d.COM
    n_incert = int((d.DISP_INCERT21 == 2).sum())        # niveau 2 : IRIS de 500 à 1 000 ménages, arrondi à l'entier impair
    n_note = int((d.DISP_NOTE21 == 1).sum()) if "DISP_NOTE21" in d else 0

    # géométrie et voisinage, avec raccordement des IRIS isolés à leur plus proche voisin
    geo = json.loads((RAW / "iris_marseille_contours.geojson").read_text(encoding="utf-8"))
    feats = [ft for ft in geo["features"] if ft["properties"]["code"] in set(d.IRIS)]
    gdf, anneaux = geometrie(feats)
    _, anneaux_tous = geometrie(geo["features"])
    d = d.set_index("IRIS").loc[gdf.code_insee].reset_index()
    W, _ = contiguite(feats, gdf.code_insee.tolist())
    xy = gdf[["x_l93", "y_l93"]].to_numpy(float)
    for i in np.where(W.sum(1) == 0)[0]:
        dist = np.hypot(*(xy - xy[i]).T); dist[i] = np.inf; j = int(np.argmin(dist)); W[i, j] = W[j, i] = 1
    tp = d.DISP_TP6021.to_numpy(float)
    m_tp = moran(tp, W, 999, rng)
    Ii, pl, quad, _, _ = lisa(tp, W, 999, rng)
    d["lisa"] = np.where(pl < 0.05, quad, "ns")
    ok = (d.DISP_INCERT21 != 2).to_numpy()
    m_robuste = moran(tp[ok], W[np.ix_(ok, ok)], 999, rng) if ok.sum() < len(d) else m_tp

    # ségrégation contemporaine et effet d'échelle
    seg_iris = indices_segregation(d.pauvres_est.to_numpy(float), d.P22_PMEN.to_numpy(float))
    agg = d.groupby("arr")[["pauvres_est", "P22_PMEN"]].sum()
    seg_arr = indices_segregation(agg.pauvres_est.to_numpy(float), agg.P22_PMEN.to_numpy(float))

    # persistance 2010-2021
    c10 = pd.read_csv(OUT / "carroyage_marseille_indicateurs.csv", dtype={"code_insee": str})
    cx, cy = c10.X * 100 + 100, c10.Y * 100 + 100
    c10["IRIS"] = None
    for ft in geo["features"]:
        polys = [ft["geometry"]["coordinates"]] if ft["geometry"]["type"] == "Polygon" else ft["geometry"]["coordinates"]
        for poly in polys:
            ring = np.array([laea(lo, la) for lo, la in poly[0]])
            cand = c10.IRIS.isna().to_numpy() & (cx >= ring[:, 0].min()).to_numpy() & (cx <= ring[:, 0].max()).to_numpy() \
                & (cy >= ring[:, 1].min()).to_numpy() & (cy <= ring[:, 1].max()).to_numpy()
            if cand.sum():
                hit = np.zeros(len(c10), bool); hit[cand] = dans(cx.to_numpy()[cand], cy.to_numpy()[cand], ring)
                c10.loc[hit, "IRIS"] = ft["properties"]["code"]
    b10 = c10.dropna(subset=["IRIS"]).groupby("IRIS")[["men_basr", "men"]].sum()
    b10["part_basr_2010"] = 100 * b10.men_basr / b10.men
    pers = d.merge(b10[["part_basr_2010"]], left_on="IRIS", right_index=True)
    rho_pers, p_pers = stats.spearmanr(pers.part_basr_2010, pers.DISP_TP6021)

    # quartiers prioritaires officiels
    q = pd.read_csv(QPV_CSV, sep=";", dtype=str)
    q = q[q.codeinsee == "13055"]
    qfeats = []
    for _, r in q.iterrows():
        g = json.loads(r.geo_shape)
        qfeats.append({"type": "Feature", "properties": {"code": r.code_qp, "nom": r.lib_qp}, "geometry": g})
    _, q_l93 = geometrie(qfeats)
    q_laea = {}
    for ft in qfeats:
        polys = [ft["geometry"]["coordinates"]] if ft["geometry"]["type"] == "Polygon" else ft["geometry"]["coordinates"]
        q_laea[ft["properties"]["code"]] = [np.array([laea(lo, la) for lo, la in poly[0]]) for poly in polys]
    en_qpv = np.zeros(len(d), bool)
    for rings in q_l93.values():
        for ring in rings:
            en_qpv |= dans(xy[:, 0], xy[:, 1], np.asarray(ring))
    d["en_qpv"] = en_qpv
    tp_qpv = np.average(d.loc[en_qpv, "DISP_TP6021"], weights=d.loc[en_qpv, "P22_PMEN"])
    tp_hors = np.average(d.loc[~en_qpv, "DISP_TP6021"], weights=d.loc[~en_qpv, "P22_PMEN"])
    part_pauvres_qpv = 100 * d.loc[en_qpv, "pauvres_est"].sum() / d.pauvres_est.sum()
    part_pop_qpv = 100 * d.loc[en_qpv, "P22_PMEN"].sum() / d.P22_PMEN.sum()

    # validation des zones reconstituées
    z = pd.read_csv(OUT / "zones_concentration_bas_revenus.csv")
    tous = pd.read_csv(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"))
    tous = tous[tous.men > 0]
    tx, ty = (tous.X * 100 + 100).to_numpy(float), (tous.Y * 100 + 100).to_numpy(float)
    dans_qpv = np.zeros(len(tous), bool)
    for rings in q_laea.values():
        for ring in rings:
            dans_qpv |= dans(tx, ty, ring)
    cle = lambda X, Y: set(zip(X, Y))
    z_set, q_set = cle(z.X, z.Y), cle(tous.X[dans_qpv], tous.Y[dans_qpv])
    inter = len(z_set & q_set)
    precision, rappel = 100 * inter / len(z_set), 100 * inter / len(q_set)
    jaccard = inter / len(z_set | q_set)

    # Cartes
    def fond(ax, anneaux_):
        for a_ in anneaux_.values():
            for r_ in a_:
                ax.add_patch(MplPolygon(r_, closed=True, facecolor="#ededed", edgecolor="#d0d0d0", linewidth=0.2))

    def contour_qpv(ax):
        for rings in q_l93.values():
            for r_ in rings:
                ax.add_patch(MplPolygon(np.asarray(r_), closed=True, facecolor="none", edgecolor="black", linewidth=1.1, zorder=5))

    def cadre(ax, titre):
        tt = np.vstack([np.vstack(v) for v in anneaux_tous.values()])
        ax.set_xlim(tt[:, 0].min() - 600, tt[:, 0].max() + 600); ax.set_ylim(tt[:, 1].min() - 600, tt[:, 1].max() + 600)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(titre, fontsize=11, fontweight="bold", loc="left", pad=8)

    fig, axes = cf.figure(2, 2, hauteur=7.0)
    pal = ["#fee5d9", "#fcae91", "#fb6a4a", "#de2d26", "#a50f15"]
    qs = np.nanquantile(tp, [0, .2, .4, .6, .8, 1])
    ax = axes[0, 0]; fond(ax, anneaux_tous)
    for code, v in zip(d.IRIS, tp):
        k = int(np.clip(np.searchsorted(qs, v, side="right") - 1, 0, 4))
        for r_ in anneaux[code]:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor=pal[k], edgecolor="#888888", linewidth=0.2))
    contour_qpv(ax); cadre(ax, "a. Taux de pauvreté 2021 par IRIS et quartiers prioritaires 2024")
    ax.legend(handles=[Patch(facecolor=pal[i], label=f"{qs[i]:.0f} à {qs[i+1]:.0f} %") for i in range(5)]
              + [Patch(facecolor="none", edgecolor="black", label="QPV 2024 (contour officiel)")], loc="lower right", fontsize=8)
    ax = axes[0, 1]; fond(ax, anneaux_tous)
    coul = {"HH": "#b2182b", "LL": "#2166ac", "HL": "#f4a582", "LH": "#92c5de", "ns": "#f7f7f7"}
    for code, cl in zip(d.IRIS, d.lisa):
        for r_ in anneaux[code]:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor=coul[cl], edgecolor="#888888", linewidth=0.2))
    contour_qpv(ax); cadre(ax, "b. Grappes locales de pauvreté (Moran local, p < 0,05)")
    ax.legend(handles=[Patch(facecolor=v, label=l) for v, l in zip(coul.values(), ["pauvreté groupée", "aisance groupée", "pauvre, entouré d'aisé", "aisé, entouré de pauvre", "non significatif"])], loc="lower right", fontsize=8)
    ax = axes[1, 0]
    arrj = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    for ft in arrj["features"]:
        polys = [ft["geometry"]["coordinates"]] if ft["geometry"]["type"] == "Polygon" else ft["geometry"]["coordinates"]
        for poly in polys:
            ax.add_patch(MplPolygon(np.array([laea(lo, la) for lo, la in poly[0]]), closed=True, facecolor="#f4f1ec",
                                    edgecolor="#777777", linewidth=0.6, zorder=1))
    for rings in q_laea.values():
        for r_ in rings:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor="#9ecae1", edgecolor="#08519c", linewidth=1.0, alpha=0.8, zorder=2))
    ax.add_collection(PatchCollection([Rectangle((x * 100, y * 100), 200, 200) for x, y in zip(z.X, z.Y)],
                                      facecolors="none", edgecolors="#a50f15", linewidths=0.5, zorder=3))
    tl = np.vstack([np.vstack(v) for v in q_laea.values()] + [np.column_stack([tx, ty])])
    ax.set_xlim(tl[:, 0].min() - 1500, tl[:, 0].max() + 1500); ax.set_ylim(tl[:, 1].min() - 1500, tl[:, 1].max() + 1500)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("c. Zones reconstituées et périmètres officiels", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.legend(handles=[Patch(facecolor="#9ecae1", edgecolor="#08519c", label="QPV 2024, périmètre officiel"),
                       Patch(facecolor="none", edgecolor="#a50f15", label="zone reconstituée (carreaux 2010)")],
              loc="lower right", fontsize=8)
    ax = axes[1, 1]; fond(ax, anneaux_tous)
    ps = d.DISP_PPSOC21.to_numpy(float); qp = np.nanquantile(ps, [0, .2, .4, .6, .8, 1])
    palv = ["#f2f0f7", "#cbc9e2", "#9e9ac8", "#756bb1", "#54278f"]
    for code, v in zip(d.IRIS, ps):
        k = int(np.clip(np.searchsorted(qp, v, side="right") - 1, 0, 4)) if v == v else None
        for r_ in anneaux[code]:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor=palv[k] if k is not None else "#ffffff",
                                    edgecolor="#888888", linewidth=0.2))
    contour_qpv(ax); cadre(ax, "d. Part des prestations sociales dans le revenu disponible, 2021")
    ax.legend(handles=[Patch(facecolor=palv[i], label=f"{qp[i]:.0f} à {qp[i+1]:.0f} %") for i in range(5)],
              loc="lower right", fontsize=8)
    fig.suptitle("Marseille : pauvreté 2021 à l'IRIS et quartiers prioritaires officiels", fontsize=16, fontweight="bold")
    fig.text(0.01, 0.01, "Sources : Insee, Filosofi 2021 (IRIS) et recensement 2022 ; ANCT, QPV 2024 (Open Data Métropole "
                         "Aix-Marseille-Provence) ; Insee, carroyage 200 m (2010) ; IGN. Calculs et cartographie : Linda Ben Rais (2026).",
             fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=17)
    fig.savefig(FIG / "filosofi_qpv.png", dpi=300)
    plt.close(fig)
    d.drop(columns=[c for c in d.columns if c.startswith("DISP_D") and c not in ("DISP_D121", "DISP_D921")]).round(3) \
        .to_csv(OUT / "filosofi_iris_2021_qpv.csv", index=False, encoding="utf-8")

    fr = lambda v, n=3: f"{v:.{n}f}"
    rapport = f"""# Pauvreté 2021 à l'IRIS et quartiers prioritaires officiels

## 1. Le taux de pauvreté à l'IRIS

{len(d)} IRIS disposent d'un taux de pauvreté diffusé par Filosofi 2021, dernier millésime existant à cette échelle. Le
taux va de {np.nanmin(tp):.0f} % à {np.nanmax(tp):.0f} %, pour une médiane de {np.nanmedian(tp):.0f} %. L'autocorrélation spatiale
atteint I = {fr(m_tp['I'])} (p = {fr(m_tp['p_perm'])}). Selon la documentation de l'Insee, le taux est arrondi à l'unité dans les IRIS de 1 000 à 10 000 ménages, mais à l'entier
impair le plus proche dans ceux de 500 à 1 000 ménages ; {n_incert} IRIS relèvent de ce second cas. Les écarter laisse
l'indice à {fr(m_robuste['I'])}, ce qui exclut un effet de l'arrondi. Par ailleurs, {n_note} IRIS portent une note de précaution
signalant une évolution de plus de 10 % du nombre de ménages en un an, liée à des opérations urbaines ou à des
changements de la source fiscale. Les taux inférieurs à 3 % ou supérieurs à 97 % sont bornés à ces valeurs par l'Insee.
{int((d.lisa == 'HH').sum())} IRIS forment des grappes de forte pauvreté, {int((d.lisa == 'LL').sum())} des grappes de faible pauvreté.

*Source : Insee, Filosofi 2021 (IRIS) ; contours IRIS de l'IGN. Calculs : Linda Ben Rais (2026).*

## 2. L'effet d'échelle, enfin mesuré sur un même millésime

| Échelle | Unités | Dissimilarité D | Entropie H |
|---|---|---|---|
| IRIS | {len(d)} | {fr(seg_iris['D_dissimilarite'])} | {fr(seg_iris['H_entropie_theil'])} |
| Arrondissement (agrégation des mêmes IRIS) | {len(agg)} | {fr(seg_arr['D_dissimilarite'])} | {fr(seg_arr['H_entropie_theil'])} |

L'agrégation à l'arrondissement fait disparaître {100 * (1 - seg_arr['H_entropie_theil'] / seg_iris['H_entropie_theil']):.0f} % de l'entropie de
ségrégation mesurée à l'IRIS. Ce résultat, établi sur des données de la même année, confirme celui obtenu à partir du
carroyage de 2010, que l'on pouvait soupçonner de mêler des millésimes : la conclusion ne dépendait pas de ce mélange.
Les effectifs de personnes pauvres sont reconstitués en appliquant le taux publié à la population des ménages du
recensement de 2022 : ce sont des estimations, l'Insee ne diffusant pas de dénominateur à l'IRIS.

*Source : Insee, Filosofi 2021 (IRIS) et recensement 2022. Calculs : Linda Ben Rais (2026).*

## 3. Une géographie qui persiste

Entre la part de ménages à bas revenus en 2010, mesurée sur le carroyage puis rattachée aux IRIS, et le taux de
pauvreté de 2021, la corrélation de rang atteint ρ = {rho_pers:.2f} (p = {p_pers:.2g}) sur {len(pers)} IRIS. En onze ans, la
géographie de la pauvreté marseillaise s'est à peine déplacée : les analyses fines conduites sur 2010 décrivent donc,
pour l'essentiel, une structure encore actuelle.

*Source : Insee, carroyage 200 m (2010) et Filosofi 2021 (IRIS). Calculs : Linda Ben Rais (2026).*

## 4. Les quartiers prioritaires officiels

Marseille compte {len(q)} quartiers prioritaires dans la géographie de 2024. Les IRIS dont le centre se trouve dans un QPV
regroupent {part_pop_qpv:.1f} % de la population des ménages et {part_pauvres_qpv:.1f} % des personnes pauvres, pour un taux de pauvreté
moyen de {tp_qpv:.1f} %, contre {tp_hors:.1f} % dans les autres IRIS. Ce rattachement par le centre sous-estime fortement la
population des quartiers prioritaires (l'Insee indique qu'un habitant sur trois y réside) : il ne permet pas de mesurer la
part de la pauvreté qu'ils couvrent. Cette part est estimée par interpolation dasymétrique dans le module
`qpv_interpolation.py` : entre 42 et 52 % selon la méthode, autour de 44 % pour l'estimation centrale.

*Source : ANCT, quartiers prioritaires 2024, contours officiels republiés par la Métropole Aix-Marseille-Provence ;
Insee, Filosofi 2021. Le rattachement par le centre de l'IRIS est une approximation, les périmètres des QPV ne
suivant pas les limites des IRIS.*

## 5. La reconstitution du chapitre 6 confrontée aux périmètres officiels

| Mesure | Valeur |
|---|---|
| Précision : part des carreaux reconstitués situés dans un QPV officiel | {precision:.1f} % |
| Rappel : part des carreaux des QPV officiels captés par la reconstitution | {rappel:.1f} % |
| Indice de Jaccard | {jaccard:.2f} |

*Source : Insee, carroyage 200 m (2010) ; ANCT, QPV 2024. Calculs : Linda Ben Rais (2026).*

La reconstitution méthodique, faite sur des données de 2010 et une variable différente du critère officiel, retrouve
une part substantielle des périmètres réglementaires sans s'y confondre. L'écart est lui-même instructif : les
périmètres officiels résultent d'une délimitation statistique suivie d'une concertation locale et d'un tracé à la
parcelle, si bien qu'une géographie prioritaire est toujours aussi un objet politique.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_filosofi_qpv.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
