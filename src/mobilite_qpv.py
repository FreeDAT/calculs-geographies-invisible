#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flux domicile-travail et zones de concentration de bas revenus.

1. Flux domicile-travail 2022 (Insee, base des flux de mobilité, fichier complet :
   tous les flux, y compris ceux de moins de 100 actif·ves) entre arrondissements :
   part des actif·ves travaillant dans leur arrondissement, dans un autre
   arrondissement et hors de Marseille, flux qui franchissent la ligne de rupture
   estimée au chapitre 6, destinations des actif·ves des 13e à 16e arrondissements,
   carte des principaux flux.
2. Zones de concentration de bas revenus reconstituées sur le carroyage de 200 m,
   selon la logique de délimitation des quartiers prioritaires (carreaux
   concentrant les bas revenus, agrégés en ensembles contigus d'au moins 1 000
   habitant·es). Ce ne sont PAS les périmètres réglementaires des QPV, fixés par
   décret et diffusés par l'ANCT : c'est une approximation méthodique, sur des
   données de 2010 et avec une variable différente du critère officiel, utile
   pour l'analyse en attendant le fichier officiel. Plusieurs seuils sont testés.

Usage : python src/mobilite_qpv.py
"""
import charte_figures as cf
import json
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle, Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW  # noqa: E402

EXT = RAW.parent / "externes"
from carroyage_marseille import laea  # noqa: E402

RUPTURE_KM = -1.61     # position de la ligne de rupture estimée au chapitre 6, relative au centre nord-sud


def zones(c, seuil, pop_min=1000):
    """Ensembles contigus de carreaux dont la part de ménages à bas revenus dépasse le seuil."""
    sel = c[c.part_basr >= seuil]
    pos = {(x, y): i for i, (x, y) in enumerate(zip(sel.X, sel.Y))}
    lab = -np.ones(len(sel), int)
    k = 0
    for (x, y), i in pos.items():
        if lab[i] >= 0:
            continue
        file = deque([(x, y)]); lab[i] = k
        while file:
            a, b = file.popleft()
            for da, db in ((2, 0), (-2, 0), (0, 2), (0, -2)):
                j = pos.get((a + da, b + db))
                if j is not None and lab[j] < 0:
                    lab[j] = k; file.append((a + da, b + db))
        k += 1
    sel = sel.assign(zone=lab)
    pop = sel.groupby("zone").ind_c.sum()
    gardees = pop[pop >= pop_min].index
    return sel[sel.zone.isin(gardees)]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"), dtype={"code_insee": str})
    c = c[c.men > 0].copy()
    c["part_basr"] = 100 * c.men_basr / c.men
    c["x"], c["y"] = c.X * 100 + 100, c.Y * 100 + 100
    y_rupture = (c.Y * 100 + 100).mean() + RUPTURE_KM * 1000   # centres des carreaux, comme les centres de gravité
    arr = c.groupby("code_insee").apply(lambda g: pd.Series({
        "x": np.average(g.x, weights=g.men), "y": np.average(g.y, weights=g.men)}), include_groups=False)
    arr["nord_de_la_ligne"] = arr.y > y_rupture

    # 1. Flux domicile-travail (base complète : la somme des flux d'un arrondissement égale ses actif·ves occupé·es)
    col = "NBFLUX_C22_ACTOCC15P"
    fl = pd.read_csv(EXT / "flux_domicile_travail_2022_4dep.csv", dtype={"CODGEO": str, "DCLT": str})
    res = fl[fl.CODGEO.str.startswith("132")].copy()
    actifs = res.groupby("CODGEO")[col].sum()
    tot = pd.read_csv(RAW / "mobpro_2022_total_marseille.csv", sep=";", dtype={"CODGEO": str})
    tot = tot[tot.CODGEO.str.startswith("132")].set_index("CODGEO")
    sur_place = res[res.CODGEO == res.DCLT].set_index("CODGEO")[col].reindex(actifs.index)
    # contrôles : totaux et actif·ves travaillant sur place identiques aux totaux publiés par arrondissement
    ecart_total = float((actifs - tot.C22_ACTOCC15P.reindex(actifs.index)).abs().max())
    ecart_place = float((sur_place - tot.C22_ACTOCC15P_ILT1.reindex(actifs.index)).abs().max())
    assert ecart_total < 0.01 and ecart_place < 0.01, (ecart_total, ecart_place)
    interne = res[res.DCLT.str.startswith("132")]
    externe = res[~res.DCLT.str.startswith("132")]
    autonomie = 100 * sur_place / actifs
    autre_arr = 100 * interne[interne.CODGEO != interne.DCLT].groupby("CODGEO")[col].sum().reindex(actifs.index) / actifs
    hors_marseille = 100 * externe.groupby("CODGEO")[col].sum().reindex(actifs.index).fillna(0) / actifs
    nord_codes = ["13213", "13214", "13215", "13216"]
    fn = res[res.CODGEO.isin(nord_codes)]
    act_nord = actifs.loc[nord_codes].sum()
    dest = {"même arrondissement": sur_place.loc[nord_codes].sum(),
            "autres arrondissements du nord (13e à 16e)": fn[(fn.CODGEO != fn.DCLT) & fn.DCLT.isin(nord_codes)][col].sum(),
            "arrondissements du centre et du sud (1er à 12e)": fn[fn.DCLT.str.startswith("132") & ~fn.DCLT.isin(nord_codes)][col].sum(),
            "hors de Marseille": fn[~fn.DCLT.str.startswith("132")][col].sum()}
    assert abs(sum(dest.values()) - act_nord) < 0.01
    dest = {k: 100 * v / act_nord for k, v in dest.items()}
    inter = interne[interne.CODGEO != interne.DCLT].copy()
    inter["franchit"] = inter.CODGEO.map(arr.nord_de_la_ligne) != inter.DCLT.map(arr.nord_de_la_ligne)
    part_franchit = 100 * inter.loc[inter.franchit, col].sum() / inter[col].sum()
    part_franchit_actifs = 100 * inter.loc[inter.franchit, col].sum() / actifs.sum()
    part_inter_actifs = 100 * inter[col].sum() / actifs.sum()
    mob = pd.DataFrame({"actifs_occupes": actifs, "sur_place_pct": autonomie, "autre_arrondissement_pct": autre_arr,
                        "hors_marseille_pct": hors_marseille, "nord_de_la_ligne": arr.nord_de_la_ligne.reindex(actifs.index)})
    mob.to_csv(OUT / "mobilite_arrondissements.csv", encoding="utf-8")
    synth_flux = {"actifs_occupes_marseille": float(actifs.sum()), "paires_entre_arrondissements": int(len(inter)),
                  "flux_minimal_entre_arrondissements": float(inter[col].min()),
                  "part_sur_place": float(100 * sur_place.sum() / actifs.sum()), "part_autre_arrondissement": float(part_inter_actifs),
                  "part_hors_marseille": float(100 * externe[col].sum() / actifs.sum()),
                  "part_flux_entre_arrondissements_franchissant": float(part_franchit),
                  "part_actifs_franchissant": float(part_franchit_actifs),
                  "arrondissements_au_nord_de_la_ligne": sorted(int(c[-2:]) for c in arr.index[arr.nord_de_la_ligne]),
                  "destinations_13e_16e": {k: float(v) for k, v in dest.items()},
                  "ecart_max_totaux_publies": ecart_total, "ecart_max_sur_place_publies": ecart_place}

    # 2. Zones de concentration de bas revenus
    sens = []
    for s in (35, 40, 45, 50):
        z = zones(c, s)
        sens.append({"seuil": s, "zones": z.zone.nunique(), "carreaux": len(z), "population": float(z.ind_c.sum()),
                     "part_bas_revenus_captee": 100 * z.men_basr.sum() / c.men_basr.sum(),
                     "part_population": 100 * z.ind_c.sum() / c.ind_c.sum()})
    sens = pd.DataFrame(sens)
    z = zones(c, 40)
    z[["X", "Y", "code_insee", "zone", "part_basr", "ind_c"]].to_csv(OUT / "zones_concentration_bas_revenus.csv",
                                                                     index=False, encoding="utf-8")
    inv = pd.read_csv(OUT / "inventaire_lieux_ressources.csv", dtype=str)
    pts = arr.loc[inv.code_insee.unique(), ["x", "y"]].to_numpy(float)
    dz = np.sqrt(((z[["x", "y"]].to_numpy(float)[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(1) / 1000
    d_zones = np.average(dz, weights=z.men.to_numpy(float))

    # Cartographie
    geo = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    contours = []
    for feat in geo["features"]:
        gs = [feat["geometry"]["coordinates"]] if feat["geometry"]["type"] == "Polygon" else feat["geometry"]["coordinates"]
        contours += [np.array([laea(lo, la) for lo, la in poly[0]]) for poly in gs]
    tous = np.vstack(contours)
    fig, axes = cf.figure(1, 2, hauteur=4.5)
    ax = axes[0]
    for ring in contours:
        ax.add_patch(MplPolygon(ring, closed=True, facecolor="#f4f1ec", edgecolor="#555555", linewidth=0.8, zorder=1))
    gros = inter[inter[col] >= 500].sort_values(col)
    for _, r in gros.iterrows():
        (x0, y0), (x1, y1) = arr.loc[r.CODGEO, ["x", "y"]], arr.loc[r.DCLT, ["x", "y"]]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6 + r[col] / 700, alpha=0.75,
                                    color="#b2182b" if r.franchit else "#2166ac", shrinkA=6, shrinkB=6,
                                    connectionstyle="arc3,rad=0.12"))
    for code, r in arr.iterrows():
        a = autonomie.get(code, np.nan)
        ax.scatter(r.x, r.y, s=8 * a if a == a else 10, color="#fdae61", edgecolor="black", linewidth=0.6, zorder=4)
        ax.text(r.x, r.y, f"{int(code[-2:])}", ha="center", va="center", fontsize=7, fontweight="bold", zorder=5,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])
    ax.axhline(y_rupture, color="#111111", lw=1.4, ls="--", zorder=2)
    ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600); ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Flux domicile-travail entre arrondissements, 2022", fontsize=12, fontweight="bold", loc="left", pad=22)
    ax.text(0, 1.012, "flux d'au moins 500 actif·ves ; rouge : franchit la ligne de rupture ; cercles : part travaillant sur place",
            transform=ax.transAxes, fontsize=8.5, color="#444444", va="bottom")
    ax.legend(handles=[Patch(facecolor="#b2182b", label="flux qui franchit la ligne"),
                       Patch(facecolor="#2166ac", label="flux du même côté")], loc="lower right", fontsize=8)
    ax2 = axes[1]
    for ring in contours:
        ax2.add_patch(MplPolygon(ring, closed=True, facecolor="#f4f1ec", edgecolor="#555555", linewidth=0.8, zorder=1))
    ax2.add_collection(PatchCollection([Rectangle((x - 100, y - 100), 200, 200) for x, y in zip(z.x, z.y)],
                                       facecolors="#a50f15", edgecolors="none", alpha=0.85, zorder=2))
    ax2.scatter(pts[:, 0], pts[:, 1], marker="*", s=240, color="#ffff33", edgecolor="black", zorder=5)
    ax2.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600); ax2.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
    ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title("Zones de concentration de bas revenus reconstituées", fontsize=12, fontweight="bold", loc="left", pad=22)
    ax2.text(0, 1.012, "approximation méthodique, non les périmètres réglementaires des QPV ; seuil de 40 %, ensembles d'au moins 1 000 hab.",
             transform=ax2.transAxes, fontsize=8.5, color="#444444", va="bottom")
    ax2.legend(handles=[Patch(facecolor="#a50f15", label="zone reconstituée (carreaux de 200 m)"),
                        plt.Line2D([], [], marker="*", color="w", markerfacecolor="#ffff33", markeredgecolor="black",
                                   markersize=13, label="arrondissement doté de lieux LGBTQIA+")], loc="lower right", fontsize=8)
    fig.suptitle("Marseille : mobilité domicile-travail et zones de concentration de bas revenus", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, "Sources : Insee, flux de mobilité domicile-lieu de travail 2022 ; Insee, carroyage 200 m (2010) ; "
                         "Office de tourisme 2026 ; IGN. Calculs et cartographie : Linda Ben Rais (2026).", fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=20)
    fig.savefig(FIG / "mobilite_zones.png", dpi=300)
    plt.close(fig)

    fr = lambda v, k=0: f"{v:,.{k}f}".replace(",", " ").replace(".", ",")
    lig_aut = "\n".join(f"| {int(k[-2:])} | {fr(actifs[k])} | {fr(autonomie[k])} | {fr(autre_arr[k])} | {fr(hors_marseille[k])} |" for k in actifs.index)
    lig_dest = "\n".join(f"| {k} | {fr(v, 1)} |" for k, v in dest.items())
    lig_sens = "\n".join(f"| {int(r.seuil)} % | {int(r.zones)} | {fr(r.population)} | {fr(r.part_population, 1)} | {fr(r.part_bas_revenus_captee, 1)} |"
                         for _, r in sens.iterrows())
    rapport = f"""# Mobilité domicile-travail et zones de concentration de bas revenus

## 1. Les flux domicile-travail

La base des flux de mobilité du recensement de 2022 (fichier complet) donne, pour chaque arrondissement de résidence, le
nombre d'actif·ves occupé·es selon la commune ou l'arrondissement de travail. Les arrondissements de Marseille y sont
traités comme des communes : la somme des flux d'un arrondissement égale son nombre d'actif·ves occupé·es (écart maximal
{fr(ecart_total, 3)}), et le flux interne égale le nombre d'actif·ves travaillant dans leur arrondissement de résidence
(écart maximal {fr(ecart_place, 3)}). Les {len(inter)} flux entre arrondissements distincts sont tous renseignés (le plus
petit compte {fr(inter[col].min())} actif·ves).

| Arrondissement | Actif·ves occupé·es | Travaillent dans leur arrondissement (%) | Travaillent dans un autre arrondissement (%) | Travaillent hors de Marseille (%) |
|---|---|---|---|---|
{lig_aut}
| Marseille | {fr(actifs.sum())} | {fr(100 * sur_place.sum() / actifs.sum())} | {fr(part_inter_actifs)} | {fr(100 * externe[col].sum() / actifs.sum())} |

*Source : Insee, recensement de 2022, base des flux de mobilité domicile-lieu de travail ; calculs : Linda Ben Rais (2026).*

Où travaillent les actif·ves des 13e à 16e arrondissements :

| Destination | Part des actif·ves occupé·es (%) |
|---|---|
{lig_dest}

*Source : idem.*

Parmi les flux entre arrondissements différents, {fr(part_franchit)} % franchissent la ligne de rupture estimée au
chapitre 6, soit {fr(part_franchit_actifs)} % de l'ensemble des actif·ves occupé·es résidant à Marseille
({fr(part_inter_actifs)} % travaillent dans un autre arrondissement que le leur). Arrondissements dont le centre de gravité
résidentiel est au nord de la ligne : {", ".join(str(a) for a in synth_flux["arrondissements_au_nord_de_la_ligne"])}.

## 2. Zones de concentration de bas revenus : une reconstitution méthodique

Les contours réglementaires des quartiers prioritaires, fixés par décret et diffusés par l'Agence nationale de la
cohésion des territoires, n'ont pas pu être récupérés ici. Faute de mieux, on reconstitue des zones de concentration
selon la logique qui a présidé à leur délimitation en 2014, à savoir le regroupement de carreaux de 200 mètres
concentrant les bas revenus en ensembles d'au moins 1 000 habitant·es (décret n° 2014-767 du 3 juillet 2014). Deux
différences interdisent de confondre ces zones avec les QPV : la variable disponible est la part de ménages à bas
revenus de 2010, et non le revenu médian de référence qu'utilise le critère officiel, et les périmètres réglementaires
ont été redessinés en 2024 par les préfectures, avec concertation locale.

| Seuil de ménages à bas revenus | Zones | Population | Part de la population (%) | Part des ménages à bas revenus captée (%) |
|---|---|---|---|---|
{lig_sens}

*Source : Insee, carroyage 200 m (2010) ; calculs : Linda Ben Rais (2026).*

Au seuil de 40 %, retenu pour la carte, les ménages de ces zones se trouvent en moyenne à {fr(d_zones, 1)} km du centre de
gravité résidentiel de l'arrondissement doté de lieux LGBTQIA+ le plus proche. La sensibilité au seuil est forte : une
géographie prioritaire dépend du seuil retenu autant que de la répartition des revenus.
"""
    sens.to_csv(OUT / "zones_concentration_sensibilite.csv", index=False, encoding="utf-8")
    synth_flux["distance_zones_lieux_km"] = float(d_zones)
    (OUT / "mobilite_zones_synthese.json").write_text(json.dumps(synth_flux, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "rapport_mobilite_zones.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
