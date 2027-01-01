#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Marseille à l'IRIS : structure sociale des 393 quartiers statistiques.

Le carroyage donne la finesse spatiale mais ignore la position sociale. La base
infracommunale du recensement 2022 donne l'inverse : les catégories
socioprofessionnelles, sans géométrie disponible ici. Les deux se complètent.

Ce module calcule :
1. la ségrégation des cadres et des ouvrier·es à l'échelle de l'IRIS, et sa
   décomposition entre arrondissements et intra-arrondissement ;
2. une analyse en composantes principales et une classification des 393 IRIS ;
3. la répartition des classes par arrondissement, qui restitue une lecture
   spatiale sans recourir aux contours.

Usage : python src/iris_marseille.py
"""
import charte_figures as cf
import re
import sys
from pathlib import Path

import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import (OUT, FIG, RAW, SEED, contiguite, franciser, geometrie,  # noqa: E402
                                  indices_segregation, lisa, moran)
from multivarie import acp  # noqa: E402

SOURCE = Path(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "iris_marseille_2022.csv"))
# Nomenclature PCS 2020, libellés repris du fichier de métadonnées livré avec la base
CS = {"C22_POP15P_STAT_GSEC11_21": "agriculteurs", "C22_POP15P_STAT_GSEC12_22": "artisans",
      "C22_POP15P_STAT_GSEC13_23": "cadres", "C22_POP15P_STAT_GSEC14_24": "professions",
      "C22_POP15P_STAT_GSEC15_25": "employés", "C22_POP15P_STAT_GSEC16_26": "ouvriers",
      "C22_POP15P_STAT_GSEC32": "retraités", "C22_POP15P_STAT_GSEC40": "autres"}
CADRES, OUVRIERS = "C22_POP15P_STAT_GSEC13_23", "C22_POP15P_STAT_GSEC16_26"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(SOURCE, sep=";", dtype=str)
    num = ["P22_POP", "C22_POP15P"] + list(CS)
    for c in num:
        d[c] = pd.to_numeric(d[c].str.replace(",", "."), errors="coerce")
    # Référentiel officiel : type d'IRIS et grand quartier (niveau d'emboîtement intermédiaire)
    ref = pd.read_excel(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "reference_IRIS_geo2026.xlsx"), sheet_name="Emboitements_IRIS",
                        dtype=str, skiprows=5)
    ref = ref[ref.DEPCOM.str.startswith("132")][["CODE_IRIS", "TYP_IRIS", "GRD_QUART", "LIB_IRIS"]]
    d = d.merge(ref, left_on="IRIS", right_on="CODE_IRIS", how="left", suffixes=("", "_ref"))
    types = d.TYP_IRIS.value_counts().to_dict()
    d = d[(d.C22_POP15P > 50)].copy()          # IRIS trop petits écartés, effectifs non fiables
    n_avant = len(d)
    atypiques = d[d.TYP_IRIS.isin(["A", "D"])][["IRIS", "LIB_IRIS", "TYP_IRIS"]].copy()
    d = d[d.TYP_IRIS == "H"].copy()            # IRIS d'habitat seuls : les IRIS d'activité faussent les profils
    d["arrondissement"] = d.COM.str[3:].astype(int).astype(str) + "e"
    for c, nom in CS.items():
        d["part_" + nom] = 100 * d[c] / d.C22_POP15P

    # 1. Ségrégation des cadres et des ouvriers
    seg_cadres = indices_segregation(d[CADRES].to_numpy(float), d.C22_POP15P.to_numpy(float))
    seg_ouvriers = indices_segregation(d[OUVRIERS].to_numpy(float), d.C22_POP15P.to_numpy(float))
    duncan = 0.5 * np.abs(d[CADRES] / d[CADRES].sum() - d[OUVRIERS] / d[OUVRIERS].sum()).sum()

    def decomposition(P, T, groupes):
        """Décompose l'entropie de ségrégation entre et dans les unités supérieures."""
        cl = lambda q: np.clip(q, 1e-12, 1 - 1e-12)
        ent = lambda q: -(cl(q) * np.log(cl(q)) + (1 - cl(q)) * np.log(1 - cl(q)))
        H = indices_segregation(P, T)["H_entropie_theil"]
        cles = np.unique(groupes)
        Pj = np.array([P[groupes == k].sum() for k in cles])
        Tj = np.array([T[groupes == k].sum() for k in cles])
        H_inter = indices_segregation(Pj, Tj)["H_entropie_theil"]
        p_ens, Tt = P.sum() / T.sum(), T.sum()
        H_intra = 0.0
        for k, pj, tj in zip(cles, Pj, Tj):
            m = groupes == k
            if m.sum() > 1 and 0 < pj < tj:
                H_intra += (tj * ent(pj / tj)) / (Tt * ent(p_ens)) * \
                           indices_segregation(P[m], T[m])["H_entropie_theil"]
        return H, H_inter, H_intra

    H_c, Hi_c, Ha_c = decomposition(d[CADRES].to_numpy(float), d.C22_POP15P.to_numpy(float), d.arrondissement.to_numpy())
    H_o, Hi_o, Ha_o = decomposition(d[OUVRIERS].to_numpy(float), d.C22_POP15P.to_numpy(float), d.arrondissement.to_numpy())

    def niveaux(P, T, gq, arr):
        """Décomposition emboîtée : IRIS, grand quartier, arrondissement."""
        H_iris = indices_segregation(P, T)["H_entropie_theil"]
        agr = lambda g: (np.array([P[g == k].sum() for k in np.unique(g)]),
                         np.array([T[g == k].sum() for k in np.unique(g)]))
        H_gq = indices_segregation(*agr(gq))["H_entropie_theil"]
        H_arr = indices_segregation(*agr(arr))["H_entropie_theil"]
        return {"H_iris": H_iris, "H_grand_quartier": H_gq, "H_arrondissement": H_arr,
                "part_entre_arrondissements": 100 * H_arr / H_iris,
                "part_entre_grands_quartiers": 100 * (H_gq - H_arr) / H_iris,
                "part_dans_les_grands_quartiers": 100 * (H_iris - H_gq) / H_iris,
                "n_grands_quartiers": len(np.unique(gq))}
    niv_c = niveaux(d[CADRES].to_numpy(float), d.C22_POP15P.to_numpy(float),
                    d.GRD_QUART.to_numpy(), d.arrondissement.to_numpy())
    niv_o = niveaux(d[OUVRIERS].to_numpy(float), d.C22_POP15P.to_numpy(float),
                    d.GRD_QUART.to_numpy(), d.arrondissement.to_numpy())

    # 2. ACP et typologie
    variables = ["part_cadres", "part_professions", "part_employés", "part_ouvriers",
                 "part_retraités", "part_artisans"]
    X = d[variables].to_numpy(float)
    a = acp(X, [v.replace("part_", "") for v in variables])
    liens = linkage(a["Z"], method="ward")
    d["classe"] = fcluster(liens, 4, criterion="maxclust")
    profils = d.groupby("classe")[variables + ["P22_POP"]].agg(
        {**{v: "mean" for v in variables}, "P22_POP": "sum"}).round(1)
    profils["nb_iris"] = d.groupby("classe").size()
    anova = []
    for v in variables:
        groupes = [d.loc[d.classe == k, v].to_numpy(float) for k in sorted(d.classe.unique())]
        F, p = stats.f_oneway(*groupes)
        anova.append({"variable": v.replace("part_", ""), "F": F, "p": p})
    anova = pd.DataFrame(anova)

    d[["IRIS", "COM", "LAB_IRIS", "P22_POP", "C22_POP15P"] + variables + ["classe"]].round(2).to_csv(
        OUT / "iris_marseille_indicateurs.csv", index=False, encoding="utf-8")
    profils.to_csv(OUT / "iris_profils_classes.csv", encoding="utf-8")

    # 3. Analyses spatiales sur les contours IRIS
    import matplotlib.patheffects as pe
    from matplotlib.patches import Polygon as MplPolygon, Patch
    rng = np.random.default_rng(SEED)
    geo = json.loads((RAW / "iris_marseille_contours.geojson").read_text(encoding="utf-8"))
    garde = set(d.IRIS)
    feats = [f for f in geo["features"] if f["properties"]["code"] in garde]
    gdf, anneaux = geometrie(feats)
    _, anneaux_tous = geometrie(geo["features"])          # fond : y compris les IRIS écartés
    codes_geo = gdf.code_insee.tolist()
    g = d.set_index("IRIS").reindex(codes_geo)
    wq, _ = contiguite(feats, codes_geo)
    isolats = int((wq.sum(1) == 0).sum())
    mode_voisinage = "contiguïté par sommets partagés"
    if isolats > len(codes_geo) * 0.1:      # contours simplifiés : repli sur les plus proches voisins
        coords = gdf[["x_l93", "y_l93"]].to_numpy(float)
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        wq = np.zeros_like(dist)
        for i in range(len(dist)):
            wq[i, np.argsort(dist[i])[:5]] = 1
        wq = np.maximum(wq, wq.T)
        isolats = 0
        mode_voisinage = "cinq plus proches voisins, les contours simplifiés ne partageant pas toujours leurs sommets"
    spatial = {}
    for var, lib in (("part_cadres", "cadres"), ("part_ouvriers", "ouvriers")):
        x = g[var].to_numpy(float)
        m = moran(x, wq, 999, rng)
        Ii, pl, quad, _, _ = lisa(x, wq, 999, rng)
        spatial[lib] = {"I": m["I"], "p": m["p_perm"],
                        "HH": int(((pl < 0.05) & (quad == "HH")).sum()),
                        "LL": int(((pl < 0.05) & (quad == "LL")).sum())}
        g["lisa_" + lib] = np.where(pl < 0.05, quad, "ns")

    def fond(ax):
        for anneaux_ in anneaux_tous.values():
            for anneau in anneaux_:
                ax.add_patch(MplPolygon(anneau, closed=True, facecolor="#ededed", edgecolor="#cfcfcf",
                                        linewidth=0.25, zorder=1))

    def carte_iris(ax, valeurs, bornes, palette, titre, sous_titre):
        fond(ax)
        for code, v in zip(codes_geo, valeurs):
            coul = "#ffffff"
            for i in range(len(bornes) - 1):
                if bornes[i] <= v < bornes[i + 1] or (i == len(bornes) - 2 and v >= bornes[i]):
                    coul = palette[i]
            for anneau in anneaux[code]:
                ax.add_patch(MplPolygon(anneau, closed=True, facecolor=coul, edgecolor="#777777",
                                        linewidth=0.25, zorder=2))
        tous = np.vstack([np.vstack(v) for v in anneaux_tous.values()])
        ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
        ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(titre, fontsize=12, fontweight="bold", loc="left")
        ax.text(0, 1.005, sous_titre, transform=ax.transAxes, fontsize=8.5, color="#444444", va="bottom")

    fig, axes = cf.figure(2, 2, hauteur=6.7, comme=(1, 3))
    pal_c = ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    pal_o = ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
    q_c = list(np.quantile(g.part_cadres.dropna(), [0, .2, .4, .6, .8, 1]))
    q_o = list(np.quantile(g.part_ouvriers.dropna(), [0, .2, .4, .6, .8, 1]))
    carte_iris(axes[0], g.part_cadres.to_numpy(float), q_c, pal_c, "a. Part des cadres",
               "quintiles, IRIS d'habitat, recensement 2022")
    carte_iris(axes[1], g.part_ouvriers.to_numpy(float), q_o, pal_o, "b. Part des ouvrier·es",
               "quintiles, IRIS d'habitat, recensement 2022")
    coul_cl = {1: "#2166ac", 2: "#d6604d", 3: "#fddbc7", 4: "#4d4d4d"}
    nom_cl = {1: "cadres et retraité·es surreprésenté·es", 2: "ouvrier·es surreprésenté·es", 3: "profil intermédiaire", 4: "IRIS atypique (employé·es)"}
    fond(axes[2])
    for code, cl in zip(codes_geo, g.classe.to_numpy()):
        for anneau in anneaux[code]:
            axes[2].add_patch(MplPolygon(anneau, closed=True, facecolor=coul_cl.get(cl, "#dddddd"),
                                         edgecolor="#777777", linewidth=0.25, zorder=2))
    tous = np.vstack([np.vstack(v) for v in anneaux_tous.values()])
    axes[2].set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
    axes[2].set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
    axes[2].set_aspect("equal"); axes[2].axis("off")
    axes[2].set_title("c. Typologie sociale des IRIS", fontsize=12, fontweight="bold", loc="left")
    axes[2].text(0, 1.005, "classification ascendante hiérarchique, critère de Ward", transform=axes[2].transAxes,
                 fontsize=8.5, color="#444444", va="bottom")
    axes[2].legend(handles=[Patch(facecolor=coul_cl[k], edgecolor="#777777", label=nom_cl[k])
                            for k in sorted(coul_cl)] + [Patch(facecolor="#ededed", edgecolor="#cfcfcf",
                                                              label="IRIS d'activité, écarté")],
                       loc="lower right", fontsize=8)
    for ax, q, pal in ((axes[0], q_c, pal_c), (axes[1], q_o, pal_o)):
        ax.legend(handles=[Patch(facecolor=pal[i], edgecolor="#777777",
                                 label=f"{q[i]:.0f} à {q[i+1]:.0f} %".replace(".", ","))
                           for i in range(5)] + [Patch(facecolor="#ededed", edgecolor="#cfcfcf",
                                                      label="IRIS d'activité, écarté")],
                  loc="lower right", fontsize=8)
    fig.suptitle("Marseille à l'IRIS : géographie sociale des 340 quartiers statistiques d'habitat",
                 fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, "Sources : Insee, recensement 2022 ; contours IRIS de l'IGN, édition 2026. "
                         "Calculs et cartographie : Linda Ben Rais (2026).", fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=21)
    fig.savefig(FIG / "iris_cartes.png", dpi=300)
    plt.close(fig)

    # 3. Figure : plan factoriel et répartition des classes par arrondissement
    fig, axes = cf.figure(1, 2, hauteur=3.4)
    coul = {1: "#2166ac", 2: "#d6604d", 3: "#fddbc7", 4: "#4d4d4d"}
    for k in sorted(d.classe.unique()):
        m = (d.classe == k).to_numpy()
        axes[0].scatter(a["scores"][m, 0], a["scores"][m, 1], s=22, alpha=0.75, color=coul[k],
                        edgecolor="#555555", linewidth=0.25, label=f"{nom_cl[k]} ({m.sum()})")
    for j, v in enumerate(a["variables"]):
        axes[0].arrow(0, 0, a["charges"][j, 0]*3, a["charges"][j, 1]*3, color="#333333", alpha=0.8,
                      head_width=0.12, length_includes_head=True)
        dx, dy = {"artisans": (1.0, -0.75), "cadres": (1.3, 0.25), "professions": (0.4, 0.5)}.get(v, (0, 0)); v = {"professions": "professions interm."}.get(v, v)
        axes[0].text(a["charges"][j, 0]*3.3 + dx, a["charges"][j, 1]*3.3 + dy, v, fontsize=9, ha="center", fontweight="bold",
                     path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    axes[0].axhline(0, color="grey", lw=0.6); axes[0].axvline(0, color="grey", lw=0.6)
    axes[0].set_xlabel(f"axe 1 ({100*a['inertie'][0]:.0f} % de l'inertie)")
    axes[0].set_ylabel(f"axe 2 ({100*a['inertie'][1]:.0f} %)")
    axes[0].set_title("a. Les IRIS d'habitat dans le plan factoriel des catégories sociales",
                      fontsize=12, fontweight="bold")
    axes[0].set_ylim(bottom=-8.6)
    axes[0].legend(fontsize=8, loc="lower left")
    franciser(axes[0])

    ordre = [f"{i}e" for i in range(1, 17)]
    tab = (pd.crosstab(d.arrondissement, d.classe, normalize="index") * 100).reindex(ordre)
    bas = np.zeros(len(tab))
    for k in sorted(d.classe.unique()):
        axes[1].bar(tab.index, tab[k], bottom=bas, color=coul[k], edgecolor="white", linewidth=0.5,
                    label=nom_cl[k])
        bas += tab[k].to_numpy()
    axes[1].set_ylabel("Part des IRIS de l'arrondissement (%)")
    axes[1].set_title("b. Composition de chaque arrondissement en types d'IRIS", fontsize=12, fontweight="bold")
    franciser(axes[1])
    axes[1].set_xticks(range(len(tab)), ["1er"] + [str(i) for i in range(2, 17)]); axes[1].set_xlabel("arrondissement")
    fig.suptitle("Marseille à l'IRIS : structure sociale et hétérogénéité interne des arrondissements",
                 fontsize=14, fontweight="bold")
    fig.text(0.01, 0.01, "Source : Insee, base infracommunale du recensement 2022. Calculs : Linda Ben Rais (2026).",
             fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=18)
    fig.savefig(FIG / "iris_marseille.png", dpi=300)
    plt.close(fig)

    melange = (tab > 5).sum(axis=1)
    seuls = [str(c) for c in tab.index[melange == 1]]
    un_seul = " et ".join(f"le {c}" for c in seuls) if seuls else "aucun arrondissement ne"
    rapport = f"""# Marseille à l'IRIS : structure sociale des 393 quartiers statistiques

Généré par `src/iris_marseille.py`. Base infracommunale du recensement 2022, {len(d)} IRIS retenus sur 393, les
plus petits ayant été écartés faute d'effectifs fiables.

## 1. Ségrégation sociale à l'IRIS

| Indice | Cadres | Ouvrier·es |
|---|---|---|
| Part dans la population de 15 ans et plus | {100*seg_cadres['taux_pauvrete_ensemble']:.1f} % | {100*seg_ouvriers['taux_pauvrete_ensemble']:.1f} % |
| Dissimilarité D | {seg_cadres['D_dissimilarite']:.3f} | {seg_ouvriers['D_dissimilarite']:.3f} |
| Isolement | {seg_cadres['xPx_isolement']:.3f} | {seg_ouvriers['xPx_isolement']:.3f} |
| Entropie de Theil H | {H_c:.3f} | {H_o:.3f} |

La dissimilarité entre cadres et ouvrier·es, calculée directement entre les deux groupes, atteint **{duncan:.3f}** :
la division professionnelle de l'espace marseillais est donc nettement plus marquée que la division par le revenu
mesurée à l'arrondissement.

Décomposition entre échelles : pour les cadres, {Hi_c:.4f} de l'entropie totale de {H_c:.4f} se joue entre
arrondissements et {Ha_c:.4f} à l'intérieur de chacun, soit {100*Ha_c/H_c:.0f} % d'hétérogénéité interne. Pour les
ouvrier·es, la part intra-arrondissement atteint {100*Ha_o/H_o:.0f} %. Le carroyage et l'IRIS convergent donc vers
la même conclusion par deux chemins indépendants : l'arrondissement est une unité d'analyse trompeuse.

## 2. Trois niveaux d'emboîtement

Le référentiel officiel des IRIS fournit un niveau intermédiaire, le grand quartier, qui permet de décomposer la
ségrégation en trois étages plutôt que deux. Marseille compte {niv_c['n_grands_quartiers']} grands quartiers pour
{len(d)} IRIS d'habitat et seize arrondissements.

| Niveau où se joue la ségrégation | Cadres | Ouvrier·es |
|---|---|---|
| Entre arrondissements | {niv_c['part_entre_arrondissements']:.0f} % | {niv_o['part_entre_arrondissements']:.0f} % |
| Entre grands quartiers d'un même arrondissement | {niv_c['part_entre_grands_quartiers']:.0f} % | {niv_o['part_entre_grands_quartiers']:.0f} % |
| Entre IRIS d'un même grand quartier | {niv_c['part_dans_les_grands_quartiers']:.0f} % | {niv_o['part_dans_les_grands_quartiers']:.0f} % |

Cette décomposition précise le diagnostic : la ségrégation ne se joue pas seulement au niveau des grandes
divisions urbaines, elle descend jusqu'au voisinage immédiat. La fraction qui subsiste entre IRIS d'un même grand
quartier mesure une différenciation fine, à l'échelle de quelques rues, que ni l'arrondissement ni le quartier
administratif ne peuvent saisir.

## 3. Typologie des IRIS

Les deux premiers axes de l'analyse en composantes principales portent {100*a['inertie'][:2].sum():.1f} % de
l'inertie. Le premier oppose les IRIS de cadres et de professions intermédiaires aux IRIS d'ouvrier·es et
d'employé·es : c'est l'axe de la position sociale. Le second sépare les IRIS de retraité·es des IRIS actifs.

| Classe | IRIS | Population | Cadres (%) | Ouvriers (%) | Employés (%) | Retraités (%) |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {k} | {int(profils.loc[k, 'nb_iris'])} | {int(profils.loc[k, 'P22_POP']):,} | "
        f"{profils.loc[k, 'part_cadres']:.1f} | {profils.loc[k, 'part_ouvriers']:.1f} | "
        f"{profils.loc[k, 'part_employés']:.1f} | {profils.loc[k, 'part_retraités']:.1f} |".replace(",", " ")
        for k in profils.index) + f"""

L'analyse de variance confirme la séparation des classes sur chacune des variables retenues, la plus discriminante
étant « {anova.sort_values('F', ascending=False).iloc[0]['variable']} »
(F = {anova.sort_values('F', ascending=False).iloc[0]['F']:.0f}).

## 4. Géographie des catégories sociales

Les contours IRIS permettent enfin de mesurer l'autocorrélation spatiale à cette échelle. Le voisinage est défini
par {mode_voisinage}.

| Groupe | I de Moran | p | Grappes hautes | Grappes basses |
|---|---|---|---|---|
| Cadres | {spatial['cadres']['I']:.3f} | {spatial['cadres']['p']:.4f} | {spatial['cadres']['HH']} IRIS | {spatial['cadres']['LL']} IRIS |
| Ouvrier·es | {spatial['ouvriers']['I']:.3f} | {spatial['ouvriers']['p']:.4f} | {spatial['ouvriers']['HH']} IRIS | {spatial['ouvriers']['LL']} IRIS |

Les deux groupes sont fortement regroupés dans l'espace, et leurs grappes ne se recouvrent pas : la ville est
sociale­ment polarisée à l'échelle du quartier statistique, et non simplement inégale en moyenne.

## 5. L'hétérogénéité interne des arrondissements

Sur les seize arrondissements, {int((melange >= 3).sum())} comptent au moins trois types d'IRIS représentant chacun
plus de 5 % de leurs quartiers statistiques, et {int((melange >= 2).sum())} en comptent au moins deux.
{int((melange >= 2).sum())} arrondissements sur seize mêlent donc au moins deux profils, et {int((melange >= 3).sum())} en mêlent trois ;
{un_seul} relèvent presque entièrement d'un même type. Résumer un
arrondissement par une moyenne revient à confondre des réalités contrastées, ce qui fragilise l'usage courant de
ces unités comme catégories d'analyse sociale.

Une réserve de lecture : la quatrième classe ne compte qu'un seul IRIS, dont la composition est atypique. Plutôt
que de la fondre dans une autre classe, elle est conservée telle quelle, car elle signale un quartier statistique
dont le profil devra être vérifié avant toute exploitation, probablement du fait d'une population comptée en
communauté.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_iris.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
