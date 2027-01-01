#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Couche SIG des lieux LGBTQIA+ de Marseille, d'après le guide officiel de l'Office
de tourisme (mis à jour le 31 août 2026), complété par l'inventaire antérieur.

Les lieux sont classés en quatre catégories : ressources communautaires et de
santé, sociabilité commerciale, culture et fête, lieux lesbiens. Les collectifs
sans lieu fixe sont recensés mais non cartographiés. Les positions sont connues à
l'arrondissement, par le code postal : la carte les représente par des symboles
proportionnels au centroïde de l'arrondissement, et non par des points qui
suggéreraient une précision que les données n'ont pas.

Usage : python src/ressources_lieux.py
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
import matplotlib.patheffects as pe
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle, Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, franciser, geometrie  # noqa: E402
from carroyage_marseille import laea  # noqa: E402

GUIDE = "Office de tourisme de Marseille, Guide des lieux LGBTQIA+ et gay friendly, mis à jour le 31 août 2026"
LIEUX = [
    ("Centre LGBTQIA+ de Marseille", "communautaire et santé", "17-21 rue du Chevalier-Roze", "13002", "confirmée", GUIDE),
    ("AIDES Marseille Sud, Le Spot Longchamp", "communautaire et santé", "3 boulevard Longchamp", "13001", "à confirmer", "gay-marseille.fr, non daté"),
    ("AIDES Marseille Nord", "communautaire et santé", "93 boulevard de Strasbourg", "13003", "à confirmer", "gay-marseille.fr, non daté"),
    ("Le Boum", "sociabilité commerciale", "21 rue André-Poggioli", "13006", "confirmée", GUIDE),
    ("Le Pulse", "sociabilité commerciale", "94 cours Julien", "13006", "confirmée", GUIDE),
    ("L'Annexe", "sociabilité commerciale", "7 rue Saint-Bazile", "13001", "confirmée", GUIDE),
    ("Polikarpov", "sociabilité commerciale", "24 cours Honoré-d'Estienne-d'Orves", "13001", "confirmée", GUIDE),
    ("Cabaret Aléatoire, Friche la Belle de Mai", "culture et fête", "41 rue Jobin", "13003", "confirmée", GUIDE),
    ("Aux 3G", "lieu lesbien", "3 rue Saint-Pierre", "13005", "activité incertaine, absent du guide 2026",
     "Office de tourisme, fiche 2026 ; fiches tierces signalant une fermeture"),
]
ITINERANTS = [("MUST", "association sportive LGBTQIA+"), ("La Fièvre", "collectif festif lesbien et queer"),
              ("La Dégaine", "collectif de soirées gay"), ("Pride Marseille", "marche annuelle, de Castellane à l'Hôtel de Ville")]
COULEURS = {"communautaire et santé": "#1b9e77", "sociabilité commerciale": "#d95f02",
            "culture et fête": "#7570b3", "lieu lesbien": "#e7298a"}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    inv = pd.DataFrame(LIEUX, columns=["nom", "categorie", "adresse", "code_postal", "fiabilite", "source"])
    inv["code_insee"] = "132" + inv.code_postal.str[-2:]
    inv["date_consultation"] = "2026-10-06"
    inv.to_csv(OUT / "inventaire_lieux_ressources.csv", index=False, encoding="utf-8")
    pd.DataFrame(ITINERANTS, columns=["nom", "nature"]).to_csv(OUT / "collectifs_sans_lieu_fixe.csv", index=False,
                                                               encoding="utf-8")

    c = pd.read_csv(str(Path(__file__).resolve().parents[1] / "data" / "raw" / "carreaux_marseille.csv"), dtype={"code_insee": str})
    c = c[c.men > 0].copy()
    c["x"], c["y"] = c.X * 100 + 100, c.Y * 100 + 100
    arr = c.groupby("code_insee").apply(lambda g: pd.Series({
        "menages": g.men.sum(), "basr": g.men_basr.sum(),
        "x": np.average(g.x, weights=g.men), "y": np.average(g.y, weights=g.men)}), include_groups=False).reset_index()

    def acces(sous):
        codes = sous.code_insee.unique()
        pts = arr.set_index("code_insee").loc[codes, ["x", "y"]].to_numpy(float)
        d = np.sqrt(((c[["x", "y"]].to_numpy(float)[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(1) / 1000
        wb, wa = c.men_basr.to_numpy(float), (c.men - c.men_basr).to_numpy(float)
        nord = c.code_insee.isin(["13213", "13214", "13215", "13216"]).to_numpy()
        return d, {"basr": np.average(d, weights=wb), "autres": np.average(d, weights=wa),
                   "nord": np.average(d[nord], weights=c.men.to_numpy(float)[nord]),
                   "loin_basr": 100 * wb[d > 5].sum() / wb.sum(), "loin_autres": 100 * wa[d > 5].sum() / wa.sum()}

    d_tous, a_tous = acces(inv)
    d_comm, a_comm = acces(inv[inv.categorie == "communautaire et santé"])
    d_s3g, a_s3g = acces(inv[inv.nom != "Aux 3G"])        # sensibilité : lieu lesbien à l'activité incertaine retiré
    sortie = c[["X", "Y", "code_insee", "men", "men_basr"]].copy()
    sortie["distance_km"], sortie["distance_km_communautaire_sante"], sortie["distance_km_sans_aux3g"] = d_tous, d_comm, d_s3g
    sortie.round(3).to_csv(OUT / "accessibilite_ressources_carreaux.csv", index=False, encoding="utf-8")
    centre = inv.code_insee.isin(["13201", "13202", "13203", "13206"])
    avec = arr.code_insee.isin(inv.code_insee)
    part_men = 100 * arr.loc[avec, "menages"].sum() / arr.menages.sum()
    part_basr_nord = 100 * arr.loc[arr.code_insee.isin(["13213", "13214", "13215", "13216"]), "basr"].sum() / arr.basr.sum()
    comptes = inv.groupby(["code_insee", "categorie"]).size().unstack(fill_value=0)

    # Cartographie
    geo = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    contours = []
    for feat in geo["features"]:
        gs = [feat["geometry"]["coordinates"]] if feat["geometry"]["type"] == "Polygon" else feat["geometry"]["coordinates"]
        contours += [np.array([laea(lo, la) for lo, la in poly[0]]) for poly in gs]
    fig, axes = cf.figure(1, 2, hauteur=4.9)
    for ax, d, titre in ((axes[0], d_tous, "Distance au lieu LGBTQIA+ le plus proche, toutes catégories"),
                         (axes[1], d_comm, "Distance à la ressource communautaire ou de santé la plus proche")):
        bornes, pal = [0, 2, 4, 6, 9, 100], ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
        coul = np.select([(d >= bornes[i]) & (d < bornes[i + 1]) for i in range(5)], pal, "#ffffff")
        ax.add_collection(PatchCollection([Rectangle((x - 100, y - 100), 200, 200) for x, y in zip(c.x, c.y)],
                                          facecolors=coul, edgecolors="none", zorder=2))
        for ring in contours:
            ax.add_patch(MplPolygon(ring, closed=True, facecolor="none", edgecolor="#333333", linewidth=0.8, zorder=3))
        for code, ligne in comptes.iterrows():
            x0, y0 = arr.set_index("code_insee").loc[code, ["x", "y"]]
            cats = [k for k in COULEURS if ligne.get(k, 0) > 0]
            for j, k in enumerate(cats):
                ang = 2 * np.pi * j / max(len(cats), 1)
                dx, dy = (450 * np.cos(ang), 450 * np.sin(ang)) if len(cats) > 1 else (0, 0)
                ax.scatter(x0 + dx, y0 + dy, s=180 * ligne[k], color=COULEURS[k], edgecolor="black", linewidth=0.7,
                           alpha=0.9, zorder=6)
                ax.text(x0 + dx, y0 + dy, str(int(ligne[k])), ha="center", va="center", fontsize=7, fontweight="bold",
                        color="white", zorder=7, path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
        tous = np.vstack(contours)
        ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
        ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(titre, fontsize=12, fontweight="bold", loc="left", pad=22)
        ax.text(0, 1.012, "carreaux de 200 m ; symboles proportionnels au nombre de lieux, placés au centre de leur arrondissement",
                transform=ax.transAxes, fontsize=8.5, color="#444444", va="bottom")
        ax.legend(handles=[Patch(facecolor=pal[i], label=f"{bornes[i]} à {bornes[i+1]} km" if i < 4 else "9 km et plus")
                           for i in range(5)] + [Patch(facecolor=v, edgecolor="black", label=k) for k, v in COULEURS.items()],
                  loc="lower right", fontsize=7.5)
    fig.suptitle("Marseille : les lieux LGBTQIA+ recensés par l'Office de tourisme et leur accessibilité",
                 fontsize=15, fontweight="bold")
    fig.text(0.01, 0.01, f"Sources : {GUIDE} ; inventaire complémentaire ; Insee, carroyage 200 m (2010) ; IGN. "
                         "Calculs et cartographie : Linda Ben Rais (2026).", fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=20)
    fig.savefig(FIG / "lieux_lgbtqia_accessibilite.png", dpi=300)
    plt.close(fig)

    lig = "\n".join(f"| {r.nom} | {r.categorie} | {r.adresse}, {r.code_postal} | {r.fiabilite} |" for _, r in inv.iterrows())
    lig_it = "\n".join(f"| {n} | {t} |" for n, t in ITINERANTS)
    rapport = f"""# Les lieux LGBTQIA+ de Marseille : couche SIG, concentration et accessibilité

## 1. Inventaire

| Lieu | Catégorie | Adresse | Fiabilité |
|---|---|---|---|
{lig}

*Source : {GUIDE} ; inventaire complémentaire (sites des structures, annuaires), consulté le 6 octobre 2026.*

Collectifs recensés sans lieu fixe, donc non cartographiés :

| Collectif | Nature |
|---|---|
{lig_it}

*Source : idem.*

## 2. Une géographie centrale, nocturne et commerciale

Les {len(inv)} lieux à adresse fixe se répartissent entre cinq arrondissements, tous centraux, le 1er, le 2e, le 3e, le
5e et le 6e, qui regroupent {part_men:.1f} % des ménages de la ville. Le 1er et le 6e en concentrent à eux seuls
{int(inv.code_insee.isin(['13201', '13206']).sum())}, autour du Vieux-Port et du cours Julien. Aucun lieu n'est recensé
au nord des 3e et 4e arrondissements, ni au sud du 6e : les 13e à 16e arrondissements, qui abritent {part_basr_nord:.1f} %
des ménages à bas revenus, n'en comptent aucun.

Le guide officiel lui-même mérite d'être lu comme un dispositif de visibilité. Il donne de la scène LGBTQIA+
marseillaise une image centrale, nocturne et commerciale : quatre bars, un club, un centre communautaire, et une
Pride dont le parcours, de Castellane à l'Hôtel de Ville par la Canebière et le Vieux-Port, ne quitte pas l'hyper-
centre. C'est la visibilité autorisée et promue par l'institution, et elle a une géographie précise.

Deux absences sont significatives au regard de la thèse. Aucun lieu lesbien à adresse fixe ne figure dans le guide
de 2026 : la sociabilité lesbienne y apparaît sous la forme d'un collectif itinérant, La Fièvre, et le seul bar
lesbien identifié par ailleurs, Aux 3G, n'y est pas mentionné. Ce constat rejoint le résultat de l'étude compagnon
sur l'absence de nomination publique des figures lesbiennes populaires : sans lieu stabilisé, la visibilité
lesbienne reste événementielle. Et aucun lieu n'est situé dans les quartiers populaires septentrionaux.

## 3. Accessibilité

| Distance moyenne, pondérée par les ménages (km) | Toutes catégories | Ressources communautaires et de santé |
|---|---|---|
| Ménages à bas revenus | {a_tous['basr']:.2f} | {a_comm['basr']:.2f} |
| Autres ménages | {a_tous['autres']:.2f} | {a_comm['autres']:.2f} |
| Quatre arrondissements septentrionaux | {a_tous['nord']:.2f} | {a_comm['nord']:.2f} |
| Ménages à bas revenus à plus de 5 km (%) | {a_tous['loin_basr']:.1f} | {a_comm['loin_basr']:.1f} |
| Autres ménages à plus de 5 km (%) | {a_tous['loin_autres']:.1f} | {a_comm['loin_autres']:.1f} |

*Source : inventaire ; Insee, carroyage 200 m (2010). Calculs : Linda Ben Rais (2026). Chaque lieu est placé au centre
de gravité des ménages de son arrondissement : imprécision de l'ordre du kilomètre dans les arrondissements centraux.*

Les ménages à bas revenus sont en moyenne plus proches des lieux LGBTQIA+ que les autres, parce que ces lieux sont
au centre, et ce sont les habitant·es des quartiers septentrionaux qui en sont les plus éloigné·es. Sensibilité : sans
Aux 3G, dont l'activité est incertaine, les distances moyennes passent à {a_s3g['basr']:.2f} km pour les ménages à bas
revenus et {a_s3g['autres']:.2f} km pour les autres ; {a_s3g['loin_basr']:.1f} % et {a_s3g['loin_autres']:.1f} % vivent
alors à plus de 5 km d'un lieu. La géographie des ressources est une géographie de la centralité, non de l'aisance.
"""
    rapport = re.sub(r"(?<=\d)\.(?=\d)", ",", rapport)
    (OUT / "rapport_lieux_lgbtqia.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
