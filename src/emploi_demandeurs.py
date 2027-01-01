"""Répartition des emplois et des chômeur·ses entre les arrondissements de Marseille.

Confronte la localisation des emplois (emplois au lieu de travail) à celle des actif·ves occupé·es et des
chômeur·ses au sens du recensement, mesure leur écart (indice de dissimilarité), l'accessibilité gravitaire
aux emplois depuis chaque arrondissement, l'occupation des emplois par les résident·es et les modes de transport.

Sources : Insee, RP2023, dossiers complets des arrondissements municipaux (tableaux EMP T1, EMP T4, EMP T5,
ACT G2), relevés le 2 décembre 2026 (data/raw/insee_dossiers_arrondissements_2023.csv) ; Insee, flux de mobilité
domicile-lieu de travail 2022 ; Insee, carroyage 200 m (2010) pour les centres de gravité résidentiels ;
IGN, Admin Express 2019 pour les contours. Calculs et cartographie : Linda Ben Rais (2026).
"""
from pathlib import Path
import charte_figures as cf
import json
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as MplPolygon
from matplotlib import cm, colors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = Path(__file__).resolve().parents[1]
RAW, OUT = BASE / "data" / "raw", BASE / "outputs"
FIG = OUT / "figures"
DEMI_DISTANCES_KM = (3, 5, 8)          # distance à laquelle le poids d'un emploi est divisé par deux
PIED = ("Sources : Insee, RP2023 (dossiers complets des arrondissements), flux domicile-travail 2022, carroyage 200 m (2010) ; "
        "IGN, Admin Express 2019. Calculs et cartographie : Linda Ben Rais (2026).")


def dissimilarite(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()


def main():
    d = pd.read_csv(RAW / "insee_dossiers_arrondissements_2023.csv", dtype={"code": str}).set_index("code")
    d["arr"] = d.index.str[-2:].astype(int)
    d["actifs_2023"] = d.actifs_occupes_2023 + d.chomeurs_2023

    # centres de gravité résidentiels (ménages du carroyage)
    car = pd.read_csv(RAW / "carreaux_marseille.csv", dtype={"code_insee": str})
    car = car[car.men > 0]
    x, y = car.X * 100 + 100, car.Y * 100 + 100
    cen = pd.DataFrame({"x": x, "y": y, "w": car.men, "c": car.code_insee}).groupby("c").apply(
        lambda g: pd.Series({"x": np.average(g.x, weights=g.w), "y": np.average(g.y, weights=g.w)}), include_groups=False)
    cen = cen.loc[d.index]
    dist = np.hypot(cen.x.values[:, None] - cen.x.values[None, :], cen.y.values[:, None] - cen.y.values[None, :]) / 1000
    # distance intra-arrondissement : rayon moyen d'un disque de même surface que la zone habitée
    surf = car.groupby("code_insee").size().reindex(d.index) * 0.04      # km² habités (carreaux de 200 m)
    np.fill_diagonal(dist, (2 / 3) * np.sqrt(surf.values / np.pi))

    # 1. parts et indices
    d["part_emplois"] = 100 * d.emplois_2023 / d.emplois_2023.sum()
    d["part_chomeurs"] = 100 * d.chomeurs_2023 / d.chomeurs_2023.sum()
    d["part_actifs_occupes"] = 100 * d.actifs_occupes_2023 / d.actifs_occupes_2023.sum()
    d["ecart_parts"] = d.part_emplois - d.part_chomeurs
    d["emplois_pour_100_actifs"] = 100 * d.emplois_2023 / d.actifs_2023
    D_ch = dissimilarite(d.chomeurs_2023, d.emplois_2023)
    D_ao = dissimilarite(d.actifs_occupes_2023, d.emplois_2023)
    D_ch_ao = dissimilarite(d.chomeurs_2023, d.actifs_occupes_2023)

    # 2. accessibilité gravitaire (emplois de Marseille seulement), normalisée par la moyenne municipale
    acc = {}
    for h in DEMI_DISTANCES_KM:
        w = np.exp(-np.log(2) * dist / h)
        a = w @ d.emplois_2023.values
        acc[h] = a
        d[f"acc_{h}km"] = 100 * a / np.average(a, weights=d.actifs_2023)
    moy = {}
    for h in DEMI_DISTANCES_KM:
        col = f"acc_{h}km"
        moy[h] = {"chomeurs": np.average(d[col], weights=d.chomeurs_2023),
                  "actifs_occupes": np.average(d[col], weights=d.actifs_occupes_2023)}
    rho_acc, p_acc = stats.spearmanr(d.acc_5km, d.taux_chomage_2023)
    rho_ice, p_ice = stats.spearmanr(d.ice_2023, d.taux_chomage_2023)

    # 3. occupation des emplois par les résident·es : base complète des flux 2022 (même source au numérateur et au dénominateur)
    tot = pd.read_csv(RAW / "mobpro_2022_total_marseille.csv", sep=";", dtype={"CODGEO": str}).set_index("CODGEO")
    d["travaillent_sur_place_2022"] = tot.C22_ACTOCC15P_ILT1.reindex(d.index)
    # base complète des flux 2022 : tous les flux entrants, quelle que soit leur taille
    fl = pd.read_csv(BASE / "data" / "externes" / "flux_domicile_travail_2022_4dep.csv", dtype={"CODGEO": str, "DCLT": str})
    ent = fl[fl.DCLT.isin(d.index)]
    d["entrants_hors_marseille_2022"] = ent[~ent.CODGEO.str.startswith("132")].groupby("DCLT").NBFLUX_C22_ACTOCC15P.sum().reindex(d.index).fillna(0)
    d["occupes_au_lieu_de_travail_2022"] = ent.groupby("DCLT").NBFLUX_C22_ACTOCC15P.sum().reindex(d.index)
    # parts des actif·ves travaillant dans l'arrondissement qui y résident, ou qui résident hors de Marseille (même millésime)
    d["part_emplois_occupes_hors_marseille"] = 100 * d.entrants_hors_marseille_2022 / d.occupes_au_lieu_de_travail_2022
    internes = ent[ent.CODGEO == ent.DCLT].set_index("DCLT").NBFLUX_C22_ACTOCC15P.reindex(d.index)
    assert (internes - d.travaillent_sur_place_2022).abs().max() < 0.01
    d["part_emplois_occupes_par_residents"] = 100 * d.travaillent_sur_place_2022 / d.occupes_au_lieu_de_travail_2022
    rho_res, p_res = stats.spearmanr(d.part_emplois_occupes_par_residents, d.taux_chomage_2023)
    rho_tc, p_tc = stats.spearmanr(d.part_tc_2023, d.taux_chomage_2023)
    rho_voit, p_voit = stats.spearmanr(d.part_voiture_2023, d.taux_chomage_2023)

    # sorties
    cols = ["arr", "emplois_2023", "actifs_occupes_2023", "chomeurs_2023", "taux_chomage_2023", "ice_2023",
            "part_emplois", "part_chomeurs", "part_actifs_occupes", "ecart_parts", "emplois_pour_100_actifs",
            "acc_3km", "acc_5km", "acc_8km", "travaillent_sur_place_2022", "part_emplois_occupes_par_residents",
            "entrants_hors_marseille_2022", "occupes_au_lieu_de_travail_2022", "part_emplois_occupes_hors_marseille", "part_tc_2023", "part_voiture_2023",
            "part_marche_2023", "emplois_2012", "emplois_2017", "ice_2012", "ice_2017", "chomeurs_2012"]
    d[cols].round(3).to_csv(OUT / "emploi_demandeurs_arrondissements.csv", encoding="utf-8")
    nord = d.arr >= 13
    centre = d.arr.isin([1, 2, 3])
    synth = {
        "emplois_marseille_2023": int(d.emplois_2023.sum()), "actifs_occupes_2023": int(d.actifs_occupes_2023.sum()),
        "chomeurs_2023": int(d.chomeurs_2023.sum()),
        "ice_marseille_2023": round(100 * d.emplois_2023.sum() / d.actifs_occupes_2023.sum(), 1),
        "D_chomeurs_emplois": round(D_ch, 3), "D_actifs_occupes_emplois": round(D_ao, 3), "D_chomeurs_actifs_occupes": round(D_ch_ao, 3),
        "acc_moy_chomeurs": {h: round(v["chomeurs"], 1) for h, v in moy.items()},
        "acc_moy_actifs_occupes": {h: round(v["actifs_occupes"], 1) for h, v in moy.items()},
        "rho_acc5_chomage": round(rho_acc, 2), "p_acc5_chomage": round(p_acc, 3),
        "rho_ice_chomage": round(rho_ice, 2), "p_ice_chomage": round(p_ice, 3),
        "rho_tc_chomage": round(rho_tc, 2), "p_tc_chomage": round(p_tc, 3),
        "rho_voiture_chomage": round(rho_voit, 2), "p_voiture_chomage": round(p_voit, 3),
        "nord_part_emplois": round(d.loc[nord, "part_emplois"].sum(), 1), "nord_part_chomeurs": round(d.loc[nord, "part_chomeurs"].sum(), 1),
        "nord_part_actifs_occupes": round(d.loc[nord, "part_actifs_occupes"].sum(), 1),
        "centre_part_emplois": round(d.loc[centre, "part_emplois"].sum(), 1), "centre_part_chomeurs": round(d.loc[centre, "part_chomeurs"].sum(), 1),
        "evol_emplois_2012_2023_pct": round(100 * (d.emplois_2023.sum() / d.emplois_2012.sum() - 1), 1),
        "evol_emplois_nord_2012_2023_pct": round(100 * (d.loc[nord, "emplois_2023"].sum() / d.loc[nord, "emplois_2012"].sum() - 1), 1),
        "evol_emplois_13e_2012_2023_pct": round(100 * (d.at["13213", "emplois_2023"] / d.at["13213", "emplois_2012"] - 1), 1),
        "evol_chomeurs_2012_2023_pct": round(100 * (d.chomeurs_2023.sum() / d.chomeurs_2012.sum() - 1), 1),
        "evol_chomeurs_nord_2012_2023_pct": round(100 * (d.loc[nord, "chomeurs_2023"].sum() / d.loc[nord, "chomeurs_2012"].sum() - 1), 1),
        "rho_emplois_tenus_par_residents_chomage": round(rho_res, 2), "p_emplois_tenus_par_residents_chomage": round(p_res, 3),
        "part_emplois_occupes_par_residents_min_max": [round(d.part_emplois_occupes_par_residents.min(), 1), round(d.part_emplois_occupes_par_residents.max(), 1)],
        "part_emplois_marseille_occupes_hors_marseille": round(100 * d.entrants_hors_marseille_2022.sum() / d.occupes_au_lieu_de_travail_2022.sum(), 1),
        "part_emplois_occupes_hors_marseille_2e_16e": [round(d.at["13202", "part_emplois_occupes_hors_marseille"], 1),
                                                       round(d.at["13216", "part_emplois_occupes_hors_marseille"], 1)],
    }
    (OUT / "emploi_demandeurs_synthese.json").write_text(json.dumps(synth, ensure_ascii=False, indent=1), encoding="utf-8")

    # figure
    geo = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(cf.LARGEUR, 6.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95], hspace=0.28, wspace=0.25)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, :]), fig.add_subplot(gs[0, 1])]
    v = d.emplois_pour_100_actifs
    norm = colors.Normalize(vmin=v.min(), vmax=v.max()); cmap = plt.get_cmap("Blues")
    for f in geo["features"]:
        code = f["properties"]["code"]
        polys = [f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"]
        for poly in polys:
            ring = np.asarray(poly[0])
            ax[0].add_patch(MplPolygon(ring, closed=True, facecolor=cmap(norm(v[code])), edgecolor="white", linewidth=0.8))
        ring = np.asarray(max(polys, key=lambda q: len(q[0]))[0]); a = d.loc[code, "arr"]
        xr, yr = ring[:, 0], ring[:, 1]; cr = xr[:-1] * yr[1:] - xr[1:] * yr[:-1]; ar = cr.sum() / 2
        cx, cy = ((xr[:-1] + xr[1:]) * cr).sum() / (6 * ar), ((yr[:-1] + yr[1:]) * cr).sum() / (6 * ar)
        ax[0].annotate("1er" if a == 1 else f"{a}e", (cx, cy), ha="center", va="center", fontsize=5.5)
    ax[0].autoscale_view(); ax[0].set_aspect("equal")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    fig.colorbar(sm, ax=ax[0], shrink=0.7, label="emplois pour 100 actif·ves résident·es")
    ax[0].set_axis_off(); ax[0].set_title("A. Emplois au regard des actif·ves résident·es (2023)", fontsize=10, loc="left")
    o = d.sort_values("arr"); idx = np.arange(len(o))
    ax[1].bar(idx - 0.2, o.part_emplois, 0.4, label="part des emplois de Marseille", color="#1f5f8b")
    ax[1].bar(idx + 0.2, o.part_chomeurs, 0.4, label="part des chômeur·ses de Marseille", color="#d9822b")
    ax[1].set_xticks(idx); ax[1].set_xticklabels([f"{a}" for a in o.arr]); ax[1].set_xlabel("arrondissement")
    ax[1].set_ylabel("%"); ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_title("C. Où sont les emplois, où résident les chômeur·ses (D = " + f"{D_ch:.2f}".replace(".", ",") + ")", fontsize=10, loc="left")
    ax[1].spines[["top", "right"]].set_visible(False)
    ax[2].scatter(d.acc_5km, d.taux_chomage_2023, s=d.chomeurs_2023 / 40, color="#f3c79a", alpha=0.9, edgecolor="white")
    for _, r in d.iterrows():
        ax[2].annotate(str(int(r.arr)), (r.acc_5km, r.taux_chomage_2023), xytext=(0, -7) if int(r.arr) == 12 else (4, 1), textcoords="offset points", fontsize=8, ha="center" if int(r.arr) == 12 else "left", va="center")
    ax[2].set_ylim(8, 20.2)
    ax[2].set_xlabel("accessibilité gravitaire aux emplois de Marseille\n(indice, moyenne des actif·ves = 100)")
    ax[2].set_ylabel("taux de chômage des 15-64 ans, 2023 (%)")
    ax[2].set_title("B. Proximité et chômage (ρ = " + f"{rho_acc:.2f}".replace(".", ",").replace("-", "−") + ")", fontsize=10, loc="left")
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.012, PIED, fontsize=8, color="#444", wrap=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.08)
    cf.finaliser(fig, largeur_origine=12)
    fig.savefig(FIG / "emploi_demandeurs.png", dpi=300); plt.close(fig)
    fr = lambda v, k=1: f"{v:,.{k}f}".replace(",", " ").replace(".", ",")
    lig = "\n".join(f"| {'1er' if r.arr == 1 else str(int(r.arr)) + 'e'} | {fr(r.emplois_2023, 0)} | {fr(r.ice_2023)} | {fr(r.part_emplois)} | "
                     f"{fr(r.part_chomeurs)} | {fr(r.taux_chomage_2023)} | {fr(r.part_emplois_occupes_par_residents, 0)} | {fr(r.acc_5km, 0)} |"
                     for _, r in d.sort_values("arr").iterrows())
    rap = f"""# Où sont les emplois, où résident les chômeur·ses (arrondissements, 2023)

{PIED}

## 1. Répartition

Marseille compte {fr(synth['emplois_marseille_2023'], 0)} emplois au lieu de travail pour {fr(synth['actifs_occupes_2023'], 0)} actif·ves
occupé·es résident·es (indicateur de concentration d'emploi : {fr(synth['ice_marseille_2023'])}) et {fr(synth['chomeurs_2023'], 0)} chômeur·ses de
15 à 64 ans au sens du recensement.

| Arr. | Emplois | Emplois pour 100 actif·ves occupé·es | Part des emplois (%) | Part des chômeur·ses (%) | Taux de chômage (%) | Emplois occupés par des résident·es (%) | Accessibilité (indice) |
|---|---|---|---|---|---|---|---|
{lig}

## 2. Indices

- Dissimilarité emplois / chômeur·ses : {fr(D_ch, 3)} ; emplois / actif·ves occupé·es : {fr(D_ao, 3)} ; chômeur·ses / actif·ves occupé·es : {fr(D_ch_ao, 3)}.
- Accessibilité gravitaire moyenne (indice 100 = moyenne des actif·ves), demi-distances 3, 5 et 8 km : chômeur·ses
  {' ; '.join(fr(v) for v in synth['acc_moy_chomeurs'].values())}, actif·ves occupé·es {' ; '.join(fr(v) for v in synth['acc_moy_actifs_occupes'].values())}.
- Corrélations de rang avec le taux de chômage (16 arrondissements) : accessibilité (5 km) {fr(rho_acc, 2)} (p = {fr(p_acc, 3)}) ;
  indicateur de concentration d'emploi {fr(rho_ice, 2)} (p = {fr(p_ice, 3)}) ; part du transport en commun {fr(rho_tc, 2)} (p = {fr(p_tc, 3)}).
- Nord (13e à 16e) : {fr(synth['nord_part_emplois'])} % des emplois, {fr(synth['nord_part_actifs_occupes'])} % des actif·ves occupé·es,
  {fr(synth['nord_part_chomeurs'])} % des chômeur·ses ; emplois 2012-2023 : {fr(synth['evol_emplois_nord_2012_2023_pct'])} % (commune : {fr(synth['evol_emplois_2012_2023_pct'])} %).

## Limites

Maille de seize arrondissements ; emplois situés hors de Marseille exclus de l'accessibilité ; distances à vol d'oiseau
entre centres de gravité résidentiels ; parts des emplois occupés par les résident·es de l'arrondissement et par des actif·ves résidant hors de Marseille
calculées sur la base complète des flux de 2022 (actif·ves occupé·es au lieu de travail), les autres colonnes portant sur 2023 ; chômeur·ses au sens du recensement, distinct·es des demandeur·ses d'emploi inscrit·es à France Travail.
"""
    (OUT / "rapport_emploi_demandeurs.md").write_text(rap.replace("-0,", "−0,"), encoding="utf-8")
    print(json.dumps(synth, ensure_ascii=False))


if __name__ == "__main__":
    main()
