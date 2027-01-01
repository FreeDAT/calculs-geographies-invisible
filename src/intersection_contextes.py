"""Contextes d'exposition croisée à l'IRIS : origine migratoire, pauvreté et genre (Marseille).

Sans données individuelles, l'intersectionnalité ne peut être saisie qu'au niveau des contextes :
où se superposent la pauvreté monétaire, la présence de personnes immigrées et l'écart d'activité
entre femmes et hommes ? Le module :
1. calcule trois indicateurs par IRIS (Insee, recensement 2022 et Filosofi 2021) ;
2. mesure leur autocorrélation spatiale et l'autocorrélation bivariée pauvreté × immigration ;
3. construit une typologie des contextes par terciles et chiffre la population, les personnes
   immigrées et les personnes pauvres qui y résident, ainsi que leur recouvrement avec les QPV ;
4. compare la distance aux lieux LGBTQIA+ recensés pour les personnes immigrées et les autres.

Il décrit des contextes, non des individus : aucune inférence individuelle (erreur écologique).
Usage : python src/intersection_contextes.py
Auteur : Linda Ben Rais (2026).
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
from matplotlib.patches import Polygon as MplPolygon, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, contiguite, geometrie, moran, std_lignes  # noqa: E402
from carroyage_marseille import laea  # noqa: E402

AUTEUR = "Linda Ben Rais (2026)"
NPERM = 999


def lire(base):
    d = pd.read_csv(RAW / f"base-ic-{base}-2022_marseille.csv", sep=";", dtype=str)
    for c in d.columns:
        if re.match(r"^[PC]\d\d_", c):
            d[c] = pd.to_numeric(d[c].str.replace(",", "."), errors="coerce")
    return d


def moran_bivarie(x, y, W, nperm, rng):
    """I de Moran bivarié : corrélation entre x en i et la moyenne de y chez les voisins de i."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    zx, zy = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    Wr = std_lignes(W)
    n = len(x)
    I = zx @ Wr @ zy / n
    perm = np.array([zx @ Wr @ zy[rng.permutation(n)] / n for _ in range(nperm)])
    return I, (1 + (np.abs(perm) >= abs(I)).sum()) / (nperm + 1)


def main():
    rng = np.random.default_rng(SEED)
    pop = pd.read_csv(RAW / "iris_marseille_2022.csv", sep=None, engine="python", dtype={"IRIS": str, "COM": str})
    for c in ["P22_POP", "P22_POP_IMM", "P22_POP_ETR", "P22_PMEN"]:
        pop[c] = pd.to_numeric(pop[c].astype(str).str.replace(",", "."), errors="coerce")
    act = lire("activite-residents")
    pv = pd.read_csv(OUT / "qpv_iris_interpolation.csv", dtype={"IRIS": str, "COM": str})
    d = pop[["IRIS", "COM", "TYP_IRIS", "LAB_IRIS", "P22_POP", "P22_POP_IMM", "P22_POP_ETR"]].merge(
        act[["IRIS", "P22_H1564", "P22_F1564", "P22_HACT1564", "P22_FACT1564"]], on="IRIS").merge(
        pv[["IRIS", "DISP_TP6021", "P22_PMEN", "fq_ind"]], on="IRIS", how="left")
    d = d[(d.TYP_IRIS == "H") & (d.P22_POP >= 200)].copy()   # IRIS d'habitat, comme dans les autres analyses à l'IRIS
    d["part_immigres"] = 100 * d.P22_POP_IMM / d.P22_POP
    d["taux_activite_h"] = 100 * d.P22_HACT1564 / d.P22_H1564
    d["taux_activite_f"] = 100 * d.P22_FACT1564 / d.P22_F1564
    d["ecart_activite_hf"] = d.taux_activite_h - d.taux_activite_f
    d["taux_pauvrete"] = pd.to_numeric(d.DISP_TP6021, errors="coerce")
    d["fq_ind"] = d.fq_ind.fillna(0.0)

    geo = json.loads((RAW / "iris_marseille_contours.geojson").read_text(encoding="utf-8"))
    feats = [f for f in geo["features"] if f["properties"]["code"] in set(d.IRIS)]
    gdf, anneaux = geometrie(feats)
    _, anneaux_tous = geometrie(geo["features"])
    d = d.set_index("IRIS").loc[gdf.code_insee].reset_index()
    W, _ = contiguite(feats, gdf.code_insee.tolist())
    xy = np.array([laea(lo, la) for lo, la in zip(gdf.lon_centroide, gdf.lat_centroide)])

    # 1. autocorrélation univariée et bivariée
    obs = d.taux_pauvrete.notna().to_numpy()
    Wo = W[np.ix_(obs, obs)]
    garde = Wo.sum(1) > 0
    lignes = []
    for col, lab in [("part_immigres", "part de personnes immigrées"), ("ecart_activite_hf", "écart de taux d'activité hommes-femmes"),
                     ("taux_pauvrete", "taux de pauvreté (Filosofi 2021)")]:
        if col == "taux_pauvrete":
            x, Wx = d.loc[obs, col].to_numpy(float)[garde], Wo[np.ix_(garde, garde)]
        else:
            ok = d[col].notna().to_numpy() & (W.sum(1) > 0)
            x, Wx = d.loc[ok, col].to_numpy(float), W[np.ix_(ok, ok)]
        m = moran(x, Wx, NPERM, rng)
        lignes.append({"indicateur": lab, "n_IRIS": len(x), "minimum": np.min(x), "mediane": np.median(x),
                       "maximum": np.max(x), "I_Moran": m["I"], "p": m["p_perm"]})
    autoc = pd.DataFrame(lignes)
    xb, yb = d.loc[obs, "taux_pauvrete"].to_numpy(float)[garde], d.loc[obs, "part_immigres"].to_numpy(float)[garde]
    I_b, p_b = moran_bivarie(xb, yb, Wo[np.ix_(garde, garde)], NPERM, rng)
    corr = {}
    for a, b in [("taux_pauvrete", "part_immigres"), ("taux_pauvrete", "ecart_activite_hf"), ("part_immigres", "ecart_activite_hf")]:
        s = d[[a, b]].dropna()
        r, p = stats.spearmanr(s[a], s[b])
        corr[f"{a}__{b}"] = {"rho": float(r), "p": float(p), "n": int(len(s))}

    # 2. typologie par terciles (IRIS au taux de pauvreté diffusé)
    o = d[obs].copy()
    o["t_pauv"] = pd.qcut(o.taux_pauvrete, 3, labels=[1, 2, 3]).astype(int)
    o["t_imm"] = pd.qcut(o.part_immigres, 3, labels=[1, 2, 3]).astype(int)
    o["contexte"] = np.select([(o.t_pauv == 3) & (o.t_imm == 3), (o.t_pauv == 3), (o.t_imm == 3)],
                              ["cumul", "pauvreté", "immigration"], "autres")
    o["pauvres"] = o.taux_pauvrete / 100 * o.P22_PMEN
    o["pop_qpv"] = o.P22_POP * o.fq_ind
    seuils = {"pauvrete_T3": float(o.taux_pauvrete.quantile(2 / 3)), "immigres_T3": float(o.part_immigres.quantile(2 / 3))}
    ordre = ["cumul", "pauvreté", "immigration", "autres"]
    typ = o.groupby("contexte").agg(IRIS=("IRIS", "size"), population=("P22_POP", "sum"), immigres=("P22_POP_IMM", "sum"),
                                     pauvres=("pauvres", "sum"), pop_qpv=("pop_qpv", "sum"), H1564=("P22_H1564", "sum"),
                                     F1564=("P22_F1564", "sum"), HACT=("P22_HACT1564", "sum"), FACT=("P22_FACT1564", "sum")).loc[ordre]
    typ["part_population"] = 100 * typ.population / typ.population.sum()
    typ["part_immigres_ville"] = 100 * typ.immigres / typ.immigres.sum()
    typ["part_pauvres_ville"] = 100 * typ.pauvres / typ.pauvres.sum()
    typ["part_immigres_dans_type"] = 100 * typ.immigres / typ.population
    typ["taux_pauvrete_type"] = 100 * typ.pauvres / o.groupby("contexte").P22_PMEN.sum().loc[ordre]
    typ["part_pop_en_qpv"] = 100 * typ.pop_qpv / typ.population
    typ["activite_h"] = 100 * typ.HACT / typ.H1564
    typ["activite_f"] = 100 * typ.FACT / typ.F1564
    typ["ecart_activite_hf"] = typ.activite_h - typ.activite_f
    tot_act = 100 * (o.P22_HACT1564.sum() / o.P22_H1564.sum() - o.P22_FACT1564.sum() / o.P22_F1564.sum())
    cumul_hors_qpv = float(o.loc[(o.contexte == "cumul"), "P22_POP"].sum() - o.loc[(o.contexte == "cumul"), "pop_qpv"].sum())

    # 3. distance aux lieux LGBTQIA+ (lieux placés au centre de gravité des ménages de leur arrondissement)
    inv = pd.read_csv(OUT / "inventaire_lieux_ressources.csv", dtype=str)
    car = pd.read_csv(RAW / "carreaux_marseille.csv", dtype={"code_insee": str})
    car = car[car.men > 0]
    lieux = np.array([(np.average(g.X * 100 + 100, weights=g.men), np.average(g.Y * 100 + 100, weights=g.men))
                      for _, g in car[car.code_insee.isin(inv.code_insee.unique())].groupby("code_insee")])
    d["distance_lieux_km"] = np.sqrt(((xy[:, None, :] - lieux[None, :, :]) ** 2).sum(-1)).min(1) / 1000
    imm, non = d.P22_POP_IMM, d.P22_POP - d.P22_POP_IMM
    acces = {"immigres_km": float(np.average(d.distance_lieux_km, weights=imm)),
             "non_immigres_km": float(np.average(d.distance_lieux_km, weights=non)),
             "immigres_plus_5km_pct": float(100 * imm[d.distance_lieux_km > 5].sum() / imm.sum()),
             "non_immigres_plus_5km_pct": float(100 * non[d.distance_lieux_km > 5].sum() / non.sum())}
    o = o.merge(d[["IRIS", "distance_lieux_km"]], on="IRIS")
    acces["cumul_km"] = float(np.average(o.loc[o.contexte == "cumul", "distance_lieux_km"], weights=o.loc[o.contexte == "cumul", "P22_POP"]))
    acces["autres_km"] = float(np.average(o.loc[o.contexte == "autres", "distance_lieux_km"], weights=o.loc[o.contexte == "autres", "P22_POP"]))

    # sorties
    cols = ["IRIS", "COM", "LAB_IRIS", "P22_POP", "P22_POP_IMM", "part_immigres", "taux_pauvrete", "taux_activite_h",
            "taux_activite_f", "ecart_activite_hf", "fq_ind", "distance_lieux_km"]
    d[cols].merge(o[["IRIS", "contexte"]], on="IRIS", how="left").round(4).to_csv(
        OUT / "intersection_contextes_iris.csv", index=False, encoding="utf-8")
    autoc.round(4).to_csv(OUT / "intersection_contextes_autocorrelation.csv", index=False, encoding="utf-8")
    typ.reset_index().round(3).to_csv(OUT / "intersection_contextes_typologie.csv", index=False, encoding="utf-8")
    synth = {"n_IRIS": int(len(d)), "n_IRIS_taux_pauvrete": int(obs.sum()), "moran_bivarie_pauvrete_immigres": float(I_b),
             "p_bivarie": float(p_b), "correlations_spearman": corr, "seuils_terciles": seuils,
             "ecart_activite_hf_ville": float(tot_act), "population_cumul_hors_qpv": cumul_hors_qpv,
             "acces_lieux": acces, "part_immigres_ville": float(100 * d.P22_POP_IMM.sum() / d.P22_POP.sum()),
             "auteur": AUTEUR}
    (OUT / "intersection_contextes_synthese.json").write_text(json.dumps(synth, ensure_ascii=False, indent=1), encoding="utf-8")

    # carte
    def fond(ax):
        for an in anneaux_tous.values():
            for r_ in an:
                ax.add_patch(MplPolygon(r_, closed=True, facecolor="#ededed", edgecolor="#d0d0d0", linewidth=0.2))
        tous = np.vstack([np.vstack(v_) for v_ in anneaux_tous.values()])
        ax.set_xlim(tous[:, 0].min() - 600, tous[:, 0].max() + 600)
        ax.set_ylim(tous[:, 1].min() - 600, tous[:, 1].max() + 600)
        ax.set_aspect("equal"); ax.axis("off")

    def carte(ax, col, palette, titre, unite):
        fond(ax)
        v = d[col].to_numpy(float)
        q = np.nanquantile(v, [0, .2, .4, .6, .8, 1])
        for code, x in zip(d.IRIS, v):
            k = int(np.clip(np.searchsorted(q, x, side="right") - 1, 0, 4)) if not np.isnan(x) else None
            for r_ in anneaux[code]:
                ax.add_patch(MplPolygon(r_, closed=True, facecolor=palette[k] if k is not None else "#ffffff",
                                        edgecolor="#777777", linewidth=0.2))
        ax.set_title(titre, fontsize=11, fontweight="bold", loc="left", pad=8)
        ax.legend(handles=[Patch(facecolor=palette[i], label=f"{q[i]:.1f} à {q[i+1]:.1f} {unite}".replace(".", ","))
                           for i in range(5)], loc="lower right", fontsize=7, title="quintiles", title_fontsize=7)

    fig, axes = cf.figure(2, 2, hauteur=6.7, comme=(1, 3))
    carte(axes[0], "part_immigres", ["#f2f0f7", "#cbc9e2", "#9e9ac8", "#756bb1", "#54278f"],
          "a. Part de personnes immigrées (2022)", "%")
    ax = axes[1]
    fond(ax)
    pal = {"cumul": "#7f0000", "pauvreté": "#ef6548", "immigration": "#756bb1", "autres": "#fdf5e6"}
    lab = {"cumul": "tiers supérieur pour les deux", "pauvreté": "tiers supérieur de pauvreté seulement",
           "immigration": "tiers supérieur d'immigration seulement", "autres": "autres IRIS"}
    ctx = dict(zip(o.IRIS, o.contexte))
    for code in d.IRIS:
        c = ctx.get(code)
        for r_ in anneaux[code]:
            ax.add_patch(MplPolygon(r_, closed=True, facecolor=pal.get(c, "#ffffff"), edgecolor="#777777", linewidth=0.2))
    ax.set_title("b. Pauvreté (2021) et immigration (2022) : terciles croisés", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.legend(handles=[Patch(facecolor=pal[k], label=lab[k]) for k in ordre]
              + [Patch(facecolor="#ffffff", edgecolor="#777777", label="taux de pauvreté non diffusé")],
              loc="lower right", fontsize=7)
    carte(axes[2], "ecart_activite_hf", ["#fff5eb", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"],
          "c. Écart de taux d'activité hommes - femmes, 15-64 ans (2022)", "pts")
    fig.suptitle("Marseille à l'IRIS : contextes d'exposition croisée (origine migratoire, pauvreté, genre)",
                 fontsize=15, fontweight="bold")
    fig.text(0.01, 0.005, "Sources : Insee, recensement de la population 2022 (bases infracommunales « population » et « activité des résidents ») ; "
                          "Insee, Filosofi 2021 (taux de pauvreté par IRIS) ; IGN, contours IRIS 2026. "
                          f"Calculs et cartographie : {AUTEUR}.", fontsize=8, color="#555555")
    cf.finaliser(fig, largeur_origine=21)
    fig.savefig(FIG / "intersection_contextes.png", dpi=300)
    plt.close(fig)

    fr = lambda v, n=1: f"{v:,.{n}f}".replace(",", " ").replace(".", ",").replace("-", "−")
    lig_a = "\n".join(f"| {r.indicateur} | {r.n_IRIS} | {fr(r.minimum)} | {fr(r.mediane)} | {fr(r.maximum)} | {fr(r.I_Moran, 3)} | "
                      f"{'< 0,001' if r.p < 0.001 else fr(r.p, 3)} |" for _, r in autoc.iterrows())
    lig_t = "\n".join(f"| {lab[k]} | {int(r.IRIS)} | {fr(r.part_population)} | {fr(r.part_immigres_ville)} | {fr(r.part_pauvres_ville)} | "
                      f"{fr(r.part_immigres_dans_type)} | {fr(r.taux_pauvrete_type)} | {fr(r.part_pop_en_qpv)} | {fr(r.ecart_activite_hf)} |"
                      for k, r in typ.iterrows())
    c = corr
    rapport = f"""# Contextes d'exposition croisée à l'IRIS : origine migratoire, pauvreté et genre

Généré par `src/intersection_contextes.py`. Sources : Insee, recensement de la population 2022 (bases infracommunales
« population » et « activité des résidents ») ; Insee, Filosofi 2021 (taux de pauvreté par IRIS) ; IGN, contours IRIS 2026 ;
Office de tourisme de Marseille (2026) et inventaire des lieux LGBTQIA+ de l'autrice. {len(d)} IRIS d'habitat de plus de 200 habitant·es, dont {int(obs.sum())} au taux de
pauvreté diffusé. Calculs : {AUTEUR}. L'origine migratoire est une catégorie statistique (personne née étrangère à
l'étranger) : elle ne mesure ni la racialisation ni l'expérience du racisme. Le module décrit des contextes, non des personnes.

## 1. Distribution et autocorrélation spatiale

| Indicateur | IRIS | Minimum | Médiane | Maximum | I de Moran | p |
|---|---|---|---|---|---|---|
{lig_a}

*Contiguïté par côté ou sommet, standardisée en ligne ; {NPERM} permutations. Source : voir l'en-tête.*

Pauvreté et immigration se superposent : corrélation de rang ρ = {fr(c['taux_pauvrete__part_immigres']['rho'], 2)}
(n = {c['taux_pauvrete__part_immigres']['n']}), et I de Moran bivarié = {fr(I_b, 3)} (p = {fr(p_b, 3)}) : un IRIS pauvre est
entouré d'IRIS où la part de personnes immigrées est élevée. L'écart d'activité entre hommes et femmes suit la même
géographie (ρ = {fr(c['taux_pauvrete__ecart_activite_hf']['rho'], 2)} avec la pauvreté, {fr(c['part_immigres__ecart_activite_hf']['rho'], 2)}
avec l'immigration). Pour l'ensemble de ces IRIS, il atteint {fr(tot_act)} points.

## 2. Typologie des contextes (terciles croisés)

Seuils du tiers supérieur : taux de pauvreté de {fr(seuils['pauvrete_T3'])} % ; part de personnes immigrées de {fr(seuils['immigres_T3'])} %.

| Contexte | IRIS | Population (% du champ) | Personnes immigrées (% du champ) | Personnes pauvres (% du champ) | Part d'immigré·es dans le contexte (%) | Taux de pauvreté (%) | Population en QPV (%) | Écart d'activité H − F (points) |
|---|---|---|---|---|---|---|---|---|
{lig_t}

*Champ : IRIS au taux de pauvreté diffusé. Personnes pauvres : taux × population des ménages 2022. Population en QPV : clé
« individus du carreau » de l'interpolation (module `qpv_interpolation.py`). Source : voir l'en-tête.*

Dans les contextes de cumul, {fr(cumul_hors_qpv, 0)} habitant·es vivent hors des quartiers prioritaires.

## 3. Distance aux lieux LGBTQIA+

Distance moyenne au lieu LGBTQIA+ recensé le plus proche : {fr(acces['immigres_km'], 2)} km pour les personnes immigrées,
{fr(acces['non_immigres_km'], 2)} km pour les autres ; plus de 5 km : {fr(acces['immigres_plus_5km_pct'])} % contre
{fr(acces['non_immigres_plus_5km_pct'])} %. Contextes de cumul : {fr(acces['cumul_km'], 2)} km ; autres IRIS : {fr(acces['autres_km'], 2)} km.
Les lieux sont placés au centre de gravité des ménages de leur arrondissement (imprécision de l'ordre du kilomètre).

## Limites

Indicateurs agrégés (erreur écologique) ; immigration ≠ racialisation ; millésimes différents (Filosofi 2021, recensement 2022) ;
seuils par terciles conventionnels ; IRIS au taux non diffusé exclus de la typologie.
"""
    (OUT / "rapport_intersection_contextes.md").write_text(rapport, encoding="utf-8")
    print(rapport)


if __name__ == "__main__":
    main()
