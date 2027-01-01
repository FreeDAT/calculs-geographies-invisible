#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyses multivariées sur les trois terrains.

Quatre méthodes, appliquées là où les données le permettent réellement :

1. Analyse en composantes principales (décomposition en valeurs singulières sur
   données centrées réduites), pour Stockholm (11 districts, 7 variables) et
   Casablanca (16 arrondissements, 5 variables).
2. Classification ascendante hiérarchique (critère de Ward) et typologie.
3. Analyse de variance entre classes, complétée par un test de Kruskal-Wallis,
   les effectifs étant trop faibles pour se fier à la seule normalité.
4. Analyse de covariance et comparaison de modèles pour Marseille : la
   proposition P1 du cadre théorique oppose un modèle de gradient à un modèle de
   seuil. Le départage se fait par critère d'information corrigé, et le facteur
   de seuil est défini par la partition administrative usuelle (quartiers nord,
   13e à 16e), extérieure aux données de pauvreté, afin d'éviter toute
   circularité avec les grappes déjà calculées à partir de ces mêmes données.

Usage : python src/multivarie.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import charte_figures as cf
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_indicateurs import OUT, FIG, RAW, SEED, franciser  # noqa: E402

QUARTIERS_NORD = {"13213", "13214", "13215", "13216"}


# ------------------------------------------------------------------------ ACP
def acp(X, noms_var):
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    inertie = s ** 2 / (s ** 2).sum()
    scores = U * s
    charges = Vt.T * s / np.sqrt(len(Z) - 1)
    return {"scores": scores, "charges": charges, "inertie": inertie, "variables": noms_var, "Z": Z}


def classification(Z, k):
    liens = linkage(Z, method="ward")
    return liens, fcluster(liens, k, criterion="maxclust")


def anova_par_variable(df, variables, classes):
    lignes = []
    for v in variables:
        groupes = [df.loc[classes == c, v].to_numpy(float) for c in np.unique(classes)]
        groupes = [g for g in groupes if len(g) > 1]
        if len(groupes) < 2:
            continue
        F, p = stats.f_oneway(*groupes)
        H, pk = stats.kruskal(*groupes)
        lignes.append({"variable": v, "F": F, "p_anova": p, "H_kruskal": H, "p_kruskal": pk})
    return pd.DataFrame(lignes)


# -------------------------------------------------------- ANCOVA et modèles
def mco(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    scr = float(res @ res)
    return beta, scr


def aicc(scr, n, k):
    a = n * np.log(scr / n) + 2 * k
    return a + (2 * k * (k + 1)) / max(n - k - 1, 1)


def test_fisher(scr_r, scr_c, n, k_r, k_c):
    F = ((scr_r - scr_c) / (k_c - k_r)) / (scr_c / (n - k_c))
    return F, 1 - stats.f.cdf(F, k_c - k_r, n - k_c)


def main():
    rng = np.random.default_rng(SEED)
    FIG.mkdir(parents=True, exist_ok=True)
    rapport = ["# Analyses multivariées\n",
               "Généré par `src/multivarie.py`. Les effectifs (11, 16 et 16 unités) imposent de lire ces résultats "
               "comme une exploration structurée, non comme des tests confirmatoires.\n"]

    # ---------------------------------------------------------- Stockholm
    s = pd.read_csv(RAW / "stockholm_stadsdelsomraden_2024.csv")
    ue = s.utrikes_fodd + s.inrikes_2_utl_foraldrar
    sth = pd.DataFrame({
        "part_origine_etrangere": 100 * ue / s.pop_2024,
        "part_afrique_moyen_orient": 100 * (s.orig_afrique + s.orig_turquie_irak_iran_liban_syrie) / s.pop_2024,
        "part_europe_am_nord": 100 * (s.orig_norden + s.orig_europe_am_nord) / s.pop_2024,
        "aide_sociale": s.aide_sociale_pct, "chomage": s.chomage_ouvert_pct,
        "croissance": 100 * (s.pop_2024 / s.pop_2023 - 1), "population_log": np.log(s.pop_2024)})
    sth.index = s.stadsdelsomrade
    a_s = acp(sth.to_numpy(float), list(sth.columns))
    liens_s, cl_s = classification(a_s["Z"], 3)
    anova_s = anova_par_variable(sth.assign(classe=cl_s), list(sth.columns), cl_s)
    rapport.append(f"""## Stockholm : 11 districts, 7 variables

Les deux premiers axes de l'analyse en composantes principales portent {100 * a_s['inertie'][:2].sum():.1f} % de
l'inertie totale ({100 * a_s['inertie'][0]:.1f} % et {100 * a_s['inertie'][1]:.1f} %). Le premier axe oppose les
districts à forte part d'origine extra-européenne, de chômage et d'aide sociale aux districts d'origine européenne
et de faible recours : c'est l'axe de la division socio-ethnique, qui structure à lui seul l'essentiel de la
variance. Le second axe sépare la croissance démographique et la taille des districts, c'est-à-dire une dynamique
plutôt qu'un état.

La classification ascendante hiérarchique dégage trois classes :
""" + "\n".join(f"- classe {c} : " + ", ".join(sth.index[cl_s == c]) for c in np.unique(cl_s)) + f"""

L'analyse de variance confirme que ces classes se distinguent sur les variables d'origine et de précarité, le test
de Kruskal-Wallis donnant les mêmes conclusions malgré des effectifs de trois à cinq unités par classe :

| Variable | F | p (ANOVA) | p (Kruskal-Wallis) |
|---|---|---|---|
""" + "\n".join(f"| {r.variable} | {r.F:.2f} | {r.p_anova:.4f} | {r.p_kruskal:.4f} |" for _, r in anova_s.iterrows()))

    # ---------------------------------------------------------- Casablanca
    c = pd.read_csv(RAW / "casablanca_arrondissements.csv")
    casa = pd.DataFrame({
        "croissance_2014_2024": 100 * (c.population_2024 / c.population_2014 - 1),
        "taille_menages": c.population_2014 / c.menages_2014,
        "part_etrangers": 100 * c.etrangers_2014 / c.population_2014,
        "poids_demographique": 100 * c.population_2024 / c.population_2024.sum(),
        "population_log": np.log(c.population_2014)})
    casa.index = c.arrondissement
    a_c = acp(casa.to_numpy(float), list(casa.columns))
    liens_c, cl_c = classification(a_c["Z"], 3)
    anova_c = anova_par_variable(casa, list(casa.columns), cl_c)
    rapport.append(f"""## Casablanca : 16 arrondissements, 5 variables

Les deux premiers axes portent {100 * a_c['inertie'][:2].sum():.1f} % de l'inertie. Le premier oppose les
arrondissements internationalisés, à petits ménages et en perte de population, aux arrondissements populaires à
grands ménages et en croissance : l'axe résume donc la recomposition démographique décrite au chapitre 3, et
confirme qu'elle n'est pas un phénomène dispersé mais une structure.

Typologie en trois classes :
""" + "\n".join(f"- classe {c_} : " + ", ".join(casa.index[cl_c == c_]) for c_ in np.unique(cl_c)) + f"""

| Variable | F | p (ANOVA) | p (Kruskal-Wallis) |
|---|---|---|---|
""" + "\n".join(f"| {r.variable} | {r.F:.2f} | {r.p_anova:.4f} | {r.p_kruskal:.4f} |" for _, r in anova_c.iterrows()))

    # ------------------------------------- Marseille : seuil contre gradient
    arr = pd.read_csv(OUT / "indicateurs_arrondissements.csv", dtype={"code_insee": str})
    d = arr[arr.statut.isin(["officiel", "estime_iris"])].reset_index(drop=True)
    y = d.taux_pauvrete_pct.to_numpy(float)
    lat = (d.lat_centroide - d.lat_centroide.mean()).to_numpy(float) * 111
    nord = d.code_insee.isin(QUARTIERS_NORD).to_numpy(float)
    dens = ((d.densite_pop_fiscale_km2 - d.densite_pop_fiscale_km2.mean()) /
            d.densite_pop_fiscale_km2.std(ddof=1)).to_numpy(float)
    n = len(y)
    un = np.ones(n)
    modeles = {
        "constante": np.column_stack([un]),
        "gradient (latitude)": np.column_stack([un, lat]),
        "seuil (quartiers nord)": np.column_stack([un, nord]),
        "seuil + densité (ANCOVA)": np.column_stack([un, nord, dens]),
        "seuil + gradient": np.column_stack([un, nord, lat])}
    res = []
    for nom, X in modeles.items():
        beta, scr = mco(y, X)
        r2 = 1 - scr / ((y - y.mean()) ** 2).sum()
        res.append({"modèle": nom, "paramètres": X.shape[1], "R2": r2, "AICc": aicc(scr, n, X.shape[1] + 1), "SCR": scr})
    res = pd.DataFrame(res).sort_values("AICc")
    scr = dict(zip(res["modèle"], res.SCR))
    F_anc, p_anc = test_fisher(scr["seuil (quartiers nord)"], scr["seuil + densité (ANCOVA)"], n, 2, 3)
    F_grad, p_grad = test_fisher(scr["seuil (quartiers nord)"], scr["seuil + gradient"], n, 2, 3)
    beta_seuil, _ = mco(y, modeles["seuil (quartiers nord)"])
    res.round(3).to_csv(OUT / "multivarie_modeles_marseille.csv", index=False, encoding="utf-8")
    meilleur = res.iloc[0]["modèle"]
    aic = res.set_index("modèle").AICc
    ecart = aic["seuil (quartiers nord)"] - aic["gradient (latitude)"]
    verdict = ("le seuil administratif l'emporte" if ecart < -2 else
               "le gradient l'emporte" if ecart > 2 else "les deux modèles sont indiscernables")
    r2_n = res.set_index("modèle").R2
    rapport.append(f"""## Marseille : la proposition P1 mise à l'épreuve, et démentie

La proposition P1 oppose un modèle de gradient continu à un modèle de seuil. Le facteur de seuil retenu est la
partition administrative usuelle des quartiers nord (13e à 16e arrondissements), extérieure aux données de
pauvreté : utiliser les grappes calculées à partir de ces mêmes données reviendrait à tester une hypothèse avec la
variable qui a servi à la construire.

| Modèle | Paramètres | R² | AICc |
|---|---|---|---|
""" + "\n".join(f"| {r['modèle']} | {int(r['paramètres'])} | {r.R2:.3f} | {r.AICc:.1f} |" for _, r in res.iterrows()) + f"""

Le résultat va contre l'hypothèse : {verdict}. Le modèle retenu est « {meilleur} », et l'écart d'AICc en faveur du
gradient atteint {ecart:.1f} points. Le modèle de seuil n'explique que {100 * r2_n['seuil (quartiers nord)']:.0f} %
de la variance, contre {100 * r2_n['gradient (latitude)']:.0f} % pour la latitude, et fait même moins bien que le
modèle constant une fois pénalisé le nombre de paramètres. Ajouter la latitude au modèle de seuil améliore
significativement l'ajustement (F = {F_grad:.2f}, p = {p_grad:.3f}) : la position continue apporte une information
que l'appartenance administrative ne contient pas.

L'explication tient à la géographie réelle de la pauvreté marseillaise, et elle est instructive. Les
arrondissements les plus pauvres ne sont pas les quartiers nord au sens administratif : le 3e, le 2e et le 1er
sont des arrondissements centraux, et le 16e, pourtant classé au nord, affiche un taux modéré. La catégorie
« quartiers nord », omniprésente dans le discours public comme dans la littérature, est donc un mauvais prédicteur
de la géographie de la pauvreté. C'est un résultat en soi, et il invite à la prudence chaque fois que cette
catégorie est mobilisée comme équivalent d'un niveau de pauvreté.

L'analyse de covariance ajoute la densité comme covariable au modèle de seuil : l'apport n'est pas significatif
(F = {F_anc:.2f}, p = {p_anc:.3f}), ce qui confirme par une autre voie que la pauvreté marseillaise n'est pas un
effet de densité.

Conséquence pour le cadre théorique : P1, telle qu'elle est formulée, n'est pas soutenue par ces données lorsque
le seuil est défini a priori par la partition administrative. Deux lectures restent ouvertes, et devront être
départagées à l'IRIS. Soit la structure est effectivement continue, et P1 doit être abandonnée au profit d'un
modèle de gradient. Soit un seuil existe mais ne coïncide pas avec la frontière administrative, auquel cas sa
position doit être estimée plutôt que postulée, par exemple par une recherche de point de rupture sur un nombre
d'unités suffisant. Ce que ces seize arrondissements établissent avec certitude, c'est seulement que la
frontière communément invoquée n'est pas celle qui organise la pauvreté.""")

    # ------------------------------------------------------------- Figures
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 7.4))
    for ax, a, titre, etiquettes in ((axes[0, 0], a_s, "a. Stockholm : plan factoriel", sth.index),
                                     (axes[1, 0], a_c, "c. Casablanca : plan factoriel", casa.index)):
        cl = cl_s if a is a_s else cl_c
        for k in np.unique(cl):
            m = cl == k
            ax.scatter(a["scores"][m, 0], a["scores"][m, 1], s=70, edgecolor="black", linewidth=0.5,
                       label=({1: "neuf autres districts", 2: "Järva", 3: "Skärholmen"} if a is a_s else {1: "périphérie : hausse ou faible baisse", 2: "centre-ouest : plus d'étranger·es", 3: "population en nette baisse"})[k], zorder=3)
        for i, nom in enumerate(etiquettes):
            ax.annotate(nom, (a["scores"][i, 0], a["scores"][i, 1]), xytext=(5, 4),
                        textcoords="offset points", fontsize=7.5)
        ytx = {}                                                  # étiquettes des variables écartées verticalement quand elles se touchent
        for cote in (-1, 1):
            js = sorted((j for j in range(len(a["variables"])) if np.sign(a["charges"][j, 0]) == cote), key=lambda j: a["charges"][j, 1])
            bas = -9
            for j in js:
                bas = max(a["charges"][j, 1] * 2.2, bas + .2); ytx[j] = bas
        for j, v in enumerate(a["variables"]):
            ax.arrow(0, 0, a["charges"][j, 0] * 2, a["charges"][j, 1] * 2, color="#a50f15", alpha=0.65,
                     head_width=0.08, length_includes_head=True, zorder=2)
            ax.text(a["charges"][j, 0] * 2.2, ytx[j], v.replace("_", " ").replace("etrang", "étrang").replace("menages", "ménages").replace("demographique", "démographique").replace("europe am nord", "Europe et Am. du Nord").replace("afrique moyen orient", "Afrique et Moyen-Orient").replace("population log", "population (log)").replace("chomage", "chômage").replace("étrangere", "étrangère"), color="#a50f15",
                    fontsize=7.5, ha="center")
        ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
        ax.set_xlabel(f"axe 1 ({100 * a['inertie'][0]:.0f} % de l'inertie)")
        ax.set_ylabel(f"axe 2 ({100 * a['inertie'][1]:.0f} %)")
        ax.set_title(titre, fontsize=11, fontweight="bold")
        if a is a_s:
            ax.set_ylim(-3.4, 2.3)
        else:
            ax.set_ylim(-1.9, 3.7)
        ax.legend(fontsize=7, loc="lower left" if a is a_s else "upper left", markerscale=.6)
        franciser(ax)

    for ax, liens, etiquettes, titre in ((axes[0, 1], liens_s, list(sth.index), "b. Stockholm : classification"),
                                         (axes[1, 1], liens_c, list(casa.index), "d. Casablanca : classification")):
        dendrogram(liens, labels=etiquettes, ax=ax, color_threshold=None, leaf_font_size=8)
        ax.set_title(titre, fontsize=11, fontweight="bold")
        ax.set_ylabel("distance de Ward")
        ax.tick_params(axis="x", rotation=90)

    cf.compacter(fig, 0.72, mini=5.5)
    fig.text(0.01, 0.005, "Sources : Stockholms stad et SCB 2024 ; HCP, RGPH 2014 et 2024. Calculs : Linda Ben Rais (2026).",
             fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG / "planche_multivariee.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ordre = np.argsort(lat)
    ax.scatter(lat, y, s=60, c=["#a50f15" if v else "#2c7bb6" for v in nord], edgecolor="black", linewidth=0.4, zorder=3)
    for i, nom in enumerate(d.arrondissement):
        ax.annotate(nom, (lat[i], y[i]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    b_lat, _ = mco(y, modeles["gradient (latitude)"])
    ax.plot(lat[ordre], (modeles["gradient (latitude)"] @ b_lat)[ordre], color="#2c7bb6", lw=1.4,
            label=f"gradient : R² = {res.set_index('modèle').loc['gradient (latitude)', 'R2']:.2f}")
    for v, coul in ((0, "#2c7bb6"), (1, "#a50f15")):
        m = nord == v
        ax.hlines(beta_seuil[0] + beta_seuil[1] * v, lat[m].min(), lat[m].max(), color=coul, lw=2.4, ls="--")
    ax.plot([], [], color="#a50f15", lw=2.4, ls="--",
            label=f"seuil : R² = {res.set_index('modèle').loc['seuil (quartiers nord)', 'R2']:.2f}")
    ax.set_xlabel("Position nord-sud du centroïde (km, centrée)")
    ax.set_ylabel("Taux de pauvreté 2021 (%)")
    ax.legend(fontsize=8)
    franciser(ax)
    fig.text(0.01, 0.01, "Source : Insee, Filosofi 2021. Calculs : Linda Ben Rais (2026).", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "marseille_seuil_vs_gradient.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    texte = re.sub(r"(?<=\d)\.(?=\d)", ",", "\n\n".join(rapport) + "\n")
    (OUT / "rapport_multivarie.md").write_text(texte, encoding="utf-8")
    print(texte)


if __name__ == "__main__":
    main()
