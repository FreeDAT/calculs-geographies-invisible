#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cartes et graphiques de l'analyse sociospatiale (sorties de analyse_sociospatiale.py).
Usage : python src/figures_sociospatiales.py [dossier]      Réalisation : Linda Ben Rais (2026).
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import figures_taux_publics as f
from figures_taux_publics import plt, Patch, PathPatch, Line2D, pe, gc, OUT, GRIS, ENCRE, trace, fond, couleurs, leg, carres

CREDIT = "Calculs et cartographie : Linda Ben Rais (2026)."
CONT = "contours IRIS IGN et Insee ; IGN, Admin Express 2019."
BLEUS = ["#f1eef6", "#bdc9e1", "#74a9cf", "#2b8cbe", "#045a8d"]
PROF = {1: ("#a50f15", "précarité cumulée"), 2: ("#f4a582", "populaire, à l'écart des emplois"), 3: ("#5e4fa2", "centre dense et diplômé"), 4: ("#92c5de", "peu pauvre et motorisé")}
fr = lambda v, d=1: f"{v:.{d}f}".replace(".", ",").replace("-", "−")  # noqa: E731


def main(dossier):
    dossier = Path(dossier); dossier.mkdir(parents=True, exist_ok=True); F = {}
    ir, arr = gc.lire_iris(), gc.lire_arrondissements()
    b = pd.read_csv(OUT / "analyse_iris.csv", dtype={"IRIS": str, "COM": str}); c = pd.read_csv(OUT / "analyse_carreaux.csv", dtype={"IRIS": str}); R = json.loads((OUT / "analyse_synthese.json").read_text(encoding="utf-8"))
    z = ir.merge(b, left_on="iris", right_on="IRIS", how="left", suffixes=("", "_b"))
    car = gc.carreaux(); g = car.groupby("code_insee").apply(lambda q: pd.Series({"lx": np.average(q.x, weights=q.ind_c), "ly": np.average(q.y, weights=q.ind_c)}), include_groups=False); arr = arr.merge(g, left_on="arr", right_index=True)
    vir = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")); mil = plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))

    def planche(h=4.7, gauche=.64, bas=.3):
        fig = plt.figure(figsize=(6.3, h)); return fig, fig.add_axes([.01, bas, .5, .925 - bas]), fig.add_axes([gauche, bas, .985 - gauche, .9 - bas])

    def deux(h=4.6, bas=.21):
        fig, ax = plt.subplots(1, 2, figsize=(6.3, h)); fig.subplots_adjust(left=.01, right=.99, top=.94, bottom=bas, wspace=.03); return fig, ax

    def finir(fig, nom, source, credit=CREDIT):
        fig.text(.012, .012, f"Sources : {source}\n{credit}", fontsize=6, color="#555555", linespacing=1.35, va="bottom"); fig.savefig(dossier / nom, dpi=300, facecolor="white"); F[nom] = fig

    def carres200(ax, col, bornes, pal, q=None):
        q = c if q is None else q; k = np.clip(np.digitize(q[col], bornes) - 1, 0, len(pal) - 1)
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        ax.add_collection(PatchCollection([Rectangle((x - 100, y - 100), 200, 200) for x, y in zip(q.x, q.y)], facecolor=[pal[i] for i in k], edgecolor="none", zorder=2))

    # 1. prix
    fig, a0, a1 = planche(4.8, .6); B, P = [0, 2000, 2500, 3000, 3750, 4500, 99999], ["#7f3b08", "#d8893a", "#fdd9a0", "#d8daeb", "#8073ac", "#2d004b"]
    couleurs(a0, z, "prix_ajuste", B, P); fond(a0, arr); a0.set_title("a. Prix à logement comparable, 2021-2026")
    leg(a0, carres(P, ["moins de 2 000 €/m²", "2 000 à 2 500", "2 500 à 3 000", "3 000 à 3 750", "3 750 à 4 500", "4 500 et plus"]) + [Patch(fc=GRIS, label="moins de 11 ventes")])
    e = pd.read_csv(OUT / "prix_evolution_arrondissements.csv", dtype={"COM": str}); v = e[e.COM == "13055"].iloc[0]; e = e[e.COM != "13055"].sort_values("evolution").reset_index(drop=True); y = np.arange(16); s = (e.bas > 0) | (e.haut < 0)
    a1.axvspan(v.bas, v.haut, color="#e3e3e3", lw=0); a1.axvline(0, color="#555555", lw=.7); a1.hlines(y, e.bas, e.haut, color=np.where(s, "#2d004b", "#9a9a9a"), lw=1.4); a1.scatter(e.evolution, y, s=17, c=np.where(s, "#2d004b", "#9a9a9a"), zorder=3)
    a1.set_yticks(y, ["1er" if k == "13201" else f"{int(k[-2:])}e" for k in e.COM], fontsize=7); a1.set_xlabel("Évolution nominale (%)"); a1.xaxis.set_major_formatter(vir); a1.set_title("b. De 2021-2022 à 2025-2026")
    a1.legend(handles=[Line2D([], [], marker="o", color="#2d004b", lw=1.4, ms=4, label="différente de zéro"), Line2D([], [], marker="o", color="#9a9a9a", lw=1.4, ms=4, label="non distinguable de zéro"), Patch(fc="#e3e3e3", label="ensemble de la ville")], loc="upper left", bbox_to_anchor=(-.2, -.16), fontsize=6.3)
    finir(fig, "carte_prix_logements.png", "DGFiP, Demandes de valeurs foncières, dans leur version géolocalisée par Etalab (juillet 2021 à juin 2026) ;\n" + CONT)

    # 2. trajectoires
    fig, a0, a1 = planche(4.8, .62); T = {"rattrapage": "#1b7837", "renforcement": "#2166ac", "décrochage": "#b2182b", "ralentissement": "#e08214", "non distinguable": "#e9e9e9"}
    lib = {"rattrapage": "peu diplômé en 2017, hausse plus forte", "renforcement": "déjà diplômé, hausse plus forte", "décrochage": "peu diplômé en 2017, hausse plus faible", "ralentissement": "déjà diplômé, hausse plus faible", "non distinguable": "évolution semblable à celle de la ville"}
    for t in z.itertuples():
        a0.add_patch(PathPatch(trace(t.polys), fc=T.get(t.trajectoire, GRIS), ec="#bdbdbd", lw=.12, zorder=2))
    fond(a0, arr); a0.set_title("a. Trajectoires, 2017-2022"); a0.legend(handles=[Patch(fc=T[k], ec="#777777", lw=.3, label=lib[k]) for k in T] + [Patch(fc=GRIS, ec="#777777", lw=.3, label="non calculé")], loc="upper left", bbox_to_anchor=(0, -.01), fontsize=6.5, labelspacing=.25, handlelength=1.3)
    q = b[b.d_sup.notna()]; vs = R["convergence"]["ville_sup"]
    for k in reversed(T):
        m = q.trajectoire == k; a1.scatter(q.sup17[m], q.d_sup[m], s=9 if k == "non distinguable" else 16, c="#bdbdbd" if k == "non distinguable" else T[k], lw=.2, ec="white")
    a1.axhline(vs[1] - vs[0], color="#333333", lw=.8, ls="--"); a1.axhline(0, color="#999999", lw=.5); a1.text(63, vs[1] - vs[0] + .5, f"ville : +{fr(vs[1] - vs[0])}", fontsize=6.5, ha="right"); a1.set(xlabel="Diplômé·es de niveau bac + 3\net plus en 2017 (%)", ylabel="Évolution 2017-2022 (points)", xlim=(0, 65)); a1.yaxis.set_major_formatter(vir); a1.set_title("b. Selon le niveau de départ")
    finir(fig, "carte_trajectoires_diplomes.png", "Insee, recensements 2017 et 2022, base infracommunale Diplômes et formation ; " + CONT)

    # 3. services
    fig, a0, a1 = planche(4.8, .7); B, G = [0, .001, 40, 70, 100, 140, 1e6], ["#d9d9d9", "#c7e9c0", "#74c476", "#31a354", "#006d2c", "#00351a"]
    hab = c[c.ind >= 1]; carres200(a0, "acc_creches", B, G, hab); fond(a0, arr); a0.set_title("a. Lieux d'accueil du jeune enfant"); leg(a0, carres(G, ["aucun à 1,2 km", "moins de 40", "40 à 70", "70 à 100", "100 à 140", "140 et plus"]))
    ic = R["acces_q5_sur_autres"]; N = {"sport": "gymnases, terrains de jeux", "pharmacies": "pharmacies", "supermarches": "supermarchés", "generalistes": "médecins généralistes", "creches": "accueil du jeune enfant"}
    for i, k in enumerate(["creches", "supermarches", "generalistes", "pharmacies", "sport"]):
        m, lo, hi = ic[k]; col = "#111111" if lo > 1 or hi < 1 else "#9a9a9a"; a1.hlines(i, lo, hi, color=col, lw=1.6); a1.scatter([m], [i], s=24, c=col, zorder=3); a1.text(hi + .04, i, fr(m, 2), fontsize=6.5, va="center")
    a1.axvline(1, color="#555555", lw=.8, ls="--"); a1.set_yticks(range(5), [N[k].replace(" ", "\n", 1) for k in ["creches", "supermarches", "generalistes", "pharmacies", "sport"]], fontsize=6.8); a1.set(ylim=(-.6, 4.6), xlim=(.5, 2.05), xlabel="Accès du cinquième le plus pauvre\nrapporté au reste de la ville"); a1.xaxis.set_major_formatter(vir); a1.set_title("b. Cinq services", loc="left")
    fig.text(.012, .065, "Carte : lieux pour 10 000 enfants de 0 à 3 ans, à moins de 1,2 km à vol d'oiseau, pondérés par la distance.", fontsize=6.3, color=ENCRE)
    finir(fig, "carte_acces_services.png", "Insee, Base permanente des équipements 2025 et Filosofi 2021, carreaux de 200 m ; IGN, Admin Express 2019.")

    # 4. écoles
    fig, a0, a1 = planche(4.8, .62); s = pd.read_csv(OUT / "ecoles_voisinage.csv"); s["x"], s["y"] = gc.laea_vect(s.longitude, s.latitude); pu = s.secteur.str.lower().str.startswith("public")
    z["bl"] = z.pauvrete; couleurs(a0, z, "bl", [0, 15, 30, 45, 101], ["#fafafa", "#e6e6e6", "#cfcfcf", "#adadad"]); fond(a0, arr); B, P = [0, 80, 95, 110, 125, 999], ["#a50026", "#f46d43", "#fee090", "#74add1", "#313695"]
    for m, mk, t in ((pu, "o", 11), (~pu, "^", 17)):
        a0.scatter(s.x[m], s.y[m], s=t, marker=mk, c=[P[i] for i in np.digitize(s.ips[m], B) - 1], ec="#222222", lw=.25, zorder=6)
    a0.set_title("a. Position sociale des écoles, 2024-2025"); leg(a0, [Line2D([], [], marker="o", ls="", mfc=p, mec="#222222", mew=.3, ms=5, label=t) for p, t in zip(P, ["indice inférieur à 80", "80 à 95", "95 à 110", "110 à 125", "125 et plus"])] + [Line2D([], [], marker="^", ls="", mfc="white", mec="#222222", ms=5, label="école privée"), Patch(fc="#adadad", label="IRIS à 45 % de pauvreté ou plus")])
    a1.scatter(s.pauvre_voisinage[pu], s.ips[pu], s=9, c="#0b5cad", alpha=.65, lw=0); a1.scatter(s.pauvre_voisinage[~pu], s.ips[~pu], s=15, marker="^", c="#d95f02", alpha=.85, lw=0); k = R["ecoles"]["coef"]; x = np.array([2, 68]); a1.plot(x, k["constante_25pct"][0] + k["pente_publique"][0] * (x - 25), color="#0b5cad", lw=1.3)
    x2 = np.array([4, 55]); a1.plot(x2, k["constante_25pct"][0] + k["ecart_prive_25pct"][0] + (k["pente_publique"][0] + k["difference_pente"][0]) * (x2 - 25), color="#d95f02", lw=1.3); a1.set(xlabel="Ménages pauvres dans un rayon\nde 600 m (%)", ylabel="Indice de position sociale"); a1.set_title("b. L'école et son voisinage")
    a1.legend(handles=[Line2D([], [], marker="o", color="#0b5cad", ms=4, lw=1.2, label="publique"), Line2D([], [], marker="^", color="#d95f02", ms=4.5, lw=1.2, label="privée sous contrat")], loc="upper right", fontsize=6.5)
    finir(fig, "carte_ecoles_voisinage.png", "ministère de l'Éducation nationale, indices de position sociale des écoles 2024-2025 et annuaire de l'éducation ;\nInsee, Filosofi 2021 (IRIS et carreaux de 200 m) ; " + CONT)

    # 5. échelles de ségrégation
    fig = plt.figure(figsize=(6.3, 6.7)); ax = [fig.add_axes([.01, .465, .485, .47]), fig.add_axes([.505, .465, .485, .47]), fig.add_axes([.1, .12, .87, .24])]; XY = c[["x", "y"]].values; D = np.hypot(XY[:, None, 0] - XY[None, :, 0], XY[:, None, 1] - XY[None, :, 1]); B, P = [0, .1, .2, .3, .45, 2], ["#fff5eb", "#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"]
    for a, r, t in ((ax[0], 250, "a. Voisinage de 250 m"), (ax[1], 2000, "b. Voisinage de 2 km")):
        K = np.where(D < r, (1 - (D / r) ** 2) ** 2, 0); c["loc"] = (K @ c.men_pauv.values) / (K @ c.men.values); carres200(a, "loc", B, P); fond(a, arr); a.set_title(t)
    ax[0].legend(handles=carres(P, ["moins de 10 %", "10 à 20 %", "20 à 30 %", "30 à 45 %", "45 % et plus"]), title="Ménages pauvres dans le voisinage", title_fontsize=6.8, loc="upper left", bbox_to_anchor=(0, .01), ncols=5, fontsize=6.5, columnspacing=1.1, handletextpad=.4)
    S = pd.read_csv(OUT / "segregation_echelles.csv"); i = np.arange(len(S)); ax[2].fill_between(i, S.bas.clip(0), S.haut, color="#fdd0a2", alpha=.6, lw=0); ax[2].plot(i, S.H, marker="o", ms=4, color="#a63603", lw=1.4); ax[2].plot(i, S.H_hasard.clip(0), color="#777777", lw=1, ls="--")
    for u, v in zip(i, S.H):
        ax[2].text(u, v + .012, fr(v, 3), fontsize=6.5, ha="center", path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax[2].set_xticks(i, ["carreau", "250 m", "500 m", "1 km", "2 km", "4 km"]); ax[2].set(ylabel="Indice d'information H", xlabel="Rayon du voisinage", ylim=(0, .155), xlim=(-.3, 5.3)); ax[2].yaxis.set_major_formatter(vir); ax[2].set_title("c. Ce qu'il reste de ségrégation quand le voisinage s'élargit")
    ax[2].legend(handles=[Line2D([], [], marker="o", ms=4, color="#a63603", label="ségrégation observée"), Patch(fc="#fdd0a2", label="intervalle à 95 %"), Line2D([], [], color="#777777", ls="--", label="répartition au hasard")], loc="upper right", fontsize=6.5)
    finir(fig, "carte_segregation_echelles.png", "Insee, Filosofi 2021, carreaux de 200 m ; IGN, Admin Express 2019.")

    # 6. relation prix-pauvreté
    fig, a0, a1 = planche(5.0, .7, .34); B, P = [-99, -20, -15, -10, -5, 99], ["#67001f", "#d6604d", "#f4a582", "#fddbc7", "#d1e5f0"]
    couleurs(a0, z, "gwr_effet", B, P); fond(a0, arr); a0.set_title("a. Écart de prix pour 10 points de pauvreté"); leg(a0, carres(P, ["plus de 20 % de moins", "15 à 20 % de moins", "10 à 15 %", "5 à 10 %", "moins de 5 %"]) + [Patch(fc=GRIS, label="non calculé")])
    t = pd.read_csv(OUT / "prix_modeles_spatiaux.csv"); L = {"pauvrete": "pauvreté", "vacants": "logements vacants", "emplois_45min": "emplois accessibles", "parc_social": "parc social", "ancien": "bâti d'avant 1946"}; st = {"ols": ("#9a9a9a", "s", .2, "sans espace"), "erreur": ("#0b5cad", "o", -.05, "erreurs spatiales"), "decalage": ("#d95f02", "D", -.27, "prix voisins")}
    for m, (col, mk, dy, l) in st.items():
        u = t[t.modele == m].set_index("variable").loc[list(L)[::-1]]; y = np.arange(5) + dy; p = lambda k: 100 * (np.exp(k) - 1)  # noqa: E731
        a1.hlines(y, p(u.coef - 1.96 * u.se), p(u.coef + 1.96 * u.se), color=col, lw=1.2); a1.scatter(p(u.coef), y, s=14, c=col, marker=mk, zorder=3)
    a1.axvline(0, color="#555555", lw=.7); a1.set_yticks(range(5), [k.replace(" ", "\n", 1) for k in list(L.values())[::-1]], fontsize=6.8); a1.set_xlabel("Effet sur le prix d'un\nécart type en plus (%)"); a1.xaxis.set_major_formatter(vir); a1.set_title("b. Trois modèles"); a1.legend(handles=[Line2D([], [], color=k[0], marker=k[1], ms=4, lw=1.2, label=k[3]) for k in st.values()], loc="upper left", bbox_to_anchor=(-.45, -.21), fontsize=6.3, ncols=1)
    finir(fig, "carte_prix_pauvrete.png", "DGFiP, Demandes de valeurs foncières ; Insee, Filosofi 2021, recensement 2022, Sirene ; Insee, d'après SDES, RPLS 2025 ;\nMétropole Aix-Marseille-Provence, GTFS ; " + CONT)

    # 7. profils
    fig, a0, a1 = planche(4.9, .62)
    for t in z.itertuples():
        a0.add_patch(PathPatch(trace(t.polys), fc=GRIS if pd.isna(t.profil) else PROF[int(t.profil)][0], ec="white", lw=.15, zorder=2))
    fond(a0, arr); a0.set_title("a. Quatre profils d'IRIS"); n = b.groupby("profil").size(); a0.legend(handles=[Patch(fc=p, label=f"{l} ({n[k]})") for k, (p, l) in PROF.items()] + [Patch(fc=GRIS, label="non calculé")], loc="upper left", bbox_to_anchor=(0, -.01), fontsize=6.8, labelspacing=.3, handlelength=1.3)
    for k, (p, _) in PROF.items():
        m = b.profil == k; a1.scatter(b.axe1[m], b.axe2[m], s=11, c=p, ec="white", lw=.2)
    a1.axhline(0, color="#999999", lw=.5); a1.axvline(0, color="#999999", lw=.5); a1.set(xlabel="Axe 1 : précarité sociale", ylabel="Axe 2 : densité et proximité"); a1.xaxis.set_major_formatter(vir); a1.yaxis.set_major_formatter(vir); a1.set_title("b. Deux dimensions distinctes")
    finir(fig, "carte_profils_iris.png", "Insee, Filosofi 2021, recensement 2022, BPE 2025, Sirene ; Insee, d'après Cnam et France Travail-Dares ; DGFiP, DVF ;\nministère de l'Éducation nationale ; Métropole Aix-Marseille-Provence, GTFS ; " + CONT)
    return F


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT / "figures")
