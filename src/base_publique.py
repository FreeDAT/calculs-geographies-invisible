#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base maîtresse des 393 IRIS de Marseille : 13 sources publiques réunies, contrôlées et accompagnées de leur fiabilité.
Sorties : base_iris.csv, base_iris_dictionnaire.csv, base_controles.csv.      Calculs : Linda Ben Rais (2026).
"""
import json
import numpy as np
import pandas as pd
import geo_commun as gc
from taux_publics import table_iris

PUB = gc.BASE / "data" / "publiques"
RAW, EXT, OUT = gc.RAW, gc.EXT, gc.OUT
SEED = 20270101


def lire(n):
    d = pd.read_csv(PUB / f"{n}.csv", sep=";", dtype=str)
    c = next(x for x in d if x.upper() in ("IRIS", "CODGEO"))
    d = d.rename(columns={c: "IRIS"}).set_index("IRIS")
    return d.apply(lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce") if s.name not in ("COM", "LAB_IRIS", "TYP_IRIS", "DepCom", "LibCom", "GRD_QUART") else s)


def base():
    D, dico = table_iris().set_index("IRIS"), []
    b = pd.DataFrame(index=D.index)
    def v(nom, serie, lib, source, date, sens=0):
        b[nom] = serie.reindex(b.index) if isinstance(serie, pd.Series) else serie
        dico.append(dict(variable=nom, libelle=lib, source=source, date=date, sens=sens))
    lo = pd.read_csv(RAW / "base-ic-logement-2022_marseille.csv", sep=";", dtype={"IRIS": str, "GRD_QUART": str}).set_index("IRIS")
    b["nom"], b["COM"], b["GRQ"], b["type_iris"] = D.nom, D.COM, lo.GRD_QUART, lo.TYP_IRIS
    di, fa = lire("rp2022_diplomes_iris"), lire("rp2022_familles_iris")
    d17, l17, a17, p17 = (lire(f"rp2017_{x}_iris") for x in ("diplomes", "logement", "activite", "population"))
    caf, cn, rp = lire("caf_2024_iris"), lire("cnam_2024_iris"), lire("rpls_2025_iris")
    RP22, RP17 = "Insee, recensement 2022", "Insee, recensement 2017"
    v("pop", D.P22_POP, "Population", RP22, 2022)
    v("pop17", p17.P17_POP, "Population", RP17, 2017)
    v("pauvrete", D.tp, "Taux de pauvreté (%)", "Insee, Filosofi 2021", 2021, 1)
    f21 = pd.read_csv(RAW / "filosofi_iris_2021_disp_marseille.csv", sep=";", dtype=str); f21["IRIS"] = f21.IRIS.str.zfill(9); f21 = f21.set_index("IRIS")
    v("niveau_vie", pd.to_numeric(f21.DISP_MED21.str.replace(",", "."), errors="coerce"), "Niveau de vie médian (euros par an)", "Insee, Filosofi 2021", 2021, -1)
    for a in (18, 19, 20):
        f = lire(f"filosofi_20{a}_iris"); v(f"pauvrete{a}", f[f"DISP_TP60{a}"], "Taux de pauvreté (%)", f"Insee, Filosofi 20{a}", 2000 + a, 1)
    n = di.P22_NSCOL15P
    v("sans_diplome", 100 * (di.P22_NSCOL15P_DIPLMIN + di.P22_NSCOL15P_BEPC) / n, "Sans diplôme ou niveau brevet, 15 ans et plus non scolarisé·es (%)", RP22, 2022, 1)
    v("sup", 100 * (di.P22_NSCOL15P_SUP34 + di.P22_NSCOL15P_SUP5) / n, "Diplôme de niveau bac + 3 et plus (%)", RP22, 2022, -1)
    v("sup17", 100 * (d17.P17_NSCOL15P_SUP34 + d17.P17_NSCOL15P_SUP5) / d17.P17_NSCOL15P, "Diplôme de niveau bac + 3 et plus (%)", RP17, 2017, -1)
    v("n_dip22", n, "Personnes de 15 ans et plus non scolarisées", RP22, 2022); v("n_dip17", d17.P17_NSCOL15P, "Personnes de 15 ans et plus non scolarisées", RP17, 2017)
    v("chomage", D.chom, "Chômage au sens du recensement, 15 à 64 ans (%)", RP22, 2022, 1)
    v("chomage17", 100 * a17.P17_CHOM1564 / a17.P17_ACT1564, "Chômage au sens du recensement, 15 à 64 ans (%)", RP17, 2017, 1)
    v("actifs", D.actifs, "Actif·ves de 15 à 64 ans", RP22, 2022); v("actifs17", a17.P17_ACT1564, "Actif·ves de 15 à 64 ans", RP17, 2017)
    v("monoparentales", 100 * fa.C22_FAMMONO / fa.C22_FAM, "Familles monoparentales parmi les familles (%)", RP22, 2022, 1)
    v("suroccupation", D.surocc, "Logements suroccupés (%)", RP22, 2022, 1)
    v("hlm", D.hlm, "Résidences principales louées en HLM (%)", RP22, 2022); v("hlm17", 100 * l17.P17_RP_LOCHLMV / l17.P17_RP, "Résidences principales louées en HLM (%)", RP17, 2017)
    v("proprietaires", D.proprio, "Propriétaires occupant·es (%)", RP22, 2022, -1)
    v("sans_voiture", D.sansvoit, "Ménages sans voiture (%)", RP22, 2022, 1)
    v("vacants", 100 * lo.P22_LOGVAC / lo.P22_LOG, "Logements vacants (%)", RP22, 2022); v("vacants17", 100 * l17.P17_LOGVAC / l17.P17_LOG, "Logements vacants (%)", RP17, 2017)
    v("rp", D.rp, "Résidences principales", RP22, 2022); v("rp17", l17.P17_RP, "Résidences principales", RP17, 2017)
    ok = cn.NOTE == 0
    v("c2s", (100 * (cn.C_C2SNP + cn.C_C2SP) / cn.C).where(ok), "Bénéficiaires de la complémentaire santé solidaire parmi les assuré·es du régime général (%)", "Insee, d'après Cnam", 2024, 1)
    v("rsa", (100 * caf.ARSAS / D.rp.reindex(caf.index)).where(caf.NOTE == 0), "Allocataires du RSA socle pour 100 ménages", "Insee, d'après Cnaf (31 décembre 2024) ; ménages du recensement 2022", 2024, 1)
    ft = {}
    for a, src in ((2022, None), (2024, "p"), (2025, None)):
        t = lire("france_travail_2024_iris") if src else pd.read_csv(EXT / f"defm_iris_marseille_{a}.csv", dtype={"CODGEO": str}).rename(columns={"CODGEO": "IRIS"}).set_index("IRIS")
        t["ABC"], t["NOTE"] = pd.to_numeric(t.ABC, errors="coerce"), pd.to_numeric(t.NOTE, errors="coerce")
        v(f"france_travail{str(a)[2:]}", (100 * t.ABC / D.actifs).where((t.NOTE == 0) & (D.actifs >= 200)), "Inscrit·es à France Travail, catégories A, B, C, pour 100 actif·ves de 2022", "Insee, d'après France Travail-Dares, STMT", a, 1)
    v("parc_social", 100 * rp.nbLsPls / lo.P22_LOG, "Logements du parc social (RPLS) pour 100 logements", "Insee, d'après SDES, RPLS (1er janvier 2025)", 2025)
    v("social_avant76", rp.txLsAv49.fillna(0) + rp.txLs49a75.fillna(0), "Parc social construit avant 1976 (%)", "Insee, d'après SDES, RPLS (1er janvier 2025)", 2025)
    b.loc[rp.nbLsPls.reindex(b.index).fillna(0) < 20, "social_avant76"] = np.nan
    v("loyer_social", rp.medLoy.where(rp.nbLsPls >= 20), "Loyer médian du parc social (euros par m²)", "Insee, d'après SDES, RPLS (1er janvier 2025)", 2025)
    f = OUT / "emploi_mobilite_iris.csv"
    e = pd.read_csv(f if f.exists() else EXT / "emplois_accessibles_45min_iris.csv", dtype={"iris": str}).set_index("iris")
    v("emplois_45min", e.emplois_tc_45min / 1000, "Emplois atteignables en 45 minutes de transport en commun (milliers)", "d'après Insee, Sirene, et Métropole Aix-Marseille-Provence, GTFS", 2026, -1)
    b = b.replace([np.inf, -np.inf], np.nan)
    b["habitat"] = (b["pop"] >= 200) & (b.type_iris == "H")
    faible = (b["pop"] < 200)
    b.loc[faible, [x["variable"] for x in dico if x["variable"] not in ("pop", "pop17", "actifs", "actifs17", "rp", "rp17", "n_dip17", "n_dip22")]] = np.nan
    return b, pd.DataFrame(dico)


def controles(b):
    """Confronte les sommes d'IRIS aux valeurs diffusées pour les arrondissements."""
    R = []
    com = pd.read_csv(PUB / "filosofi_2021_communes_pauvrete.csv", sep=";", dtype=str); off = com[com.CODGEO.str.startswith("132")].set_index("CODGEO").TP6021.str.replace(",", ".").astype(float)
    est = pd.read_csv(OUT / "taux_publics_arrondissements.csv", dtype={"code_insee": str}).set_index("code_insee")
    c = est.cale if est.cale_loo.notna().any() else est.estime_brut
    R.append(("Taux du 7e : officiel, estimé avant lecture", off["13207"], c["13207"])); R.append(("Taux du 12e : officiel, estimé avant lecture", off["13212"], c["13212"]))
    anc = pd.read_csv(RAW / "marseille_filosofi_2021.csv", dtype={"code_insee": str}).set_index("code_insee")
    k = anc.statut == "officiel"
    if k.any():
        R.append(("Arrondissements dont le taux employé dans la thèse est celui de l'Insee (sur 14)", 14, int((anc.taux_pauvrete_pct[k] == off[k[k].index]).sum())))
    car = pd.read_csv(PUB / "filosofi_2021_carreaux_200m.csv"); R.append(("Personnes des ménages fiscaux 2021 : commune, somme des carreaux", 773344, round(car.ind.sum())))
    R.append(("Ménages pauvres (%) : taux de personnes pauvres de la commune, part de ménages pauvres des carreaux", 26.0, round(100 * car.men_pauv.sum() / car.men.sum(), 1)))
    R.append(("Population 2022 : recensement diffusé (somme des IRIS), base", round(table_iris().P22_POP.sum()), round(b["pop"].sum())))
    for a, x in (("pauvrete", "c2s"), ("pauvrete", "rsa"), ("france_travail25", "chomage")):
        R.append((f"Corrélation de rang attendue forte : {a} et {x}", np.nan, round(b[[a, x]].corr(method="spearman").iloc[0, 1], 3)))
    return pd.DataFrame(R, columns=["controle", "reference", "obtenu"])


if __name__ == "__main__":
    b, d = base(); d["n"] = [int(b[x].notna().sum()) for x in d.variable]; d["mediane"] = [b[x].median() for x in d.variable]
    b.round(4).to_csv(OUT / "base_iris.csv"); d.round(3).to_csv(OUT / "base_iris_dictionnaire.csv", index=False)
    c = controles(b); c.to_csv(OUT / "base_controles.csv", index=False)
    print(b.habitat.sum(), b.shape); print(d.drop(columns="source").to_string()); print(c.to_string())
