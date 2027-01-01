#!/usr/bin/env python3
"""Ventes de logements à Marseille à partir des fichiers annuels des demandes de valeurs foncières géolocalisées.
Usage : python extraire_ventes.py sortie.csv full_2021.csv.gz full_2022.csv.gz ...
Fichiers : https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres-geolocalisees/
Une mutation est gardée si elle porte sur un seul logement (maison ou appartement), sans local commercial, avec un prix,
une surface et des coordonnées. Le fichier obtenu décrit des ventes une à une : il ne doit pas être redistribué ; seuls
les prix agrégés par IRIS le sont. Le fichier de travail de la thèse a été constitué dans un navigateur selon la même règle ;
ce script en est la transcription.      Linda Ben Rais (2026)."""
import sys
import pandas as pd

COL = ["id_mutation", "date_mutation", "nature_mutation", "valeur_fonciere", "code_commune", "type_local", "surface_reelle_bati", "nombre_pieces_principales", "longitude", "latitude"]
sortie, fichiers = sys.argv[1], sys.argv[2:]
d = pd.concat([m[m.code_commune.str.match(r"132(0[1-9]|1[0-6])$")] for f in fichiers for m in pd.read_csv(f, usecols=COL, dtype={"code_commune": str}, chunksize=500_000)])
d = d[d.nature_mutation.isin(["Vente", "Vente en l'état futur d'achèvement"])]
g = d.groupby("id_mutation"); n_log = d.type_local.isin(["Maison", "Appartement"]).groupby(d.id_mutation).sum(); n_com = d.type_local.str.contains("commercial", na=False).groupby(d.id_mutation).sum()
seul = n_log.index[(n_log == 1) & (n_com == 0)]
q = d[d.id_mutation.isin(seul) & d.type_local.isin(["Maison", "Appartement"])].dropna(subset=["valeur_fonciere", "surface_reelle_bati", "longitude", "latitude"])
pd.DataFrame({"mois": q.date_mutation.str[:7], "vefa": (q.nature_mutation != "Vente").astype(int), "type": q.type_local.str[0], "prix": q.valeur_fonciere, "surface": q.surface_reelle_bati,
              "pieces": q.nombre_pieces_principales, "lon": q.longitude.round(5), "lat": q.latitude.round(5), "com": q.code_commune}).to_csv(sortie, sep=";", index=False)
