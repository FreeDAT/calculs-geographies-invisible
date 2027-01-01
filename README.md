# Calculs publics de la thèse « Géographies de l'invisible »

Linda Ben Rais (2026), UMR ESO (CNRS), Université d'Angers.

Ce dépôt rejoue les calculs de la thèse qui reposent sur des données publiques redistribuables, pour Marseille. Il ne contient aucune donnée d'enquête, d'entretien ou de testing. L'atlas reprend le texte des annexes 5.4 et 5.5 de la thèse.

## Utilisation

    pip install -r requirements.txt
    python lancer.py

Les résultats s'écrivent dans `outputs/`. L'ordre des modules est fixé dans `lancer.py`.

## Contenu

- `data/` : les données. Source, page, licence et empreinte de chaque fichier dans `manifeste_donnees.csv`.
- `src/` : les modules de calcul.
- `collecte/` : comment les fichiers ont été obtenus.
- `atlas/` : « Marseille par les données publiques : un atlas social » (Word et PDF).
- `cartes/` : les quinze planches de l'atlas, avec titre et source. Le titre dit d'abord ce qu'il faut voir, puis ce qui est représenté.

## De la donnée à l'analyse

| Étape | Module | Ce qu'il fait |
|---|---|---|
| Collecte | `collecte/` | extrait les lignes de Marseille des fichiers nationaux |
| Pauvreté et emploi | `taux_publics.py`, `calculs_atlas.py` | agrège les IRIS et confronte le résultat aux taux publiés, grappes, cumul de difficultés, régions contiguës, corrélation locale |
| Base commune | `base_publique.py` | réunit les sources pour les 393 IRIS, écarte les valeurs fragiles, confronte les sources entre elles (`base_iris.csv`, `base_iris_dictionnaire.csv`, `base_controles.csv`) |
| Analyse | `analyse_sociospatiale.py` | prix, trajectoires, accès aux services, écoles et voisinage, ségrégation selon l'échelle, modèles spatiaux, axes et profils (`analyse_*.csv`, `analyse_synthese.json`) |
| Cartes | `figures_*.py` | cartes et graphiques, dans `outputs/figures/` |

## Ce que les résultats ne disent pas

Ils décrivent des lieux, non des personnes. Aucun ne mesure une discrimination, une orientation sexuelle ou une identité de genre.

## Ce qui n'est pas ici

- Les ventes de logements une à une. Seuls figurent les prix agrégés par IRIS, à partir de onze ventes ; `collecte/extraire_ventes.py` permet de reconstituer le fichier à partir de la source.
- Stockholm, Casablanca, le détail de l'emploi et des mobilités à l'IRIS : données sous conditions, ou à reprendre à la source. L'accès aux emplois est fourni sous forme agrégée (`emplois_accessibles_45min_iris.csv`), sans le calcul d'itinéraires.
- `data/raw/references_controle_qualite.csv` est un fichier de remplacement : populations du recensement 2022, sans superficie de référence. Les lignes de contrôle qui comparent les superficies restent vides.

## Lieux LGBTQIA+

`src/ressources_lieux.py` liste neuf lieux ouverts au public, repris pour l'essentiel du guide de l'Office de tourisme et, pour deux d'entre eux, d'un annuaire en ligne ; chaque source est citée dans le module. Le site de l'Office de tourisme de Marseille soumet toute reproduction de son contenu à une autorisation écrite préalable ; seuls le nom et l'adresse des lieux sont repris, sans aucun texte du guide.

## Licences

Code, textes et cartes : tous droits réservés, autorisation préalable de Linda Ben Rais pour toute réutilisation (`LICENCE`). Données : licence de chaque producteur, dans le manifeste (Insee, IGN, ANCT, DGFiP et Etalab, ministère de l'Éducation nationale, Métropole Aix-Marseille-Provence ; contours des arrondissements traités sous ODbL).
