#!/usr/bin/env python3
"""Rejoue tous les calculs publics dans l'ordre. Usage : python lancer.py"""
import os
import subprocess
import sys
from pathlib import Path

ORDRE = ["ressources_lieux",
         "taux_publics",
         "calculs_atlas",
         "figures_taux_publics",
         "figures_calculs_atlas",
         "carroyage_marseille",
         "robustesse_carreaux",
         "iris_marseille",
         "iris_multitheme",
         "robustesse_correlations_iris",
         "mobilite_qpv",
         "filosofi_qpv",
         "fractal_marseille",
         "emploi_demandeurs",
         "gravitaire_ligne",
         "pipeline_indicateurs",
         "analyses_avancees",
         "regressions",
         "approfondissement",
         "qpv_interpolation",
         "intersection_contextes",
         "base_publique",
         "analyse_sociospatiale",
         "figures_sociospatiales"]
SRC = Path(__file__).resolve().parent / "src"
(SRC.parent / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
echecs = []
for m in ORDRE:
    env = dict(os.environ, PYTHONPATH=str(SRC), MPLBACKEND="Agg")
    env.pop("PYTHONSAFEPATH", None)
    r = subprocess.run([sys.executable, m + ".py"], cwd=SRC, env=env, capture_output=True, text=True)
    print(f"{m:32s}", "ok" if r.returncode == 0 else "ÉCHEC", flush=True)
    if r.returncode:
        echecs.append(m)
        print(r.stderr[-600:])
sys.exit(1 if echecs else 0)
