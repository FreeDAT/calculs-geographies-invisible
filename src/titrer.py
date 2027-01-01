#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ajoute à une image son titre complet et sa source, pour qu'elle se lise hors de la thèse.
Dans la thèse, titre et source figurent dans la légende.      Réalisation : Linda Ben Rais (2026).
"""
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont

POLICES = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def plier(d, texte, police, largeur):
    lignes, cours = [], ""
    for mot in texte.split():
        if cours and d.textlength(cours + " " + mot, font=police) > largeur:
            lignes.append(cours); cours = mot
        else:
            cours = (cours + " " + mot).strip()
    return lignes + [cours]


def titrer(image, titre, sortie, source=None):
    im = Image.open(image).convert("RGB"); w, h = im.size; u = w / 6.3 / 72; m = int(9 * u)       # u : pixels par point, image de 16 cm
    gras, normal = (ImageFont.truetype(str(POLICES / f), int(c * u)) for f, c in (("DejaVuSans-Bold.ttf", 9), ("DejaVuSans.ttf", 6)))
    d = ImageDraw.Draw(im); T = plier(d, titre, gras, w - 2 * m); S = plier(d, source, normal, w - 2 * m) if source else []
    ht, hs = int(len(T) * 12.5 * u + 1.4 * m), int(len(S) * 8.5 * u + m) if S else 0
    o = Image.new("RGB", (w, ht + h + hs), "white"); o.paste(im, (0, ht)); d = ImageDraw.Draw(o)
    for i, l in enumerate(T):
        d.text((m, .7 * m + i * 12.5 * u), l, font=gras, fill="#1a1a1a")
    for i, l in enumerate(S):
        d.text((m, ht + h + .3 * m + i * 8.5 * u), l, font=normal, fill="#555555")
    o.save(sortie, dpi=(w / 6.3, w / 6.3), optimize=True)
