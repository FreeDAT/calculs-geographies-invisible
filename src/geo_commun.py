"""Outils géographiques communs aux modules sur l'emploi et la mobilité.

Projection WGS84 vers ETRS89-LAEA (EPSG:3035, celle du carroyage Insee), lecture des IRIS et des
arrondissements, appartenance d'un point à un polygone, centres de gravité résidentiels des IRIS
calculés sur les carreaux de 200 m, écriture de GeoPackage sans bibliothèque externe.

Calculs : Linda Ben Rais (2026).
"""
from pathlib import Path
import json
import math
import sqlite3
import struct
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
EXT = BASE / "data" / "externes"
OUT = BASE / "outputs"
FIG = OUT / "figures"

# ------------------------------------------------------------------ projection LAEA (EPSG:3035)
_a, _f = 6378137.0, 1 / 298.257222101
_e2 = 2 * _f - _f ** 2
_e = math.sqrt(_e2)
_lat0, _lon0 = math.radians(52.0), math.radians(10.0)
_FE, _FN = 4321000.0, 3210000.0


def _q(phi):
    s = math.sin(phi)
    return (1 - _e2) * (s / (1 - _e2 * s * s) - (1 / (2 * _e)) * math.log((1 - _e * s) / (1 + _e * s)))


_qp, _q0 = _q(math.pi / 2), _q(_lat0)
_Rq = _a * math.sqrt(_qp / 2)
_b0 = math.asin(_q0 / _qp)
_D = _a * math.cos(_lat0) / (math.sqrt(1 - _e2 * math.sin(_lat0) ** 2) * _Rq * math.cos(_b0))


def laea(lon, lat):
    """WGS84 vers ETRS89-LAEA (EPSG:3035)."""
    phi, lam = math.radians(lat), math.radians(lon)
    beta = math.asin(_q(phi) / _qp)
    B = _Rq * math.sqrt(2 / (1 + math.sin(_b0) * math.sin(beta) + math.cos(_b0) * math.cos(beta) * math.cos(lam - _lon0)))
    return (_FE + B * _D * math.cos(beta) * math.sin(lam - _lon0),
            _FN + (B / _D) * (math.cos(_b0) * math.sin(beta) - math.sin(_b0) * math.cos(beta) * math.cos(lam - _lon0)))


def laea_vect(lon, lat):
    xy = np.array([laea(a, b) for a, b in zip(np.asarray(lon, float), np.asarray(lat, float))])
    return xy[:, 0], xy[:, 1]


# ------------------------------------------------------------------ géométries
def polygones(geom):
    return [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]


def anneaux_laea(geom):
    return [[np.array([laea(lo, la) for lo, la in ring]) for ring in poly] for poly in polygones(geom)]


def dedans(px, py, polys):
    """Test pair-impair sur tous les anneaux (gère les trous)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    res = np.zeros(len(px), bool)
    for poly in polys:
        for ring in poly:
            x, y = ring[:, 0], ring[:, 1]
            for i in range(len(x) - 1):
                y1, y2 = y[i], y[i + 1]
                if y1 == y2:
                    continue
                cross = (y1 > py) != (y2 > py)
                if cross.any():
                    xi = (x[i + 1] - x[i]) * (py - y1) / (y2 - y1) + x[i]
                    res ^= cross & (px < xi)
    return res


def aire_centroide(polys):
    """Aire (m²) et centroïde surfacique, trous déduits (anneau extérieur positif, trous négatifs)."""
    A = Sx = Sy = 0.0
    for poly in polys:
        for k, ring in enumerate(poly):
            x, y = ring[:, 0], ring[:, 1]
            cr = x[:-1] * y[1:] - x[1:] * y[:-1]
            a = cr.sum() / 2
            if a == 0:
                continue
            cxr, cyr = ((x[:-1] + x[1:]) * cr).sum() / (6 * a), ((y[:-1] + y[1:]) * cr).sum() / (6 * a)
            s = abs(a) if k == 0 else -abs(a)
            A += s
            Sx += s * cxr
            Sy += s * cyr
    return A, Sx / A, Sy / A


def lire_iris():
    """IRIS de Marseille (géographie 2026) projetés en LAEA."""
    g = json.loads((RAW / "iris_marseille_pe_2026.geojson").read_text(encoding="utf-8"))
    rows = []
    for f in g["features"]:
        p = f["properties"]
        polys = anneaux_laea(f["geometry"])
        aire, cx, cy = aire_centroide(polys)
        rows.append({"iris": p["code"], "arr": p["commune"], "nom": p.get("nom"), "type_iris": p.get("type_iris"),
                     "aire_m2": aire, "cx": cx, "cy": cy, "polys": polys, "geom_wgs": f["geometry"]})
    return pd.DataFrame(rows)


def lire_arrondissements():
    g = json.loads((RAW / "marseille_arrondissements_2019_100m.geojson").read_text(encoding="utf-8"))
    rows = []
    for f in g["features"]:
        polys = anneaux_laea(f["geometry"])
        aire, cx, cy = aire_centroide(polys)
        rows.append({"arr": f["properties"]["code"], "nom": f["properties"].get("nom"), "aire_m2": aire, "cx": cx, "cy": cy,
                     "polys": polys, "geom_wgs": f["geometry"]})
    return pd.DataFrame(rows)


def affecter(px, py, zones, cle):
    """Affecte des points (LAEA) aux zones (colonne polys) ; renvoie la clé ou None."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    res = np.full(len(px), None, dtype=object)
    for _, z in zones.iterrows():
        allp = np.vstack([r for p in z.polys for r in p])
        m = (px >= allp[:, 0].min()) & (px <= allp[:, 0].max()) & (py >= allp[:, 1].min()) & (py <= allp[:, 1].max())
        m &= pd.isna(res)
        if m.any():
            idx = np.where(m)[0]
            ok = dedans(px[idx], py[idx], z.polys)
            res[idx[ok]] = z[cle]
    return res


def carreaux():
    """Carreaux de 200 m (Insee, 2010) : centre LAEA, ménages et individus."""
    c = pd.read_csv(RAW / "carreaux_marseille.csv", dtype={"code_insee": str})
    c["x"], c["y"] = c.X * 100 + 100, c.Y * 100 + 100
    return c


def centres_iris_ponderes(iris, car):
    """Centre de gravité résidentiel de chaque IRIS (carreaux pondérés par les individus) ;
    centroïde géométrique à défaut."""
    car = car.copy()
    car["iris"] = affecter(car.x, car.y, iris, "iris")
    g = car.dropna(subset=["iris"]).groupby("iris").apply(
        lambda q: pd.Series({"gx": np.average(q.x, weights=q.ind_c + 1e-9), "gy": np.average(q.y, weights=q.ind_c + 1e-9),
                             "ind_carreaux": q.ind_c.sum()}), include_groups=False)
    out = iris[["iris"]].merge(g, left_on="iris", right_index=True, how="left")
    out["gx"] = out.gx.fillna(iris.cx)
    out["gy"] = out.gy.fillna(iris.cy)
    return out, car


# ------------------------------------------------------------------ GeoPackage minimal
def _wkb_polygones(polys):
    """MultiPolygon WKB (petit-boutiste) à partir de listes d'anneaux numpy (x, y)."""
    out = struct.pack("<BII", 1, 6, len(polys))
    for poly in polys:
        out += struct.pack("<BII", 1, 3, len(poly))
        for ring in poly:
            out += struct.pack("<I", len(ring)) + np.asarray(ring, "<f8").tobytes()
    return out


def _wkb_point(x, y):
    return struct.pack("<BIdd", 1, 1, x, y)


def _wkb_ligne(xy):
    xy = np.asarray(xy, "<f8")
    return struct.pack("<BII", 1, 2, len(xy)) + xy.tobytes()


def _gpkg_geom(wkb, srs, env):
    flags = 0b00000011  # petit-boutiste, enveloppe xy
    return b"GP" + bytes([0, flags]) + struct.pack("<i", srs) + struct.pack("<4d", *env) + wkb


_SRS = {
    4326: ("WGS 84", 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'),
    3035: ("ETRS89-extended / LAEA Europe", 'PROJCS["ETRS89-extended / LAEA Europe",GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Azimuthal_Equal_Area"],PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],UNIT["metre",1]]'),
}


def gpkg_ecrire(chemin, couche, df, geom_type, srs=3035, decrire=""):
    """Écrit (ou ajoute) une couche dans un GeoPackage. df doit contenir une colonne '_geom' :
    liste d'anneaux (MULTIPOLYGON), tuple (x, y) (POINT) ou tableau de points (LINESTRING)."""
    con = sqlite3.connect(chemin)
    cur = con.cursor()
    cur.execute("PRAGMA application_id = 1196444487")
    cur.execute("PRAGMA user_version = 10300")
    cur.execute("""CREATE TABLE IF NOT EXISTS gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY,
                   organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT)""")
    for sid, (nom, wkt) in list(_SRS.items()) + [(-1, ("Undefined cartesian SRS", "undefined")), (0, ("Undefined geographic SRS", "undefined"))]:
        cur.execute("INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
                    (nom, sid, "EPSG" if sid > 0 else "NONE", sid, wkt, None))
    cur.execute("""CREATE TABLE IF NOT EXISTS gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                   identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                   min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                   geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL,
                   CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name))""")
    cur.execute(f'DROP TABLE IF EXISTS "{couche}"')
    cur.execute("DELETE FROM gpkg_contents WHERE table_name=?", (couche,))
    cur.execute("DELETE FROM gpkg_geometry_columns WHERE table_name=?", (couche,))
    attrs = [c for c in df.columns if c != "_geom"]

    def typ(s):
        if pd.api.types.is_integer_dtype(s):
            return "INTEGER"
        if pd.api.types.is_float_dtype(s):
            return "REAL"
        return "TEXT"
    cols = ", ".join(f'"{c}" {typ(df[c])}' for c in attrs)
    cur.execute(f'CREATE TABLE "{couche}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom {geom_type}{", " + cols if cols else ""})')
    gx0 = gy0 = math.inf
    gx1 = gy1 = -math.inf
    for _, r in df.iterrows():
        g = r["_geom"]
        if geom_type == "MULTIPOLYGON":
            allp = np.vstack([ring for p in g for ring in p])
            env = (allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max())
            wkb = _wkb_polygones(g)
        elif geom_type == "POINT":
            env = (g[0], g[0], g[1], g[1])
            wkb = _wkb_point(*g)
        else:
            a = np.asarray(g)
            env = (a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max())
            wkb = _wkb_ligne(a)
        gx0, gx1, gy0, gy1 = min(gx0, env[0]), max(gx1, env[1]), min(gy0, env[2]), max(gy1, env[3])
        vals = []
        for c in attrs:
            v = r[c]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                vals.append(None)
            elif isinstance(v, (np.integer,)):
                vals.append(int(v))
            elif isinstance(v, (np.floating,)):
                vals.append(float(v))
            else:
                vals.append(v if isinstance(v, (int, float)) else str(v))
        ph = ", ".join("?" * (len(attrs) + 1))
        names = ", ".join(["geom"] + [f'"{c}"' for c in attrs])
        cur.execute(f'INSERT INTO "{couche}" ({names}) VALUES ({ph})', [_gpkg_geom(wkb, srs, env)] + vals)
    cur.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?,?)",
                (couche, "features", couche, decrire, gx0, gy0, gx1, gy1, srs))
    cur.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,0,0)", (couche, "geom", geom_type, srs))
    con.commit()
    con.close()


def geojson_ecrire(chemin, df, geom_col="geom_wgs", props=None):
    """GeoJSON en WGS84 à partir d'une colonne de géométries GeoJSON."""
    props = props or [c for c in df.columns if c not in (geom_col, "polys", "_geom")]
    feats = []
    for _, r in df.iterrows():
        pr = {}
        for c in props:
            v = r[c]
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating, float)):
                v = None if math.isnan(v) else round(float(v), 6)
            pr[c] = v
        feats.append({"type": "Feature", "properties": pr, "geometry": r[geom_col]})
    Path(chemin).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ statistiques spatiales
def poids_distance_inverse(x, y, k=6):
    """Matrice de poids des k plus proches voisins, standardisée en ligne."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    np.fill_diagonal(d, np.inf)
    W = np.zeros_like(d)
    idx = np.argsort(d, axis=1)[:, :k]
    for i in range(len(x)):
        W[i, idx[i]] = 1
    W = np.maximum(W, W.T)
    return W / W.sum(1, keepdims=True)


def moran(v, W, nperm=999, seed=20261202):
    v = np.asarray(v, float)
    z = v - v.mean()
    I = len(v) / W.sum() * (z @ W @ z) / (z @ z)
    rng = np.random.default_rng(seed)
    sims = np.array([(lambda zz: len(v) / W.sum() * (zz @ W @ zz) / (zz @ zz))(rng.permutation(z)) for _ in range(nperm)])
    p = (1 + (np.abs(sims - sims.mean()) >= abs(I - sims.mean())).sum()) / (nperm + 1)
    return I, p


def getis_ord(v, W):
    """Gi* (avec l'unité elle-même), en score z."""
    v = np.asarray(v, float)
    n = len(v)
    Wb = (W > 0).astype(float)
    np.fill_diagonal(Wb, 1)
    xb, s = v.mean(), v.std()
    wi = Wb.sum(1)
    num = Wb @ v - xb * wi
    den = s * np.sqrt((n * (Wb ** 2).sum(1) - wi ** 2) / (n - 1))
    return num / den
