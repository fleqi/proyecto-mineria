"""
Agrega la cobertura de suelo MCD12Q1 (descargada con download_mcd12q1.py) a los focos FIRMS y
a los pixeles 0.1° del hito 2, para separar quemas agricolas de incendios forestales.

Año del mapa: para un fuego del año Y se usa el mapa de Y-1 (cobertura ANTES del fuego). Con el
mapa del mismo año, un bosque quemado en enero puede salir como matorral o pradera ese año y la
cobertura quedaria contaminada por el propio incendio. Antes del primer mapa se usa el primero y
despues del ultimo, el ultimo.

Salidas:
1. data/focos_lc.csv: focos.csv + cobertura en el lugar del foco. lc_igbp es la clase de la
   subcelda (~500 m) del foco; frac_* son fracciones en una ventana de 3 x 3 subceldas (~1,5 km),
   porque la huella de un foco MODIS es de 1 km o mas y su posicion tiene error.
2. data/landcover_pixel.csv: una fila por pixel y año, con la fraccion de cada grupo de cobertura
   en la celda 0.1° (400 subceldas). Se une a pixel_dia por (pixel, anio).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).parent.parent.parent
DATA = ROOT / "data"
SRC = DATA / "mcd12q1"

# misma grilla que download_mcd12q1.py
RES, SUB = 0.1, 20
FINA = RES / SUB
LAT_N, LON_W = -17.0, -76.0

# grupos de clases IGBP (LC_Type1); 0 = sin dato, no entra al denominador
GRUPOS = {
    "bosque": [1, 2, 3, 4, 5],
    "matorral": [6, 7],
    "sabana": [8, 9],
    "pradera": [10],
    "cultivo": [12],
    "mosaico": [14],  # Cropland/Natural Vegetation Mosaics: 40-60 % cultivo
    "urbano": [13],
    "otro": [11, 15, 16, 17],
}
VENTANA = 1  # radio en subceldas (3 x 3)


def cargar_mapas() -> dict[int, np.ndarray]:
    mapas = {}
    for f in sorted(SRC.glob("mcd12q1_*.nc")):
        with xr.open_dataset(f) as ds:
            mapas[int(f.stem.split("_")[1])] = ds.lc.values
    if not mapas:
        raise SystemExit(f"No hay mapas en {SRC}; correr antes hito3/scripts/download_mcd12q1.py")
    return mapas


def anio_mapa(anio: np.ndarray, disponibles: list[int]) -> np.ndarray:
    return np.clip(anio - 1, disponibles[0], disponibles[-1])


def fracciones_ventana(lc: np.ndarray, iy: np.ndarray, ix: np.ndarray) -> pd.DataFrame:
    """Fraccion de cada grupo en la ventana alrededor de cada (iy, ix) de la grilla fina."""
    cont = {g: np.zeros(len(iy)) for g in GRUPOS}
    validos = np.zeros(len(iy))
    for dy in range(-VENTANA, VENTANA + 1):
        for dx in range(-VENTANA, VENTANA + 1):
            v = lc[np.clip(iy + dy, 0, lc.shape[0] - 1), np.clip(ix + dx, 0, lc.shape[1] - 1)]
            validos += v > 0
            for g, clases in GRUPOS.items():
                cont[g] += np.isin(v, clases)
    return pd.DataFrame({f"frac_{g}": c / np.maximum(validos, 1) for g, c in cont.items()})


def focos_con_cobertura(mapas: dict[int, np.ndarray]) -> pd.DataFrame:
    focos = pd.read_csv(DATA / "focos.csv", parse_dates=["acq_date"])
    focos["lc_anio"] = anio_mapa(focos.acq_date.dt.year.values, sorted(mapas))
    iy = np.floor((LAT_N + RES / 2 - focos.latitude.values) / FINA).astype(int)
    ix = np.floor((focos.longitude.values - (LON_W - RES / 2)) / FINA).astype(int)
    partes = []
    for anio, idx in focos.groupby("lc_anio").indices.items():
        lc = mapas[anio]
        fr = fracciones_ventana(lc, iy[idx], ix[idx])
        fr.insert(0, "lc_igbp", lc[iy[idx], ix[idx]])
        fr.index = focos.index[idx]
        partes.append(fr)
    return focos.join(pd.concat(partes))


def pixeles_con_cobertura(mapas: dict[int, np.ndarray]) -> pd.DataFrame:
    pix = (pd.concat(pd.read_csv(f, usecols=["pixel", "lat", "lon", "anio"]) for f in sorted(DATA.glob("pixel_dia_*.csv"))))
    pix = pix[pix.pixel >= 0]  # sin las filas CHILE
    anios = np.arange(int(pix.anio.min()), int(pix.anio.max()) + 1)
    pix = pix.drop_duplicates("pixel")
    iy = np.round((LAT_N - pix.lat.values) / RES).astype(int)
    ix = np.round((pix.lon.values - LON_W) / RES).astype(int)

    # fracciones por bloque 20 x 20 de cada mapa (se calcula una vez por mapa, no por año)
    por_mapa = {}
    for anio, lc in mapas.items():
        bloques = lc.reshape(lc.shape[0] // SUB, SUB, lc.shape[1] // SUB, SUB)
        validos = np.maximum((bloques > 0).sum(axis=(1, 3)), 1)
        por_mapa[anio] = pd.DataFrame({f"frac_{g}": np.isin(bloques, clases).sum(axis=(1, 3))[iy, ix] / validos[iy, ix]
                                       for g, clases in GRUPOS.items()}, index=pix.pixel.values)
    filas = []
    for anio, am in zip(anios, anio_mapa(anios, sorted(mapas))):
        df = por_mapa[am].rename_axis("pixel").reset_index()
        df.insert(0, "anio", anio)
        df.insert(2, "lc_anio", am)
        filas.append(df)
    return pd.concat(filas, ignore_index=True)


def main() -> None:
    mapas = cargar_mapas()
    print(f"mapas MCD12Q1: {min(mapas)}-{max(mapas)}")

    focos = focos_con_cobertura(mapas)
    focos.to_csv(DATA / "focos_lc.csv", index=False, float_format="%.4g")
    agri = focos.frac_cultivo + focos.frac_mosaico
    print(f"focos_lc.csv: {len(focos):,} focos | en cultivo o mosaico (clase del punto): "
          f"{focos.lc_igbp.isin([12, 14]).mean():.1%} | ventana con >= 50 % agricola: {(agri >= 0.5).mean():.1%}")

    pix = pixeles_con_cobertura(mapas)
    pix.to_csv(DATA / "landcover_pixel.csv", index=False, float_format="%.4g")
    print(f"landcover_pixel.csv: {len(pix):,} filas ({pix.pixel.nunique():,} píxeles x {pix.anio.nunique()} años)")


if __name__ == "__main__":
    main()
