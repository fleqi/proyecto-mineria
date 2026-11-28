"""
Descarga el area quemada MODIS MCD64A1 (v061, 500 m) desde Google Earth Engine, por dia,
agregada a la misma grilla 0.1° de ERA5-Land (ver download_era5land.py).

MCD64A1 es un producto mensual, pero su banda BurnDate trae el dia del año en que se quemo
cada pixel (0 = no quemado, negativos = sin dato o agua), con una incertidumbre tipica de
pocos dias. Se pide BurnDate en una grilla fina de 0.005° (~500 m, 20 x 20 subceldas por
celda 0.1°, alineada con la grilla de ERA5-Land) y localmente se suma, por dia y celda, el
area de las subceldas quemadas ese dia. Se hace asi porque reduceResolution en Earth Engine
falla por tamaño ("Reprojection output too large").

Salida: un NetCDF por año en data/mcd64a1/mcd64a1_YYYY.nc, variable burned_km2 con dims
(time, latitude, longitude) y un paso por dia. No se recorta a Chile:
la asignacion a regiones se hace en hito2/notebooks/preprocesamiento.ipynb.

Requiere una cuenta de Earth Engine y haber corrido una vez:
    earthengine authenticate
El proyecto de Google Cloud se toma de EE_PROJECT o, si no esta, de las credenciales.
Es resumible: los años ya descargados se saltan (el ultimo año disponible se vuelve a
pedir si estaba incompleto).
"""
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).parent.parent
DEST = ROOT / "data" / "mcd64a1"
COLLECTION_ID = "MODIS/061/MCD64A1"

# misma grilla que ERA5-Land (centros en multiplos de 0.1°)
RES = 0.1
LAT_N, LAT_S, LON_W, LON_E = -17.0, -56.0, -76.0, -66.0
LATS = np.round(np.arange(LAT_N, LAT_S - RES / 2, -RES), 1)
LONS = np.round(np.arange(LON_W, LON_E + RES / 2, RES), 1)
SUB = 20  # subceldas por lado
FINA = RES / SUB
GRID_FINA = {
    "dimensions": {"width": len(LONS) * SUB, "height": len(LATS) * SUB},
    "affineTransform": {"scaleX": FINA, "shearX": 0, "translateX": LON_W - RES / 2,
                        "shearY": 0, "scaleY": -FINA, "translateY": LAT_N + RES / 2},
    "crsCode": "EPSG:4326",
}
# area (km2) de una subcelda segun su latitud
LAT_SUB = LAT_N + RES / 2 - FINA * (np.arange(len(LATS) * SUB) + 0.5)
AREA_SUB = (FINA * 111.32 * np.cos(np.deg2rad(LAT_SUB))) * (FINA * 110.57)
WORKERS = 6  # meses en paralelo

DEST.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("mcd64a1")
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(DEST / "download.log"), logging.StreamHandler()):
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(h)


def fetch_month(col: ee.ImageCollection, month: pd.Period) -> np.ndarray:
    """Area quemada (km2) por dia y celda 0.1° en ese mes: (dias, lat, lon)."""
    img = (col.filterDate(month.start_time.strftime("%Y-%m-%d"), (month + 1).start_time.strftime("%Y-%m-%d"))
           .first().select("BurnDate"))
    for intento in range(5):
        try:
            arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID_FINA})
            break
        except ee.EEException as e:
            if intento == 4:
                raise
            log.info("reintento %s (%s): %s", month, intento + 1, str(e)[:200])
            time.sleep(30 * (intento + 1))
    bd = arr["BurnDate"]  # (lat fina, lon fina)
    iy, ix = np.nonzero(bd > 0)
    dia = bd[iy, ix].astype(int) - month.start_time.dayofyear  # dia dentro del mes, desde 0
    fuera = (dia < 0) | (dia >= month.days_in_month)
    if fuera.any():
        log.info("%s: %d subceldas con BurnDate fuera del mes, se descartan", month, fuera.sum())
    iy, ix, dia = iy[~fuera], ix[~fuera], dia[~fuera]
    ncel = len(LATS) * len(LONS)
    celda = (iy // SUB) * len(LONS) + ix // SUB
    out = np.bincount(dia * ncel + celda, weights=AREA_SUB[iy], minlength=month.days_in_month * ncel)
    return out.reshape(month.days_in_month, len(LATS), len(LONS)).astype(np.float32)


def main() -> None:
    project = os.environ.get("EE_PROJECT")
    if not project:
        cred = Path.home() / ".config" / "earthengine" / "credentials"
        project = json.loads(cred.read_text()).get("project") if cred.exists() else None
    if not project:
        raise SystemExit("Falta EE_PROJECT (ID del proyecto de Google Cloud registrado en Earth Engine)")
    ee.Initialize(project=project)

    col = ee.ImageCollection(COLLECTION_ID)
    t0, t1 = (pd.Timestamp(col.aggregate_min("system:time_start").getInfo(), unit="ms"),
              pd.Timestamp(col.aggregate_max("system:time_start").getInfo(), unit="ms"))
    meses = pd.period_range(t0, t1, freq="M")
    log.info("MCD64A1 disponible %s a %s (%d meses)", meses[0], meses[-1], len(meses))

    for year in sorted(set(meses.year)):
        months = [m for m in meses if m.year == year]
        out_path = DEST / f"mcd64a1_{year}.nc"
        if out_path.exists():
            with xr.open_dataset(out_path) as ds:
                if ds.sizes["time"] == sum(m.days_in_month for m in months):
                    log.info("skip existing %s", out_path.name)
                    continue
        log.info("requesting %d (%d meses)", year, len(months))
        with ThreadPoolExecutor(WORKERS) as pool:
            arr = np.concatenate(list(pool.map(lambda m: fetch_month(col, m), months)))  # (time, lat, lon)
        dias = pd.date_range(months[0].start_time, months[-1].end_time.normalize(), freq="D")
        ds = xr.Dataset({"burned_km2": (("time", "latitude", "longitude"), arr, {"units": "km2"})},
                        coords={"time": dias, "latitude": LATS, "longitude": LONS},
                        attrs={"source": f"{COLLECTION_ID} (Google Earth Engine), area por dia de BurnDate, sumada desde 0.005 deg",
                               "grid": "ERA5-Land 0.1 deg"})
        tmp = out_path.with_suffix(".nc.part")
        ds.to_netcdf(tmp, encoding={"burned_km2": {"dtype": "float32", "zlib": True, "complevel": 4}})
        tmp.rename(out_path)
        log.info("done %s (%.0f km2 quemados en la grilla)", out_path.name, arr.sum())
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
