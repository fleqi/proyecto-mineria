"""
Descarga la cobertura de suelo MODIS MCD12Q1 (v061, anual, 500 m) desde Google Earth Engine,
en la misma grilla fina de 0.005° que usa download_mcd64a1.py (20 x 20 subceldas por celda
0.1° de ERA5-Land, alineada con ella).

Se usa la banda LC_Type1 (clasificacion IGBP). Las clases que importan para separar quemas
agricolas de incendios forestales son 12 (Croplands) y 14 (Cropland/Natural Vegetation
Mosaics); el resto se guarda igual para poder calcular fracciones de bosque, matorral, etc.
(ver hito3/scripts/preprocesar_landcover.py).

Salida: un NetCDF por año en data/mcd12q1/mcd12q1_YYYY.nc, variable lc (uint8, 0 = sin dato)
con dims (latitude, longitude) en la grilla fina. No se recorta a Chile.

Requiere una cuenta de Earth Engine y haber corrido una vez:
    earthengine authenticate
El proyecto de Google Cloud se toma de EE_PROJECT o, si no esta, de las credenciales.
Es resumible: los años ya descargados se saltan.
"""
import json
import logging
import os
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).parent.parent.parent
DEST = ROOT / "data" / "mcd12q1"
COLLECTION_ID = "MODIS/061/MCD12Q1"
BANDA = "LC_Type1"

# misma grilla que ERA5-Land (centros en multiplos de 0.1°), subdividida como en download_mcd64a1.py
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
LAT_FINA = np.round(LAT_N + RES / 2 - FINA * (np.arange(len(LATS) * SUB) + 0.5), 4)
LON_FINA = np.round(LON_W - RES / 2 + FINA * (np.arange(len(LONS) * SUB) + 0.5), 4)

DEST.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("mcd12q1")
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(DEST / "download.log"), logging.StreamHandler()):
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(h)


def fetch_year(col: ee.ImageCollection, year: int) -> np.ndarray:
    """Clase IGBP de cada subcelda en ese año: (lat fina, lon fina), 0 = sin dato."""
    # vecino mas cercano (el remuestreo por defecto) para no inventar clases intermedias
    img = col.filterDate(f"{year}-01-01", f"{year + 1}-01-01").first().select(BANDA).unmask(0).toUint8()
    for intento in range(5):
        try:
            arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID_FINA})
            break
        except ee.EEException as e:
            if intento == 4:
                raise
            log.info("reintento %d (%s): %s", year, intento + 1, str(e)[:200])
            time.sleep(30 * (intento + 1))
    return arr[BANDA]


def main() -> None:
    project = os.environ.get("EE_PROJECT")
    if not project:
        cred = Path.home() / ".config" / "earthengine" / "credentials"
        project = json.loads(cred.read_text()).get("project") if cred.exists() else None
    if not project:
        raise SystemExit("Falta EE_PROJECT (ID del proyecto de Google Cloud registrado en Earth Engine)")
    ee.Initialize(project=project)

    col = ee.ImageCollection(COLLECTION_ID)
    years = sorted({pd.Timestamp(t, unit="ms").year for t in col.aggregate_array("system:time_start").getInfo()})
    log.info("MCD12Q1 disponible %d a %d (%d años)", years[0], years[-1], len(years))

    for year in years:
        out_path = DEST / f"mcd12q1_{year}.nc"
        if out_path.exists():
            log.info("skip existing %s", out_path.name)
            continue
        log.info("requesting %d", year)
        arr = fetch_year(col, year)
        if not arr.any():
            # el ultimo año puede estar publicado en el catalogo pero sin datos todavia (2025 en nov 2026)
            log.info("%d sin datos en la region, no se guarda", year)
            continue
        ds =xr.Dataset({"lc": (("latitude", "longitude"), arr,
                                {"long_name": "IGBP land cover (LC_Type1)", "flag_values": "1-17, 0 = sin dato"})},
                        coords={"latitude": LAT_FINA, "longitude": LON_FINA},
                        attrs={"source": f"{COLLECTION_ID} {BANDA} (Google Earth Engine), vecino mas cercano a 0.005 deg",
                               "grid": "ERA5-Land 0.1 deg subdividida 20 x 20", "year": year})
        tmp = out_path.with_suffix(".nc.part")
        ds.to_netcdf(tmp, encoding={"lc": {"dtype": "uint8", "zlib": True, "complevel": 4}})
        tmp.rename(out_path)
        n = np.bincount(arr.ravel(), minlength=18)
        log.info("done %s (cultivo %d, mosaico %d subceldas)", out_path.name, n[12], n[14])
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
