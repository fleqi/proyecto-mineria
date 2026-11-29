"""
Descarga el area quemada MODIS MCD64A1 (v061) desde Google Earth Engine a su resolucion
original (~500 m), guardando la fecha de quema de cada cuadrito quemado.

A diferencia de hito1/scripts/download_mcd64a1.py, que suma el area por celda de 0.1° de
ERA5-Land, aqui no se agrega nada: se pide la banda BurnDate (dia del año en que se quemo el
cuadrito; 0 = no quemado, negativos = sin dato o agua) en la grilla fina de 0.005° alineada con
ERA5-Land (la misma de download_mcd12q1.py) y se guardan solo los cuadritos quemados.

Salida: un Parquet por año en data/mcd64a1_500m/mcd64a1_500m_YYYY.parquet con columnas
latitude, longitude (centro del cuadrito) y fecha (dia de quema). No se recorta a Chile.

Requiere una cuenta de Earth Engine y haber corrido una vez:
    earthengine authenticate
El proyecto de Google Cloud se toma de EE_PROJECT o, si no esta, de las credenciales.
Es resumible: los años ya descargados se saltan (el ultimo año disponible se vuelve a pedir).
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

ROOT = Path(__file__).parent.parent.parent
DEST = ROOT / "data" / "mcd64a1_500m"
COLLECTION_ID = "MODIS/061/MCD64A1"

# misma grilla fina que download_mcd12q1.py
RES = 0.1
LAT_N, LAT_S, LON_W, LON_E = -17.0, -56.0, -76.0, -66.0
LATS = np.round(np.arange(LAT_N, LAT_S - RES / 2, -RES), 1)
LONS = np.round(np.arange(LON_W, LON_E + RES / 2, RES), 1)
SUB = 20
FINA = RES / SUB
GRID_FINA = {
    "dimensions": {"width": len(LONS) * SUB, "height": len(LATS) * SUB},
    "affineTransform": {"scaleX": FINA, "shearX": 0, "translateX": LON_W - RES / 2,
                        "shearY": 0, "scaleY": -FINA, "translateY": LAT_N + RES / 2},
    "crsCode": "EPSG:4326",
}
LAT_FINA = np.round(LAT_N + RES / 2 - FINA * (np.arange(len(LATS) * SUB) + 0.5), 4)
LON_FINA = np.round(LON_W - RES / 2 + FINA * (np.arange(len(LONS) * SUB) + 0.5), 4)
WORKERS = 6  # meses en paralelo

DEST.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("mcd64a1_500m")
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(DEST / "download.log"), logging.StreamHandler()):
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(h)


def fetch_month(col: ee.ImageCollection, month: pd.Period) -> pd.DataFrame:
    """Cuadritos quemados en ese mes: latitude, longitude, fecha."""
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
    bd = arr["BurnDate"]
    iy, ix = np.nonzero(bd > 0)
    fecha = pd.Timestamp(month.year, 1, 1) + pd.to_timedelta(bd[iy, ix].astype(int) - 1, unit="D")
    return pd.DataFrame({"latitude": LAT_FINA[iy].astype(np.float32), "longitude": LON_FINA[ix].astype(np.float32),
                         "fecha": fecha})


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

    ultimo = max(set(meses.year))
    for year in sorted(set(meses.year)):
        out_path = DEST / f"mcd64a1_500m_{year}.parquet"
        if out_path.exists() and year != ultimo:
            log.info("skip existing %s", out_path.name)
            continue
        months = [m for m in meses if m.year == year]
        log.info("requesting %d (%d meses)", year, len(months))
        with ThreadPoolExecutor(WORKERS) as pool:
            df = pd.concat(list(pool.map(lambda m: fetch_month(col, m), months)), ignore_index=True)
        # el BurnDate de un mes puede caer en dias del mes vecino; un cuadrito se cuenta una vez por fecha
        df = df.drop_duplicates().sort_values(["fecha", "latitude", "longitude"]).reset_index(drop=True)
        tmp = out_path.with_suffix(".parquet.part")
        df.to_parquet(tmp, index=False)
        tmp.rename(out_path)
        log.info("done %s (%d cuadritos quemados)", out_path.name, len(df))
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
