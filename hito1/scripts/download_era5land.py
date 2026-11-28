"""
Descarga ERA5-Land diario (0.1°) desde Google Earth Engine para Chile continental,
cubriendo la ventana de las detecciones NASA FIRMS de data/nasafirms.

Fuentes:
  - ECMWF/ERA5_LAND/DAILY_AGGR: agregados diarios ya calculados por Google.
  - ECMWF/ERA5_LAND/HOURLY: para variables que no se pueden sacar del diario
    (velocidad maxima del viento y humedad relativa minima del dia).
El dia es UTC en ambas, igual que acq_date de FIRMS.

Parte en START (antes del inicio de FIRMS) para poder calcular variables
antecedentes, p.ej. precipitacion acumulada de los 90 dias previos.

Salida: un NetCDF por mes en data/era5land/era5land_YYYY_MM.nc con dims
(time, latitude, longitude). Son NaN los pixeles de mar (ERA5-Land es solo tierra)
y los que quedan a mas de BUFFER_PX pixeles de Chile (Argentina, Bolivia).
Se guarda como int16 con scale_factor (xarray lo decodifica solo a float).

Requiere una cuenta de Earth Engine y haber corrido una vez:
    earthengine authenticate
El proyecto de Google Cloud se pasa por la variable de entorno EE_PROJECT.
Es resumible: los meses ya descargados se saltan.
"""
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).parent.parent
DEST = ROOT / "data" / "era5land"
FIRMS_DIR = ROOT / "data" / "nasafirms"

START = date(2000, 1, 1)
WORKERS = 6  # meses en paralelo
NODATA = -9999.0
BUFFER_PX = 2  # margen alrededor del limite de Chile, en pixeles de 0.1° (~20 km)

# Grilla nativa de ERA5-Land (centros en multiplos de 0.1°), Chile continental
RES = 0.1
LAT_N, LAT_S, LON_W, LON_E = -17.0, -56.0, -76.0, -66.0
LATS = np.round(np.arange(LAT_N, LAT_S - RES / 2, -RES), 1)
LONS = np.round(np.arange(LON_W, LON_E + RES / 2, RES), 1)
GRID = {
    "dimensions": {"width": len(LONS), "height": len(LATS)},
    "affineTransform": {"scaleX": RES, "shearX": 0, "translateX": LON_W - RES / 2,
                        "shearY": 0, "scaleY": -RES, "translateY": LAT_N + RES / 2},
    "crsCode": "EPSG:4326",
}

CHILE_ID = "USDOS/LSIB_SIMPLE/2017"
DAILY_ID = "ECMWF/ERA5_LAND/DAILY_AGGR"
HOURLY_ID = "ECMWF/ERA5_LAND/HOURLY"


def k_to_c(img):
    return img.subtract(273.15)


def m_to_mm(img):
    return img.multiply(1000)


def rh(t, td):
    """Humedad relativa (%) desde temperatura y punto de rocio en °C (Magnus)."""
    return (td.multiply(17.625).divide(td.add(243.04)).exp()
            .divide(t.multiply(17.625).divide(t.add(243.04)).exp())
            .multiply(100).min(100))


def wind_speed_max(hourly):
    u = "u_component_of_wind_10m"
    v = "v_component_of_wind_10m"
    return hourly.map(lambda i: i.select(u).hypot(i.select(v))).max()


def rh_min(hourly):
    return hourly.map(lambda i: rh(k_to_c(i.select("temperature_2m")),
                                   k_to_c(i.select("dewpoint_temperature_2m")))).min()


# nombre -> (coleccion, funcion que recibe la coleccion de ese dia y devuelve una imagen de 1 banda,
#            unidades, scale_factor para guardar como int16)
VARIABLES = {
    "t2m_mean": (DAILY_ID, lambda c: k_to_c(c.first().select("temperature_2m")), "degC", 0.01),
    "t2m_min":  (DAILY_ID, lambda c: k_to_c(c.first().select("temperature_2m_min")), "degC", 0.01),
    "t2m_max":  (DAILY_ID, lambda c: k_to_c(c.first().select("temperature_2m_max")), "degC", 0.01),
    "d2m_mean": (DAILY_ID, lambda c: k_to_c(c.first().select("dewpoint_temperature_2m")), "degC", 0.01),
    "tp_sum":   (DAILY_ID, lambda c: m_to_mm(c.first().select("total_precipitation_sum")), "mm", 0.05),
    "u10_mean": (DAILY_ID, lambda c: c.first().select("u_component_of_wind_10m"), "m s-1", 0.01),
    "v10_mean": (DAILY_ID, lambda c: c.first().select("v_component_of_wind_10m"), "m s-1", 0.01),
    "swvl1":    (DAILY_ID, lambda c: c.first().select("volumetric_soil_water_layer_1"), "m3 m-3", 0.0001),
    "ssrd_sum": (DAILY_ID, lambda c: c.first().select("surface_solar_radiation_downwards_sum").divide(1e6), "MJ m-2", 0.01),
    # convencion ECMWF: evaporacion negativa, condensacion positiva
    "e_sum":    (DAILY_ID, lambda c: m_to_mm(c.first().select("total_evaporation_sum")), "mm", 0.01),
    "ws10_max": (HOURLY_ID, wind_speed_max, "m s-1", 0.01),
    "rh_min":   (HOURLY_ID, rh_min, "%", 0.01),
}

# HDF5 (backend de netCDF4) no es thread-safe: escribir en paralelo da segfault
_write_lock = threading.Lock()

DEST.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("era5land")
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(DEST / "download.log"), logging.StreamHandler()):
    h.setFormatter(logging.Formatter("%(asctime)s %(threadName)s %(message)s"))
    log.addHandler(h)


def firms_end() -> date:
    fechas = pd.concat(
        pd.read_csv(f, usecols=["acq_date"])["acq_date"] for f in FIRMS_DIR.glob("*/*.csv")
    )
    return pd.to_datetime(fechas).max().date()


def last_available(collection_id: str) -> date:
    t = ee.ImageCollection(collection_id).sort("system:time_start", False).first().date().millis().getInfo()
    return pd.Timestamp(t, unit="ms").date()


def chile_mask() -> np.ndarray:
    """Mascara booleana (lat, lon) de Chile en la grilla, dilatada BUFFER_PX pixeles.
    Se calcula una vez y se aplica localmente (bufferear el poligono en EE es muy lento)."""
    chile = ee.FeatureCollection(CHILE_ID).filter(ee.Filter.eq("country_na", "Chile"))
    img = ee.Image(0).byte().paint(chile, 1).rename("chile")
    arr = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": GRID})["chile"]
    return binary_dilation(arr.astype(bool), iterations=BUFFER_PX)


def fetch_variable(days: pd.DatetimeIndex, collection_id: str, fn) -> np.ndarray:
    col = ee.ImageCollection(collection_id)
    imgs = [
        fn(col.filterDate(d.strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")))
        .rename(f"d{i:02d}")
        for i, d in enumerate(days)
    ]
    stack = ee.Image(imgs).toFloat().unmask(NODATA)
    for intento in range(5):
        try:
            arr = ee.data.computePixels({"expression": stack, "fileFormat": "NUMPY_NDARRAY", "grid": GRID})
            break
        except ee.EEException as e:
            # 429 / limite de concurrencia o timeouts transitorios: esperar y reintentar
            if intento == 4:
                raise
            log.info("reintento tras error de EE: %s", str(e)[:200])
            time.sleep(30 * (intento + 1))
    out = np.stack([arr[f"d{i:02d}"] for i in range(len(days))])  # (time, lat, lon)
    out[out == NODATA] = np.nan
    return out


def fetch_month(month: pd.Period, end: date, mask: np.ndarray) -> bool:
    out_path = DEST / f"era5land_{month.year}_{month.month:02d}.nc"
    if out_path.exists() and out_path.stat().st_size > 0:
        log.info("skip existing %s", out_path.name)
        return True
    days = pd.date_range(month.start_time, min(month.end_time.normalize(), pd.Timestamp(end)), freq="D")
    log.info("requesting %s (%d dias)", month, len(days))
    try:
        data = {}
        for name, (collection_id, fn, units, _) in VARIABLES.items():
            arr = fetch_variable(days, collection_id, fn)
            arr[:, ~mask] = np.nan
            data[name] = xr.Variable(("time", "latitude", "longitude"), arr, {"units": units})
    except Exception as e:
        log.warning("failed %s: %s", month, e)
        return False
    ds = xr.Dataset(data, coords={"time": days, "latitude": LATS, "longitude": LONS},
                    attrs={"source": f"{DAILY_ID} + {HOURLY_ID} (Google Earth Engine)",
                           "day_definition": "UTC"})
    tmp = out_path.with_suffix(".nc.part")
    encoding = {name: {"dtype": "int16", "scale_factor": scale, "_FillValue": np.int16(-32768),
                       "zlib": True, "complevel": 4}
                for name, (*_, scale) in VARIABLES.items()}
    with _write_lock:
        ds.to_netcdf(tmp, encoding=encoding)
    tmp.rename(out_path)
    log.info("done %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
    return True


def main() -> None:
    project = os.environ.get("EE_PROJECT")
    if not project:
        raise SystemExit("Falta EE_PROJECT (ID del proyecto de Google Cloud registrado en Earth Engine)")
    ee.Initialize(project=project)

    end = min(firms_end(), last_available(DAILY_ID), last_available(HOURLY_ID))
    months = pd.period_range(START, end, freq="M")
    mask = chile_mask()
    log.info("ventana: %s a %s, %d meses x %d variables, %d en paralelo",
             START, end, len(months), len(VARIABLES), WORKERS)
    with ThreadPoolExecutor(WORKERS) as pool:
        ok = list(pool.map(lambda m: fetch_month(m, end, mask), months))
    faltan = ok.count(False)
    log.info("ALL DONE" if not faltan else "terminado con %d meses fallidos, volver a correr el script", faltan)


if __name__ == "__main__":
    main()
