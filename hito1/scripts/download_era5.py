"""
Descarga estadisticas diarias de ERA5 (Copernicus CDS) para Chile continental,
en la misma ventana temporal que las detecciones NASA FIRMS de data/nasafirms.

Dataset: derived-era5-single-levels-daily-statistics (0.25°, agregado diario
calculado por CDS a partir de ERA5 horario). Se usa time_zone UTC para que el
"dia" coincida con acq_date de FIRMS, que tambien viene en UTC.

Requiere ~/.cdsapirc con la API key de CDS y haber aceptado la licencia de ERA5
en la web de CDS. Es resumible: los archivos ya descargados se saltan, asi que
basta con volver a correrlo si se corta o alguna request falla.
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import cdsapi
import pandas as pd

ROOT = Path(__file__).parent.parent
DEST = ROOT / "data" / "era5"
FIRMS_DIR = ROOT / "data" / "nasafirms"

DATASET = "derived-era5-single-levels-daily-statistics"
AREA = [-17, -76, -56, -66]  # North, West, South, East -- Chile continental
WORKERS = 2  # requests simultaneas; CDS rechaza si hay muchas en cola por dataset
RETRY_WAIT_S = 600  # espera tras rechazo por limite de cola

# carpeta de salida -> (variable ERA5, estadistico diario)
VARIABLES = {
    "t2m_mean":  ("2m_temperature", "daily_mean"),
    "t2m_max":   ("2m_temperature", "daily_maximum"),
    "d2m_mean":  ("2m_dewpoint_temperature", "daily_mean"),
    "u10_mean":  ("10m_u_component_of_wind", "daily_mean"),
    "v10_mean":  ("10m_v_component_of_wind", "daily_mean"),
    "tp_sum":    ("total_precipitation", "daily_sum"),
}

DEST.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("era5")
log.setLevel(logging.INFO)
log.propagate = False
for h in (logging.FileHandler(DEST / "download.log"), logging.StreamHandler()):
    h.setFormatter(logging.Formatter("%(asctime)s %(threadName)s %(message)s"))
    log.addHandler(h)

_local = threading.local()


def client() -> cdsapi.Client:
    # un cliente por thread, cdsapi.Client no es thread-safe
    if not hasattr(_local, "client"):
        _local.client = cdsapi.Client(quiet=True, progress=False)
    return _local.client


def firms_window() -> tuple[date, date]:
    fechas = pd.concat(
        pd.read_csv(f, usecols=["acq_date"])["acq_date"] for f in FIRMS_DIR.glob("*/*.csv")
    )
    fechas = pd.to_datetime(fechas)
    return fechas.min().date(), fechas.max().date()


def chunks(start: date, end: date) -> list[tuple[str, list[str], list[str]]]:
    """Una request por anio (meses completos). Si el ultimo mes de la ventana
    esta incompleto va en una request aparte, para no pedir dias que ERA5 aun no tiene."""
    out = []
    month_end = (pd.Timestamp(end) + pd.offsets.MonthEnd(0)).date()
    partial_last = end != month_end
    all_days = [f"{d:02d}" for d in range(1, 32)]
    for year in range(start.year, end.year + 1):
        m0 = start.month if year == start.year else 1
        m1 = end.month if year == end.year else 12
        if year == end.year and partial_last:
            m1 -= 1
            out.append((f"{year}_{end.month:02d}", [f"{end.month:02d}"],
                        [f"{d:02d}" for d in range(1, end.day + 1)]))
        if m1 >= m0:
            out.append((str(year), [f"{m:02d}" for m in range(m0, m1 + 1)], all_days))
    return out


def fetch(name: str, variable: str, statistic: str, tag: str, months: list[str], days: list[str]) -> bool:
    out_path = DEST / name / f"{name}_{tag}.nc"
    if out_path.exists() and out_path.stat().st_size > 0:
        log.info("skip existing %s", out_path.name)
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)

    request = {
        "product_type": "reanalysis",
        "variable": [variable],
        "year": tag[:4],
        "month": months,
        "day": days,
        "daily_statistic": statistic,
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }
    tmp = out_path.with_suffix(".nc.part")
    while True:
        log.info("requesting %s %s", name, tag)
        try:
            client().retrieve(DATASET, request).download(str(tmp))
            tmp.rename(out_path)
            log.info("done %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
            return True
        except Exception as e:
            tmp.unlink(missing_ok=True)
            # El rechazo por cola llena no deja un job corriendo, se puede reintentar.
            # Cualquier otro error no: cada intento crea un job NUEVO en CDS, asi que
            # se salta y una nueva corrida del script recoge lo que falto.
            if "temporarily limited" in str(e):
                log.info("cola de CDS llena para %s %s, reintento en %d s", name, tag, RETRY_WAIT_S)
                time.sleep(RETRY_WAIT_S)
                continue
            log.warning("failed %s %s: %s", name, tag, e)
            return False


def main() -> None:
    start, end = firms_window()
    log.info("ventana FIRMS: %s a %s", start, end)
    jobs = [
        (name, var, stat, tag, months, days)
        for tag, months, days in chunks(start, end)
        for name, (var, stat) in VARIABLES.items()
    ]
    log.info("%d requests (%d variables x %d periodos), %d en paralelo",
             len(jobs), len(VARIABLES), len(jobs) // len(VARIABLES), WORKERS)
    with ThreadPoolExecutor(WORKERS) as pool:
        ok = list(pool.map(lambda j: fetch(*j), jobs))
    faltan = ok.count(False)
    log.info("ALL DONE" if not faltan else "terminado con %d fallidas, volver a correr el script", faltan)


if __name__ == "__main__":
    main()
