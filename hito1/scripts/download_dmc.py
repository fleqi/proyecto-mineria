"""
Copia y agrega a resolución diaria las estaciones DMC del repo publico
MinCiencia/Datos-CambioClimatico (https://github.com/MinCiencia/Datos-CambioClimatico).

Los datos fuente son horarios (o cada 6h para precipitacion) por estacion;
aqui se agregan a un valor por dia y estacion para poder cruzarlos con
FIRMS (deteccion diaria de focos de calor) sin acarrear los ~2.6GB de
datos horarios crudos al repositorio.
"""
import logging
from pathlib import Path

import pandas as pd

DEST = Path(__file__).parent.parent / "data" / "dmc"
BASE_URL = "https://raw.githubusercontent.com/MinCiencia/Datos-CambioClimatico/main/output"

# folder_out, columna(s) de valor -> agregacion, si ya viene a resolucion diaria, rango de anios disponible
VARIABLES = {
    "temperatura_dmc":  {"out": "temperatura",  "agg": {"Ts_Valor": ("temp_mean", "mean")},                         "daily": False, "years": (2000, 2023)},
    "tmaxima_dmc":      {"out": "tmaxima",      "agg": {"TxPM": ("tmax", "first")},                                 "daily": True,  "years": (2000, 2022)},
    "tminima_dmc":      {"out": "tminima",      "agg": {"TnAM": ("tmin", "first")},                                 "daily": True,  "years": (2000, 2022)},
    "humedad_dmc":      {"out": "humedad",      "agg": {"HR_Valor": ("humedad_mean", "mean")},                      "daily": False, "years": (2000, 2023)},
    "rocio_dmc":        {"out": "rocio",        "agg": {"Td_Valor": ("rocio_mean", "mean")},                        "daily": False, "years": (2000, 2023)},
    "presionqfe_dmc":   {"out": "presion_qfe",  "agg": {"QFE_Valor": ("presion_qfe_mean", "mean")},                 "daily": False, "years": (2000, 2023)},
    "presionqff_dmc":   {"out": "presion_qff",  "agg": {"QFF_Valor": ("presion_qff_mean", "mean")},                 "daily": False, "years": (2000, 2023)},
    "agua6_dmc":        {"out": "precip_6h",    "agg": {"RRR6_Valor": ("precip_mm_dia", "sum")},                    "daily": False, "years": (2000, 2023)},
    "agua24_dmc":       {"out": "precip_24h",   "agg": {"RRR24_Valor": ("precip_mm_dia", "first")},                 "daily": True,  "years": (2000, 2020)},
    "viento_dmc":       {"out": "viento",       "agg": {"ff_Valor": [("viento_mean", "mean"), ("viento_max", "max")]}, "daily": False, "years": (2000, 2023)},
}

ID_COLS = ["CodigoNacional", "nombreEstacion", "latitud", "longitud"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(DEST / "download.log"), logging.StreamHandler()],
)
log = logging.getLogger(__name__)


def process_var(source: str, spec: dict, year: int) -> None:
    out_dir = DEST / spec["out"]
    out_path = out_dir / f"{spec['out']}_{year}_daily.csv"
    if out_path.exists() and out_path.stat().st_size > 0:
        log.info("skip existing %s", out_path)
        return

    url = f"{BASE_URL}/{source}/{year}/{year}_{source}.csv"
    log.info("downloading %s", url)
    try:
        df = pd.read_csv(url, parse_dates=["time"])
    except Exception as e:
        log.warning("failed to fetch %s: %s", url, e)
        return

    df["date"] = df["time"].dt.date

    agg_spec = spec["agg"]
    # normalize to {source_col: [(out_name, func), ...]}
    norm = {k: (v if isinstance(v, list) else [v]) for k, v in agg_spec.items()}

    if spec["daily"]:
        cols = ID_COLS + ["date"] + list(norm.keys())
        result = df[cols].drop_duplicates(subset=["date", "CodigoNacional"])
        rename = {src: pairs[0][0] for src, pairs in norm.items()}
        result = result.rename(columns=rename)
    else:
        grouped = df.groupby(["date"] + ID_COLS, as_index=False)
        pieces = []
        for src_col, pairs in norm.items():
            for out_name, func in pairs:
                pieces.append(grouped[src_col].agg(func).rename(columns={src_col: out_name}))
        result = pieces[0]
        for p in pieces[1:]:
            result = result.merge(p, on=["date"] + ID_COLS)

    result.to_csv(out_path, index=False)
    log.info("done %s (%d filas)", out_path, len(result))


def main() -> None:
    for source, spec in VARIABLES.items():
        y0, y1 = spec["years"]
        for year in range(y0, y1 + 1):
            process_var(source, spec, year)
    log.info("ALL DONE")


if __name__ == "__main__":
    main()
