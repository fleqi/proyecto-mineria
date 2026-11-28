"""Genera hito2/notebooks/preprocesamiento.ipynb (ERA5-Land + FIRMS + MCD64A1 -> pixel_dia_*.csv y focos.csv)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md('<a href="https://colab.research.google.com/github/fleqi/proyecto-mineria/blob/main/hito2/notebooks/preprocesamiento.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# Hito 2 — Preprocesamiento y limpieza de datos
Este notebook lee las tres fuentes crudas, las limpia y las lleva a la **mejor resolución común: píxel 0.1° (~10 km) × día**. El límite lo pone ERA5-Land; FIRMS y MCD64A1 tienen más detalle, y se suman dentro de cada píxel y día.

| Fuente | Qué mide | Resolución nativa | Formato crudo |
|---|---|---|---|
| **ERA5-Land** (ECMWF) | clima | 0.1°, diaria (agregada de horaria) | NetCDF mensual (`hito1/data/era5land`) |
| **NASA FIRMS, MODIS** | focos de calor activos | ~1 km, ~4 pasadas al día | CSV de detecciones (`hito1/data/nasafirms/modis`) |
| **MODIS MCD64A1** | área quemada | 500 m, día de quema (± pocos días) | NetCDF anual, ya sumado por día en la grilla 0.1° (`hito1/data/mcd64a1`) |

**Muestreo.** Chile tiene ~7.800 píxeles y el periodo ~9.300 días: ~73 millones de píxel-días, y más del 99 % sin fuego. Guardamos **todos** los píxel-días con fuego (focos o área quemada) y una **muestra aleatoria uniforme** de 10 píxel-días sin fuego por cada uno con fuego. La columna `peso` dice a cuántos píxel-días de la población representa cada fila (1 para los con fuego, ~92 para los sin fuego). Con `peso`, cualquier promedio, tasa o modelo sobre la muestra estima el de la población completa. Es el diseño caso-control estándar en modelos de ocurrencia de incendios.

Genera **solo dos tablas**, que usa el notebook principal (`era5_firms.ipynb`):
1. **`hito2/data/pixel_dia_AAAA_AAAA.csv`** (5 archivos por bloques de años, ~45 MB cada uno, todos con las mismas columnas; se parte porque GitHub no acepta archivos de más de 100 MB): una fila por píxel-día muestreado, con el clima del día, los antecedentes (días previos), el historial de fuego del píxel, las anomalías climáticas, los focos FIRMS y el área quemada. Incluye además filas `region = "CHILE"` con la media nacional diaria de temperatura y precipitación (para la tendencia nacional).
2. **`hito2/data/focos.csv`**: los focos FIRMS ya limpios, uno por fila, con su píxel, su región y el clima de ese píxel ese día (para el clustering de eventos).

Basta con correrlo **una vez** (~1,5 GB de NetCDF; necesita ~5 GB de RAM).""")

md("## 0. Configuración")

code('''import os, sys, subprocess
from pathlib import Path

EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    if not Path("/content/proyecto-mineria").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/fleqi/proyecto-mineria", "/content/proyecto-mineria"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shapely", "netcdf4"], check=True)
    REPO = Path("/content/proyecto-mineria")
else:
    REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == "notebooks" else Path.cwd()

DATA = REPO / "hito1" / "data"
H2 = REPO / "hito2" / "data"
print(REPO, DATA.exists())''')

code('''import json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
import shapely
from shapely.geometry import shape
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

SEED = 0
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False''')

# =========================================================================
md("""## 1. ERA5-Land: estructura de un archivo
Cada archivo tiene un mes de datos diarios. Las variables son agregados diarios calculados en Google Earth Engine: temperatura media, mínima y máxima a 2 m (`t2m_*`, °C), punto de rocío (`d2m_mean`), precipitación total (`tp_sum`, mm), componentes del viento a 10 m (`u10_mean`, `v10_mean`), ráfaga máxima (`ws10_max`), humedad del suelo superficial (`swvl1`), radiación solar (`ssrd_sum`), evaporación (`e_sum`) y humedad relativa mínima (`rh_min`). pandas no lee NetCDF, así que usamos **xarray** solo para abrir los archivos.""")

code('''ERA5 = DATA / "era5land"
ARCHIVOS = sorted(ERA5.glob("era5land_*.nc"))
print(len(ARCHIVOS), "archivos mensuales,", ARCHIVOS[0].name, "a", ARCHIVOS[-1].name)
ds0 = xr.open_dataset(ARCHIVOS[0])
LATS, LONS = ds0.latitude.values, ds0.longitude.values
ds0''')

code('''# un dia cualquiera de temperatura maxima, para ver la grilla
fig, ax = plt.subplots(figsize=(4, 9))
ds0["t2m_max"].isel(time=0).plot(ax=ax, cmap="inferno", cbar_kwargs={"label": "T máx (°C)"})
ax.set(title=f"T máx, {str(ds0.time.values[0])[:10]}", xlim=(-76, -66)); ax.set_aspect(1.25)
plt.tight_layout()''')

# =========================================================================
md("""## 2. Píxeles y regiones
Unimos los polígonos del GeoJSON en las **13 regiones históricas** (XV→I, XIV→X, XVI→VIII), para que la serie sea comparable en todo el periodo (límites: [fcortes/Chile-GeoJSON](https://github.com/fcortes/Chile-GeoJSON)). Los recortamos al rectángulo de la grilla, lo que deja fuera las islas oceánicas (Isla de Pascua, Juan Fernández, Desventuradas), que no tienen datos de clima.

Cada píxel 0.1° va a la región que contiene su centro. Los píxeles que quedan son la **unidad espacial** de todo el análisis; la región es solo una etiqueta del píxel.""")

code('''REGIONES = ["I", "II", "III", "IV", "V", "RM", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
# codregion del GeoJSON -> region historica ("Zona sin demarcar", Campo de Hielo Sur, queda fuera)
CODREGION = {1: "I", 15: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 13: "RM", 6: "VI", 7: "VII",
             8: "VIII", 16: "VIII", 9: "IX", 10: "X", 14: "X", 11: "XI", 12: "XII"}

gj = json.loads((H2 / "regiones.geojson").read_text())
# make_valid: algunos poligonos del GeoJSON (p. ej. Isla de Pascua) se autointersectan;
# el recorte a la grilla deja fuera las islas oceanicas
CAJA = shapely.box(LONS.min() - 0.05, LATS.min() - 0.05, LONS.max() + 0.05, LATS.max() + 0.05)
POLI = {reg: shapely.intersection(shapely.union_all([shapely.make_valid(shape(f["geometry"])) for f in gj["features"]
                                                     if CODREGION.get(f["properties"]["codregion"]) == reg]), CAJA)
        for reg in REGIONES}
for g in POLI.values():
    shapely.prepare(g)
CHILE = shapely.union_all(list(POLI.values()))
shapely.prepare(CHILE)

# region del centro de cada pixel (-1 = sin region); solo pixeles con datos de clima
lon2d, lat2d = np.meshgrid(LONS, LATS)
LAB = np.full(lat2d.shape, -1, dtype=int)
for r, reg in enumerate(REGIONES):
    LAB[shapely.contains_xy(POLI[reg], lon2d, lat2d)] = r
sin_dato = np.isnan(ds0["t2m_mean"].isel(time=0).values) & (LAB >= 0)
LAB[sin_dato] = -1

IY, IX = np.nonzero(LAB >= 0)          # pixel p = (IY[p], IX[p])
NPIX = len(IY)
PIX_LAT, PIX_LON = LATS[IY].astype(np.float32), LONS[IX].astype(np.float32)
PIX_REG = np.array(REGIONES)[LAB[IY, IX]]
print(f"{NPIX} píxeles ({sin_dato.sum()} con centro en Chile pero sin dato de ERA5-Land, descartados)")
print(pd.Series(PIX_REG).value_counts().reindex(REGIONES).to_dict())''')

code('''fig, ax = plt.subplots(figsize=(4, 9))
img = np.where(LAB >= 0, LAB, np.nan)
ax.pcolormesh(LONS, LATS, img, cmap=ListedColormap(plt.cm.tab20.colors[:13]), shading="nearest")
for r, reg in enumerate(REGIONES):
    yy, xx = np.nonzero(LAB == r)
    ax.text(LONS[int(np.median(xx))], LATS[int(np.median(yy))], reg, ha="center", va="center", fontsize=8, weight="bold")
ax.set(title="Región asignada a cada píxel", xlabel="lon", ylabel="lat", xlim=(-76, -66)); ax.set_aspect(1.25)
plt.tight_layout()''')

# =========================================================================
md("""## 3. ERA5-Land: series diarias completas por píxel
Leemos los 321 archivos en paralelo (4 procesos) y guardamos, para cada variable, una matriz **día × píxel** (~9.800 × 7.800, en float32). Además derivamos la **humedad relativa media** (fórmula de Magnus con la temperatura y el punto de rocío) y la **velocidad media del viento** (a partir de las componentes u y v).

Se necesitan las series completas, y no solo los días muestreados, para calcular los antecedentes (lluvia de los días previos, rachas secas) y la climatología de cada píxel.""")

code('''VARS = ["t2m_mean", "t2m_min", "t2m_max", "tp_sum", "rh_mean", "rh_min", "ws10_mean", "ws10_max",
        "swvl1", "ssrd_sum", "e_sum"]

def leer_mes(path):
    ds = xr.open_dataset(path)
    px = lambda v: ds[v].values[:, IY, IX]
    t, td = px("t2m_mean"), px("d2m_mean")
    out = {v: px(v).astype(np.float32) for v in VARS if v in ds}
    out["rh_mean"] = (100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))).clip(max=100).astype(np.float32)
    out["ws10_mean"] = np.hypot(px("u10_mean"), px("v10_mean")).astype(np.float32)
    return ds["time"].values, out

# fechas primero (solo metadatos), para reservar las matrices completas y llenarlas mes a mes
# sin guardar copias intermedias: asi el pico de memoria es ~el tamaño final (~3,7 GB)
dias_mes = []
for f in ARCHIVOS:
    with xr.open_dataset(f) as ds:
        dias_mes.append(ds.time.values)
FECHAS = pd.DatetimeIndex(np.concatenate(dias_mes))
C = {v: np.empty((len(FECHAS), NPIX), dtype=np.float32) for v in VARS}
ctx = mp.get_context("fork")  # fork: los workers heredan IY, IX
i = 0
with ProcessPoolExecutor(max_workers=min(4, os.cpu_count()), mp_context=ctx) as pool:
    for t, out in pool.map(leer_mes, ARCHIVOS):  # map entrega los meses en orden
        for v in VARS:
            C[v][i:i + len(t)] = out[v]
        i += len(t)
assert i == len(FECHAS)
C["evap"] = -C.pop("e_sum")  # ECMWF: evaporacion negativa -> la dejamos positiva
NT = len(FECHAS)
assert (np.diff(FECHAS) == np.timedelta64(1, "D")).all(), "faltan dias"
print(f"{NT} días ({FECHAS[0].date()} a {FECHAS[-1].date()}) × {NPIX} píxeles × {len(C)} variables "
      f"= {sum(a.nbytes for a in C.values()) / 1e9:.1f} GB")
print("valores faltantes:", {v: int(np.isnan(a).sum()) for v, a in C.items()})''')

md("""**Media nacional diaria** (filas `CHILE`): temperatura y precipitación promediadas sobre todos los píxeles, ponderadas por el área de cada uno (∝ cos(lat)). Se usa para la tendencia de temperatura del notebook principal.""")

code('''w_area = np.cos(np.deg2rad(PIX_LAT))
nac = pd.DataFrame({"fecha": FECHAS, "region": "CHILE",
                    "t2m_mean": C["t2m_mean"] @ w_area / w_area.sum(), "tp_sum": C["tp_sum"] @ w_area / w_area.sum()})
nac.assign(anio=nac.fecha.dt.year).query("anio <= 2025").groupby("anio").agg(t=("t2m_mean", "mean"), tp=("tp_sum", "sum")).T.round(1)''')

# =========================================================================
md("""## 4. Focos FIRMS (MODIS): limpieza de minas, industrias y volcanes
Usamos solo **MODIS**, porque es el único sensor que cubre todo el periodo (desde nov-2000); VIIRS parte en 2012 y sumarlo inflaría artificialmente los últimos años. Usamos solo el archivo histórico (*archive*, procesado de forma estándar).

Los focos que no son incendios de vegetación (volcanes, fundiciones, faenas mineras, plantas industriales) meterían ruido en los modelos, sobre todo en el norte. Limpiamos en dos pasos:

1. **Clasificación de NASA** (`type`): nos quedamos con `type == 0` (presunto incendio de vegetación). Esto descarta volcanes (1), fuentes fijas (2) y focos en mar (3). Además pedimos `confidence >= 30`.
2. **Detección de outliers con clustering (DBSCAN espacial).** El filtro de NASA no atrapa todas las fuentes fijas: quedan puntos de ~1 km que "arden" todos los años. Agrupamos los focos con DBSCAN, usando distancia haversine, `eps` = 1 km y `min_samples` = 10. Marcamos como **fuente persistente** todo cluster que cumpla dos condiciones, y eliminamos sus focos:
   - **compacto:** el 90 % de sus focos está a ≤ 2 km de su centro;
   - **recurrente:** tiene detecciones en **≥ 10 años distintos**.

   La justificación es que un incendio forestal no se repite en el mismo par de km² década tras década; una fundición, una planta industrial o una faena minera sí. La condición de compacidad es necesaria porque en el centro-sur los focos son tan densos que DBSCAN encadena incendios vecinos en clusters de decenas de km. Esos clusters también aparecen "activos" muchos años, pero son incendios reales.
   El umbral de años se eligió revisando la sensibilidad (tabla abajo): con 5 años se marcaban demasiados predios agrícolas pequeños; con 15 se escapaban fuentes industriales conocidas.""")

code('''firms_raw = pd.read_csv(DATA / "nasafirms" / "modis" / "fire_archive.csv")
print("detecciones totales:", len(firms_raw))
print(firms_raw["type"].value_counts().rename({0: "vegetacion", 1: "volcan", 2: "fuente fija", 3: "mar"}).to_string())
firms = firms_raw[(firms_raw["type"] == 0) & (firms_raw["confidence"] >= 30)].copy()
print("tras filtro type/confianza:", len(firms))''')

code('''R_TIERRA_KM = 6371.0
coords = np.deg2rad(firms[["latitude", "longitude"]].values)
firms["cl_esp"] = DBSCAN(eps=1.0 / R_TIERRA_KM, min_samples=10, metric="haversine",
                         algorithm="ball_tree", n_jobs=-1).fit(coords).labels_
firms["anio_det"] = firms["acq_date"].str[:4].astype(int)
en_cl = firms[firms.cl_esp >= 0]
cl = (en_cl.groupby("cl_esp")
      .agg(focos=("frp", "size"), anios=("anio_det", "nunique"), lat=("latitude", "mean"),
           lon=("longitude", "mean"), frp_mediana=("frp", "median")))
# extension: distancia (km) del 90% de los focos al centro del cluster
lat0, lon0 = en_cl.cl_esp.map(cl.lat), en_cl.cl_esp.map(cl.lon)
dist_km = np.hypot((en_cl.longitude - lon0) * 111.32 * np.cos(np.deg2rad(lat0)), (en_cl.latitude - lat0) * 110.57)
cl["ext90_km"] = dist_km.groupby(en_cl.cl_esp).quantile(0.9)
MAX_EXT_KM, MIN_ANIOS = 2.0, 10
print(f"{len(cl)} clusters DBSCAN; sensibilidad (compactos <= {MAX_EXT_KM} km):")
for umbral in (5, 8, 10, 12, 15):
    m = (cl.ext90_km <= MAX_EXT_KM) & (cl.anios >= umbral)
    print(f"  activos en >= {umbral:2d} años: {m.sum():4d} clusters | {cl[m].focos.sum():6d} focos ({cl[m].focos.sum() / len(firms):.1%})")
persistentes = cl[(cl.ext90_km <= MAX_EXT_KM) & (cl.anios >= MIN_ANIOS)].index
firms["persistente"] = firms.cl_esp.isin(persistentes)
print(f"\\nSe eliminan {firms.persistente.sum()} focos ({firms.persistente.mean():.1%}) de {len(persistentes)} fuentes persistentes")
display(cl.loc[persistentes].sort_values("focos", ascending=False).head(10).round(3))''')

code('''fig, ax = plt.subplots(1, 2, figsize=(11, 9), gridspec_kw={"width_ratios": [1, 1]})
for a, (lat_min, lat_max, titulo) in zip(ax, [(-56, -17, "Chile"), (-41, -32, "Zona centro-sur")]):
    sub = lambda d: d[(d.latitude >= lat_min) & (d.latitude <= lat_max)]
    v = sub(firms[~firms.persistente])
    a.scatter(v.longitude, v.latitude, s=0.3, c="tab:orange", alpha=0.3, label="incendio de vegetación (se conserva)")
    for t, c, lab in [(1, "purple", "volcán (type 1)"), (2, "black", "fuente fija NASA (type 2)")]:
        x = sub(firms_raw[firms_raw["type"] == t]); a.scatter(x.longitude, x.latitude, s=2, c=c, label=lab)
    x = sub(firms[firms.persistente]); a.scatter(x.longitude, x.latitude, s=4, c="tab:blue", label="persistente DBSCAN (≥10 años, ≤2 km)")
    a.set(title=titulo, xlabel="lon", ylabel="lat", xlim=(-76, -66) if lat_min < -50 else None); a.set_aspect(1.25)
ax[0].legend(markerscale=5, fontsize=8, loc="lower left"); plt.tight_layout()''')

md("""Las fuentes persistentes que encuentra DBSCAN incluyen, por ejemplo, la zona de la fundición de Potrerillos (Atacama, −26,43 / −69,48), el sector industrial de Antofagasta (−23,82 / −70,31) y una planta de celulosa en Mariquina (Los Ríos, −39,45 / −72,77). NASA no las había marcado como fuente fija. Eliminarlas evita que el modelo aprenda "focos" que no dependen del clima.

*Riesgo de esta regla:* algunos predios con quemas agrícolas recurrentes también pueden caer como persistentes. Para nuestro objetivo eso también es aceptable, porque no son incendios forestales.""")

md("""**Asignación a píxel.** Se descartan los focos fuera de Chile (Argentina, Bolivia, mar), usando los polígonos regionales. Cada foco restante va al **píxel más cercano** de la grilla; si el píxel de su celda no tiene datos de ERA5-Land (centro en el mar), va al píxel de tierra vecino. La región del foco es la de su píxel. Luego se le agrega el clima de ese píxel ese día, que se usa para caracterizar los eventos de incendio en el notebook principal. El día de FIRMS (`acq_date`) y el de ERA5-Land son ambos UTC.""")

code('''firms = firms[~firms.persistente]
en_chile = shapely.contains_xy(CHILE, firms.longitude.values, firms.latitude.values)
print("focos fuera de Chile descartados:", (~en_chile).sum())
firms = firms[en_chile].copy()
arbol = cKDTree(np.c_[PIX_LAT, PIX_LON])
firms["pixel"] = arbol.query(np.c_[firms.latitude, firms.longitude])[1]
firms["region"] = PIX_REG[firms.pixel]
firms["t"] = (pd.to_datetime(firms.acq_date) - FECHAS[0]).dt.days
firms = firms[(firms.t >= 0) & (firms.t < NT)]

CLIMA_FOCO = ["t2m_max", "rh_min", "ws10_max", "swvl1"]
focos = firms[["latitude", "longitude", "acq_date", "acq_time", "daynight", "confidence", "frp", "pixel", "region"]].copy()
for v in CLIMA_FOCO:
    focos[v] = C[v][firms.t.values, firms.pixel.values]
focos = focos.sort_values(["acq_date", "acq_time"]).reset_index(drop=True)
print("focos de vegetación limpios en Chile:", len(focos))
focos.groupby("region").size().reindex(REGIONES).rename("focos").to_frame().T''')

# =========================================================================
md("""## 5. Área quemada MODIS (MCD64A1), diaria
FIRMS mide **focos activos**, no superficie quemada. MCD64A1 sí estima el área quemada: detecta las cicatrices de quema comparando la reflectancia antes y después del fuego, con píxeles de 500 m. Aunque se publica por mes, su banda `BurnDate` dice **qué día** se quemó cada píxel (con una incertidumbre típica de pocos días). `hito1/scripts/download_mcd64a1.py` la descarga y suma los km² quemados por día en cada celda 0.1° de la misma grilla de ERA5-Land, así que aquí solo hay que alinear las fechas y quedarse con los píxeles de Chile.""")

code('''# un archivo por año; de cada uno se copian solo los pixeles de Chile (la grilla completa diaria pesa ~1,5 GB)
AREA = np.full((NT, NPIX), np.nan, dtype=np.float32)   # NaN = sin dato MCD64A1 ese dia
area_grilla, dias_mcd = 0.0, []
for f in sorted((DATA / "mcd64a1").glob("mcd64a1_*.nc")):
    with xr.open_dataset(f) as mcd:
        assert np.allclose(mcd.latitude, LATS) and np.allclose(mcd.longitude, LONS), "la grilla no coincide con ERA5-Land"
        b = mcd["burned_km2"].values
        t_mcd = FECHAS.get_indexer(pd.DatetimeIndex(mcd.time.values))
        ok = t_mcd >= 0
        AREA[t_mcd[ok]] = b[ok][:, IY, IX]
        area_grilla += np.nansum(b)
        dias_mcd += [mcd.time.values[0], mcd.time.values[-1]]
del b
print(f"MCD64A1: {pd.Timestamp(min(dias_mcd)).date()} a {pd.Timestamp(max(dias_mcd)).date()} | "
      f"área quemada en los píxeles de Chile: {np.nansum(AREA):,.0f} km2 "
      f"(de {area_grilla:,.0f} km2 en toda la grilla, que incluye Argentina y Bolivia)")
dia_max = pd.Series(np.nansum(AREA, 1), index=FECHAS)
print("\\nDías con más área quemada en Chile (km2):")
dia_max.nlargest(8).round(0)''')

# =========================================================================
md("""## 6. Variables por píxel-día
Todas se calculan sobre las series completas y después se extraen en los píxel-días muestreados.

- **Clima del día** (11): temperatura media, mínima y máxima; precipitación; humedad relativa media y mínima; viento medio y ráfaga máxima; humedad de suelo; radiación solar; evaporación.
- **Antecedentes** (días previos, sin incluir el día mismo): lluvia acumulada de 7, 30, 90, 180 y 365 días; **días seguidos sin lluvia** (< 1 mm); T máx media y humedad mínima media de los 7 días previos. La idea es que la vegetación se seca con semanas o meses sin lluvia, y que una ola de calor de varios días pesa más que un día aislado.
- **Historial de fuego del píxel**: focos en los 7, 30 y 365 días previos; focos en la misma época del año anterior (±15 días); área quemada en los 365 días previos (un píxel que acaba de quemarse tiene menos combustible).
- **Anomalías** (para el clustering de la pregunta 2): z-score de 8 variables respecto a la climatología de **ese píxel y ese mes calendario** (media y desviación de 2001–2020). Un `z_t2m_max = +2` en un día de enero en la VII región es un día inusualmente caluroso *para ese lugar y esa época*.""")

code('''def acumulada(x, dtype=np.float64):
    """Suma acumulada en el tiempo con una fila de ceros al inicio: suma de x[a:b] = S[b] - S[a]."""
    S = np.zeros((NT + 1, x.shape[1]), dtype=dtype)
    np.cumsum(np.nan_to_num(x), axis=0, out=S[1:])
    return S

def previos(S, k, t, p):
    """Suma de los k dias anteriores a t (sin incluir t), en las filas (t, p). NaN si no hay k dias previos."""
    out = (S[t, p] - S[np.maximum(t - k, 0), p]).astype(np.float32)
    out[t < k] = np.nan
    return out

def media_previos(x, k, t, p):
    """Media de los k dias anteriores a t (sin incluir t), en las filas (t, p). NaN si no hay k dias previos."""
    out = sum(x[np.maximum(t - j, 0), p].astype(np.float64) for j in range(1, k + 1)) / k
    out[t < k] = np.nan
    return out.astype(np.float32)

S_tp = acumulada(C["tp_sum"])

# racha de dias seguidos sin lluvia antes de cada dia
RACHA = np.zeros((NT, NPIX), dtype=np.int16)
for t in range(1, NT):
    RACHA[t] = np.where(C["tp_sum"][t - 1] < 1, RACHA[t - 1] + 1, 0)

# focos por pixel-dia (matriz completa, para el historial)
FOCOS = np.zeros((NT, NPIX), dtype=np.int16)
np.add.at(FOCOS, (firms.t.values, firms.pixel.values), 1)
S_focos, S_area = acumulada(FOCOS, np.int32), acumulada(AREA)
print("racha seca máxima:", RACHA.max(), "días | píxel-días con focos:", (FOCOS > 0).sum())''')

code('''ANOM_VARS = ["t2m_max", "t2m_min", "rh_min", "ws10_max", "swvl1", "ssrd_sum", "tp_prev30", "tp_prev180"]
MES_T, ANIO_T = FECHAS.month.values, FECHAS.year.values
BASE = (ANIO_T >= 2001) & (ANIO_T <= 2020)

def serie_completa(v):
    if v.startswith("tp_prev"):
        k = int(v[7:])
        out = np.full((NT, NPIX), np.nan, dtype=np.float32)
        out[k:] = S_tp[k:NT] - S_tp[:NT - k]
        return out
    return C[v]

CLIMATOLOGIA = {}  # v -> (media, desviacion), cada una (13, NPIX), indexada por mes
for v in ANOM_VARS:
    x = serie_completa(v)
    mu, sd = np.full((13, NPIX), np.nan, np.float32), np.full((13, NPIX), np.nan, np.float32)
    for m in range(1, 13):
        sel = BASE & (MES_T == m)
        mu[m], sd[m] = np.nanmean(x[sel], axis=0), np.nanstd(x[sel], axis=0)
    CLIMATOLOGIA[v] = (mu, sd)
print("climatología lista para", ANOM_VARS)''')

# =========================================================================
md("""## 7. Muestreo de píxel-días
**Periodo común** de las tres fuentes: **2001-01-01 a 2026-06-30** (ERA5-Land parte en 2000, así que 2001 ya tiene sus 365 días previos; FIRMS y MCD64A1 parten en nov-2000).

- **Con fuego** (todos): píxel-días con al menos un foco FIRMS o con área quemada MCD64A1 > 0.
- **Sin fuego** (muestra): 10 por cada píxel-día con fuego, elegidos al azar de forma uniforme entre todos los píxel-días sin fuego del periodo. Su `peso` es (n° de píxel-días sin fuego) / (n° muestreados).""")

code('''NEG_POR_POS = 10
t0, t1 = FECHAS.get_loc(pd.Timestamp("2001-01-01")), FECHAS.get_loc(pd.Timestamp("2026-06-30"))
FUEGO = (FOCOS[t0:t1 + 1] > 0) | (np.nan_to_num(AREA[t0:t1 + 1]) > 0)
tp_, pp_ = np.nonzero(FUEGO)
n_pos, N = len(tp_), FUEGO.size
n_neg = NEG_POR_POS * n_pos

rng = np.random.default_rng(SEED)
cand = rng.choice(N, size=int(n_neg * 1.02) + n_pos, replace=False)
cand = cand[~FUEGO.ravel()[cand]][:n_neg]
tn_, pn_ = np.unravel_index(cand, FUEGO.shape)
peso_neg = (N - n_pos) / n_neg

T = np.concatenate([tp_, tn_]) + t0
P = np.concatenate([pp_, pn_])
print(f"población: {N:,} píxel-días ({t1 - t0 + 1} días × {NPIX} píxeles), con fuego {n_pos:,} ({n_pos / N:.3%})")
print(f"muestra: {n_pos:,} con fuego (peso 1) + {n_neg:,} sin fuego (peso {peso_neg:.1f}) = {len(T):,} filas")''')

code('''f32 = lambda a: np.asarray(a, dtype=np.float32)
df = pd.DataFrame({"fecha": FECHAS[T], "pixel": P, "lat": PIX_LAT[P], "lon": PIX_LON[P], "region": PIX_REG[P]})
# fuego
df["focos"] = FOCOS[T, P]
frp = firms.groupby(["t", "pixel"]).frp.sum()
df["frp"] = f32(pd.Series(list(zip(T, P))).map(frp).fillna(0))
df["area_quemada_km2"] = AREA[T, P]
df["peso"] = f32(np.r_[np.ones(n_pos), np.full(n_neg, peso_neg)])
# clima del dia
for v in C:
    df[v] = C[v][T, P]
# antecedentes
for k in (7, 30, 90, 180, 365):
    df[f"tp_prev{k}"] = previos(S_tp, k, T, P)
df["dias_sin_lluvia"] = RACHA[T, P]
df["t2m_max_prev7"] = media_previos(C["t2m_max"], 7, T, P)
df["rh_min_prev7"] = media_previos(C["rh_min"], 7, T, P)
# historial de fuego del pixel
for k in (7, 30, 365):
    df[f"focos_prev{k}"] = previos(S_focos, k, T, P)
df["focos_anio_ant"] = f32(S_focos[np.maximum(T - 350, 0), P] - S_focos[np.maximum(T - 381, 0), P])  # dias t-380 a t-350
df.loc[T < 381, "focos_anio_ant"] = np.nan
df["area_prev365"] = previos(S_area, 365, T, P)
# anomalias respecto a la climatologia pixel x mes
mes = MES_T[T]
for v in ANOM_VARS:
    mu, sd = CLIMATOLOGIA[v]
    x = df[v].values if v in df else serie_completa(v)[T, P]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (x - mu[mes, P]) / sd[mes, P]
    df[f"z_{v}"] = f32(np.clip(np.where(np.isfinite(z), z, np.nan), -5, 5))  # tp en el desierto tiene sd ~0
# calendario
df["anio"], df["mes_num"], df["doy"] = df.fecha.dt.year, df.fecha.dt.month, df.fecha.dt.dayofyear
df["temporada"] = df.anio + (df.mes_num >= 7)  # temporada jul-jun (temporada 2017 = jul-2016 a jun-2017), igual que CONAF
df = df.sort_values(["fecha", "pixel"]).reset_index(drop=True)
print(df.shape, f"{df.memory_usage(deep=True).sum() / 1e6:.0f} MB en memoria")
print("faltantes:", df.isna().sum()[lambda s: s > 0].to_dict())''')

md("""**Verificación del peso.** Con `peso`, la muestra debe reproducir los totales de la población: el n° total de píxel-días, el total de focos y la tasa de píxel-días con fuego.""")

code('''print(f"píxel-días: muestra ponderada {df.peso.sum():,.0f} vs población {N:,}")
print(f"focos: muestra {df.focos.sum():,} vs total en el periodo {FOCOS[t0:t1 + 1].sum():,}")
print(f"T máx media: muestra ponderada {np.average(df.t2m_max, weights=df.peso):.3f} °C vs población {C['t2m_max'][t0:t1 + 1].mean():.3f} °C")''')

code('''tabla = pd.concat([df, nac], ignore_index=True)
tabla["pixel"] = tabla.pixel.fillna(-1).astype(np.int32)
# un CSV por bloque de años (mismas columnas en todos); para usarla: pd.concat(map(pd.read_csv, sorted(H2.glob("pixel_dia_*.csv"))))
BLOQUES = [(2000, 2005), (2006, 2010), (2011, 2015), (2016, 2020), (2021, 2026)]
anio_fila = tabla.fecha.dt.year
assert anio_fila.between(BLOQUES[0][0], BLOQUES[-1][1]).all()
for f in H2.glob("pixel_dia_*.csv"):
    f.unlink()
for a, b in BLOQUES:
    parte = tabla[anio_fila.between(a, b)]
    ruta = H2 / f"pixel_dia_{a}_{b}.csv"
    parte.to_csv(ruta, index=False, float_format="%.7g")  # 7 cifras: la precision de float32
    print(f"{ruta.name}: {len(parte):,} filas, {ruta.stat().st_size / 1e6:.0f} MB")
focos.to_csv(H2 / "focos.csv", index=False)
print(f"pixel_dia total: {tabla.shape} ({len(df):,} píxel-días + {len(nac):,} filas CHILE)")
print(f"focos.csv: {focos.shape}")
df.drop(columns=["fecha", "region"]).describe().T.round(2)''')

# =========================================================================
md("""## 8. Verificación: ¿los focos FIRMS siguen al área quemada?
Las dos fuentes de incendios son independientes (una cuenta focos activos, la otra mide cicatrices), así que compararlas valida a ambas y dice qué tan bueno es el proxy de focos. A nivel de píxel-día la coincidencia exacta es exigente: `BurnDate` tiene incertidumbre de días, así que medimos si la otra fuente detecta fuego en el mismo píxel dentro de ±3 días. También comparamos al agregar por región y mes.""")

code('''fuego = df[(df.focos > 0) | (df.area_quemada_km2 > 0)]
tipo = np.select([(fuego.focos > 0) & (fuego.area_quemada_km2 > 0), fuego.focos > 0], ["ambos", "solo focos"], "solo área quemada")
print("píxel-días con fuego, según la fuente que lo detecta:")
print(pd.Series(tipo).value_counts(normalize=True).round(3).to_string())

# coincidencia con tolerancia: la otra fuente detecta fuego en el mismo pixel dentro de +-3 dias
tf, pf = FECHAS.get_indexer(fuego.fecha), fuego.pixel.values
cerca = lambda S: (S[np.minimum(tf + 4, NT), pf] - S[np.maximum(tf - 3, 0), pf]) > 0
con_focos, con_area = fuego.focos.values > 0, fuego.area_quemada_km2.values > 0
print(f"\\npíxel-días con focos que tienen área quemada en el mismo píxel (±3 días): {cerca(S_area)[con_focos].mean():.1%}")
print(f"píxel-días con área quemada que tienen focos en el mismo píxel (±3 días): {cerca(S_focos)[con_area].mean():.1%}")

rm = fuego.assign(mes=fuego.fecha.dt.to_period("M")).groupby(["region", "mes"])[["focos", "area_quemada_km2"]].sum()
print(f"Spearman focos vs área quemada por región-mes: {spearmanr(rm.focos, rm.area_quemada_km2).statistic:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].scatter(rm.focos + 1, rm.area_quemada_km2 + 0.1, s=6, alpha=0.3, color=PAL[0])
ax[0].set(xscale="log", yscale="log", xlabel="focos FIRMS + 1", ylabel="área quemada MCD64A1 (km²) + 0,1",
          title="Región-mes (agregado desde píxel-día)")
temp = fuego.groupby("temporada")[["focos", "area_quemada_km2"]].sum().loc[2002:2026]
ax[1].bar(temp.index, temp.area_quemada_km2, color=PAL[1], label="área quemada (km²)")
a2 = ax[1].twinx(); a2.plot(temp.index, temp.focos, "o-", color=PAL[0], label="focos")
ax[1].set(title="Chile por temporada (jul-jun)", ylabel="km²"); a2.set_ylabel("focos")
ax[1].legend(loc="upper left"); a2.legend(loc="upper right"); a2.spines["right"].set_visible(True)
plt.tight_layout()
fuego.groupby("region")[["focos", "area_quemada_km2"]].sum().reindex(REGIONES).assign(
    km2_por_foco=lambda d: d.area_quemada_km2 / d.focos).round(2).T''')

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "preprocesamiento.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("escrito", out)
