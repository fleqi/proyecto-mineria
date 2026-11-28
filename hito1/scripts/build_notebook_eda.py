from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

# --- header (conservar badge de colab) ---
md('<a href="https://colab.research.google.com/github/fleqi/mineria/blob/main/hito1/notebooks/datos.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# Exploración de datos — Incendios forestales en Chile

Fuentes usadas (detalle completo en `datos/FUENTES.md`):
- **CONAF**: estadísticas históricas agregadas (nacional/regional/comunal, mensual).
- **NASA FIRMS**: detecciones satelitales puntuales de focos de calor (MODIS, VIIRS S-NPP/NOAA-20/NOAA-21), 2000-2026.
- **DMC** (vía repo MinCiencia): estaciones meteorológicas, agregadas a resolución diaria, 2000-2023.
- **ERA5** (Copernicus): reanálisis climático grillado 2000-2026 — en descarga, para reemplazar/complementar DMC más adelante y ganar precisión y cobertura temporal completa.

CONAF se analiza por separado: es un conjunto de tablas ya agregadas (no eventos individuales), por lo que no se puede cruzar directamente con datos puntuales como FIRMS o DMC sin perder su granularidad original. FIRMS y DMC sí se cruzan entre sí, porque ambos son datos puntuales (lat/lon + fecha).""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.neighbors import BallTree

DATA = Path("../data")
pd.set_option("display.max_columns", 20)
""")

# =========================================================================
# CONAF
# =========================================================================
md("## 1. CONAF — estadísticas agregadas de incendios forestales")

code('''conaf_dir = DATA / "conaf"

def _clean_temporada(df, col="temporada"):
    """Elimina filas de resumen (promedios, notas) que no son una temporada real."""
    mask = df[col].astype(str).str.match(r"^\\d{4}\\s*-\\s*\\d{4}$")
    return df[mask].copy()

# 1) Histórico nacional (ocurrencia y daño) 1963-2024
f1 = conaf_dir / "1.- Ocurrencia y Daño Histórico Nacional, 1985 - 2024_octubre.xls"
hist_nacional = pd.read_excel(f1, sheet_name="Historico", header=7).iloc[:, 1:7]
hist_nacional.columns = ["n", "temporada", "denominacion", "n_incendios", "superficie_ha", "superficie_prom_ha"]
hist_nacional = _clean_temporada(hist_nacional)
hist_nacional["anio_inicio"] = hist_nacional["temporada"].str.slice(0, 4).astype(int)

# 2) Incendios de magnitud (>=200ha) vs. total nacional
f3 = conaf_dir / "3.- Ocurrencia y Daño de Incendios de Magnitud, 1985 - 2024_octubre.xls"
magnitud = pd.read_excel(f3, sheet_name="Historico", header=8).iloc[:, 0:7]
magnitud.columns = ["temporada", "ocu_magnitud", "ocu_nacional", "ocu_pct", "dano_magnitud_ha", "dano_nacional_ha", "dano_pct"]
magnitud = _clean_temporada(magnitud)

print("Histórico nacional:", hist_nacional.shape)
print("Magnitud:", magnitud.shape)
hist_nacional.tail()''')

code('''def _wide_mes_to_long(path, sheet, value_name):
    """Las tablas 'según Mes' vienen en formato ancho: filas=mes, columnas=temporada."""
    df = pd.read_excel(path, sheet_name=sheet, header=8)
    df = df.rename(columns={df.columns[0]: "mes"})
    season_cols = [c for c in df.columns if isinstance(c, str) and len(c) == 5 and c[2] == "-"]
    df = df[["mes"] + season_cols]
    df = df[df["mes"].isin(["JULIO","AGOSTO","SEPTIEMBRE","OCTUBRE","NOVIEMBRE","DICIEMBRE",
                             "ENERO","FEBRERO","MARZO","ABRIL","MAYO","JUNIO"])]
    long = df.melt(id_vars="mes", var_name="temporada", value_name=value_name)
    long[value_name] = pd.to_numeric(long[value_name], errors="coerce")
    return long

ocu_mes = _wide_mes_to_long(
    conaf_dir / "6.- Ocurrencia Nacional de Incendios Forestales según Mes, 1985 - 2024_octubre.xls",
    "Historico", "n_incendios")
dano_mes = _wide_mes_to_long(
    conaf_dir / "5.- Daño Nacional de Incendios Forestales según Mes, 1985 - 2024_octubre.xlsx",
    "Histórico", "dano_ha")

print(ocu_mes.shape, dano_mes.shape)
ocu_mes.head()''')

code('''# Rango horario (formato ancho similar: fila=rango horario, columna=temporada)
f7 = conaf_dir / "7.- Ocurrencia nacional de Incendios Forestales según Rango Horario, 1985 - 2024_octubre.xlsx"
rango_horario = pd.read_excel(f7, sheet_name="RANGO HORARIO", header=8)
rango_horario = rango_horario.rename(columns={rango_horario.columns[0]: "rango_horario"})
rango_horario = rango_horario[~rango_horario["rango_horario"].isin(["DESC.", "TOTAL", None])].dropna(subset=["rango_horario"])
season_cols = [c for c in rango_horario.columns if isinstance(c, str) and len(c) <= 8 and "-" in c]
rango_horario = rango_horario[["rango_horario"] + season_cols]
rango_horario.head()''')

code('''def _causalidad(path, sheet, value_label):
    df = pd.read_excel(path, sheet_name=sheet, header=7)
    df = df.rename(columns={df.columns[0]: "causa"})
    df = df[df["causa"].notna() & (df["causa"] != "TOTAL")]
    total_col = df.columns[22]  # columna "Total" (causa + 21 años = posicion 22)
    out = df[["causa", total_col]].rename(columns={total_col: value_label})
    out[value_label] = pd.to_numeric(out[value_label], errors="coerce")
    return out.dropna()

causa_ocurrencia = _causalidad(
    conaf_dir / "8.- Distribución Nacional de la Ocurrencia (N°) de Incendios Forestales según Causalidad, 2003 - 2024_octubre.xls",
    "Nacional 2003-2023", "n_incendios")
causa_dano = _causalidad(
    conaf_dir / "9.- Distribución Nacional del Daño (ha) de Incendios Forestales según Causalidad, 2003 - 2024_octubre.xlsx",
    "Nacional 2003-2023", "dano_ha")

causa_ocurrencia''')

md("### 1.1 Visualizaciones CONAF")

code('''fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(hist_nacional["anio_inicio"], hist_nacional["n_incendios"])
axes[0].set_title("N° de incendios por temporada (1963-2024)")
axes[0].set_xlabel("Año de inicio de temporada"); axes[0].set_ylabel("N° incendios")

axes[1].plot(hist_nacional["anio_inicio"], hist_nacional["superficie_ha"], color="firebrick")
axes[1].set_title("Superficie afectada (ha) por temporada")
axes[1].set_xlabel("Año de inicio de temporada"); axes[1].set_ylabel("Hectáreas")
plt.tight_layout(); plt.show()''')

code('''mes_orden = ["JULIO","AGOSTO","SEPTIEMBRE","OCTUBRE","NOVIEMBRE","DICIEMBRE",
             "ENERO","FEBRERO","MARZO","ABRIL","MAYO","JUNIO"]
promedio_mes = ocu_mes.groupby("mes")["n_incendios"].mean().reindex(mes_orden)

plt.figure(figsize=(8, 4))
promedio_mes.plot(kind="bar", color="orange")
plt.title("Estacionalidad: promedio de incendios por mes (1985-2024)")
plt.ylabel("N° incendios promedio"); plt.xlabel("")
plt.tight_layout(); plt.show()''')

code('''plt.figure(figsize=(6, 5))
plt.pie(causa_ocurrencia["n_incendios"], labels=causa_ocurrencia["causa"], autopct="%1.1f%%")
plt.title("Causalidad de incendios, N° de eventos (2003-2023)")
plt.show()''')

md("""**Inconsistencias / limpieza detectadas en CONAF:**
- Los archivos traen encabezados de imprenta (logos, títulos repetidos) que hay que saltar manualmente por archivo — no hay un formato uniforme entre las 10 tablas.
- Filas de resumen (promedios, quinquenios) mezcladas con los datos y que hay que filtrar explícitamente.
- La categoría "Sin causa ingresada" solo existe para años recientes (aparece como NaN en años antiguos) — no es dato faltante real, es que la categoría no existía antes.
- Granularidad agregada: no hay forma de recuperar el evento individual (fecha exacta, comuna, coordenadas) desde estas tablas nacionales, salvo en el archivo de resumen por comuna (`10.-...xlsx`), que tiene jerarquía región/provincia/comuna con *forward-fill* y una hoja por temporada (40 hojas) — queda pendiente para anexo, no se procesa en detalle aquí.""")

# =========================================================================
# FIRMS
# =========================================================================
md("## 2. NASA FIRMS — detecciones satelitales de focos de calor")

code('''firms_dir = DATA / "nasafirms"
instrumentos = ["modis", "viirs_snpp", "viirs_noaa20", "viirs_noaa21"]

partes = []
for inst in instrumentos:
    for kind in ["fire_archive", "fire_nrt"]:
        f = firms_dir / inst / f"{kind}.csv"
        if f.exists():
            df = pd.read_csv(f)
            df["instrumento"] = inst
            df["origen"] = kind
            partes.append(df)

firms = pd.concat(partes, ignore_index=True)
firms["acq_date"] = pd.to_datetime(firms["acq_date"])
print("Total detecciones FIRMS:", len(firms))
firms.groupby("instrumento").size()''')

code('''firms.describe(include="all").T.head(15)''')

code('''por_anio = firms.groupby([firms["acq_date"].dt.year, "instrumento"]).size().unstack(fill_value=0)
por_anio.plot(figsize=(11, 4), marker=".")
plt.title("Detecciones FIRMS por año e instrumento")
plt.ylabel("N° detecciones"); plt.xlabel("Año")
plt.tight_layout(); plt.show()''')

md("""**Inconsistencias / limpieza detectadas en FIRMS:**
- `confidence` viene en dos escalas distintas: numérica 0-100 para MODIS, categórica (`l`/`n`/`h`) para VIIRS — hay que normalizar antes de filtrar por confianza.
- El archivo de NOAA-21 `fire_nrt.csv` no tiene columna `type`, a diferencia de los otros (se rellena con NaN al concatenar).
- FIRMS detecta cualquier foco de calor, no solo incendios forestales (quemas agrícolas, industriales) — el campo `type`/`confidence` ayuda a filtrar, pero no elimina el ruido por completo.
- `fire_nrt.csv` (near real-time) puede solaparse en fecha con la cola del `fire_archive.csv` si NASA reprocesa datos — conviene revisar duplicados por instrumento antes de un análisis final.""")

# =========================================================================
# DMC
# =========================================================================
md("## 3. DMC — estaciones meteorológicas (2000-2023)")

code('''dmc_dir = DATA / "dmc"
dmc_vars = {
    "temperatura": "temp_mean", "tmaxima": "tmax", "tminima": "tmin",
    "humedad": "humedad_mean", "rocio": "rocio_mean",
    "presion_qfe": "presion_qfe_mean", "presion_qff": "presion_qff_mean",
    "precip_6h": "precip_mm_dia_6h", "precip_24h": "precip_mm_dia_24h",
    "viento": ["viento_mean", "viento_max"],
}
# nombre real de la columna de valor en los CSV (antes de renombrar a algo unico por variable)
dmc_col_fuente = {"precip_6h": "precip_mm_dia", "precip_24h": "precip_mm_dia"}

def cargar_variable(nombre):
    archivos = sorted((dmc_dir / nombre).glob("*_daily.csv"))
    df = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in archivos], ignore_index=True)
    if nombre in dmc_col_fuente:
        df = df.rename(columns={dmc_col_fuente[nombre]: dmc_vars[nombre]})
    return df

dmc_frames = {nombre: cargar_variable(nombre) for nombre in dmc_vars}
for nombre, df in dmc_frames.items():
    print(f"{nombre:15s} {df.shape[0]:>8d} filas, {df['CodigoNacional'].nunique():>4d} estaciones, "
          f"{df['date'].min().date()} a {df['date'].max().date()}")''')

code('''# Registro único de estaciones (lat/lon) a partir de todas las variables
estaciones = pd.concat(
    [df[["CodigoNacional","nombreEstacion","latitud","longitud"]] for df in dmc_frames.values()]
).drop_duplicates("CodigoNacional").reset_index(drop=True)
print("N° estaciones DMC distintas (2000-2023):", len(estaciones))

plt.figure(figsize=(4.5, 8))
plt.scatter(estaciones["longitud"], estaciones["latitud"], s=8)
plt.title("Estaciones DMC (todas las variables)")
plt.xlabel("Longitud"); plt.ylabel("Latitud")
plt.tight_layout(); plt.show()''')

code('''# Fusion de variables en una sola tabla diaria por estacion (outer join sobre date+CodigoNacional)
id_cols = ["date", "CodigoNacional"]
dmc_daily = None
for nombre, df in dmc_frames.items():
    valor_cols = dmc_vars[nombre] if isinstance(dmc_vars[nombre], list) else [dmc_vars[nombre]]
    piece = df[id_cols + valor_cols]
    dmc_daily = piece if dmc_daily is None else dmc_daily.merge(piece, on=id_cols, how="outer")

dmc_daily = dmc_daily.merge(estaciones, on="CodigoNacional", how="left")
print(dmc_daily.shape)
dmc_daily.head()''')

md("""**Inconsistencias / limpieza detectadas en DMC:**
- Cobertura temporal desigual por variable: `agua24` solo hasta 2020, `tmaxima`/`tminima` hasta 2022, el resto hasta 2023 — el merge outer genera muchos NaN cuando una variable no tiene dato para esa estación/fecha.
- Cobertura espacial desigual: estaciones concentradas en ciudades/aeropuertos, con huecos grandes en zonas cordilleranas y rurales donde igual ocurren incendios.
- No llega a 2026 como FIRMS (limitación de la fuente, ver `FUENTES.md`) — se reemplazará por ERA5 cuando esté disponible para cubrir 2024-2026 y mejorar la resolución espacial (grilla vs. estación puntual).""")

# =========================================================================
# CRUCE FIRMS x DMC
# =========================================================================
md("""## 4. Cruce FIRMS × DMC

Ambos son datos puntuales (lat/lon + fecha), así que el cruce es un join espacial: a cada detección FIRMS se le asigna la estación DMC más cercana (vecino más cercano, distancia haversine), y luego se pega el clima de esa estación para la fecha de la detección.""")

code('''firms_dmc = firms[firms["acq_date"].dt.year <= 2023].copy()  # DMC no cubre despues de 2023

tree = BallTree(np.radians(estaciones[["latitud","longitud"]].values), metric="haversine")
dist, idx = tree.query(np.radians(firms_dmc[["latitude","longitude"]].values), k=1)
firms_dmc["estacion_cercana"] = estaciones["CodigoNacional"].values[idx.flatten()]
firms_dmc["dist_estacion_km"] = dist.flatten() * 6371

print("Distancia a la estación más cercana (km):")
print(firms_dmc["dist_estacion_km"].describe())''')

code('''cruce = firms_dmc.merge(
    dmc_daily.drop(columns=["nombreEstacion","latitud","longitud"]),
    left_on=["estacion_cercana", "acq_date"],
    right_on=["CodigoNacional", "date"],
    how="left",
)
print(cruce.shape)
print("% de detecciones con clima asignado (misma fecha, estación mas cercana):",
      round(100 * cruce["temp_mean"].notna().mean(), 1), "%")
cruce[["acq_date","latitude","longitude","instrumento","estacion_cercana","dist_estacion_km",
       "temp_mean","humedad_mean","viento_mean","precip_mm_dia_24h"]].head()''')

code('''plt.figure(figsize=(7, 4))
plt.hist(firms_dmc["dist_estacion_km"].clip(upper=200), bins=40)
plt.axvline(firms_dmc["dist_estacion_km"].median(), color="red", linestyle="--", label="mediana")
plt.title("Distancia de cada foco de calor a la estación DMC más cercana")
plt.xlabel("Distancia (km, recortado a 200)"); plt.ylabel("N° detecciones")
plt.legend(); plt.tight_layout(); plt.show()''')

md("""**Limitaciones del cruce (a resolver antes de modelar):**
- La distancia mediana a la estación más cercana es de varias decenas de km — en zonas sin estaciones cercanas el clima asignado es una aproximación gruesa. Esto se resuelve al incorporar ERA5 (grilla continua, sin huecos).
- El join usa la estación más cercana *en línea recta*, sin considerar si esa estación efectivamente tiene dato para esa fecha exacta (de ahí el `% de detecciones con clima asignado` — un NaN indica que la estación más cercana no registró esa variable ese día).
- Solo cubre FIRMS 2000-2023 por la limitación de cobertura temporal de DMC; el resto (2024-2026) queda sin clima asignado hasta reemplazar por ERA5.""")

md("""## 5. Próximos pasos
- Reemplazar/complementar DMC por ERA5 una vez termine la descarga (cobertura 2000-2026, grillado, sin huecos espaciales).
- Filtrar FIRMS por confianza y tipo para reducir falsos positivos (quemas agrícolas/industriales).
- Definir las preguntas de minería de datos (mínimo 3, al menos 1 supervisada y 1 no supervisada) a partir de estos hallazgos.""")

nb["cells"] = cells
nbf.write(nb, str(Path(__file__).parent.parent / "notebooks" / "datos.ipynb"))
print("notebook escrito,", len(cells), "celdas")
