"""Genera hito2/notebooks/era5_firms.ipynb (ERA5-Land + NASA FIRMS, preguntas del hito 1)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md('<a href="https://colab.research.google.com/github/fleqi/proyecto-mineria/blob/main/hito2/notebooks/era5_firms.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# Hito 2 — Clima (ERA5-Land) e incendios (NASA FIRMS, MODIS MCD64A1) en Chile

Este notebook responde las tres preguntas planteadas en el hito 1 con tres fuentes satelitales que reemplazan a las del hito 1 (CONAF, por su baja resolución, y las estaciones DMC, por sus huecos y cambios de cobertura):

- **ERA5-Land** (ECMWF, vía Google Earth Engine): reanálisis climático diario en una grilla de 0.1° (~10 km) que cubre todo Chile entre 2000 y 2026.
- **NASA FIRMS (MODIS)**: focos de calor detectados por satélite (~1 km), desde nov-2000. Usamos solo MODIS porque es el único sensor que cubre todo el periodo.
- **MODIS MCD64A1**: **superficie quemada** (500 m, con el día de quema), desde nov-2000. Es la variable que pide la pregunta 1.

| # | Pregunta (hito 1) | Técnica |
|---|---|---|
| P1 | ¿Es posible predecir la **superficie quemada mensual de una región** a partir de variables meteorológicas de este mes, de meses pasados y datos históricos anuales? | Regresión (supervisado) |
| P2 | ¿Qué **meses** se comportan atípicamente con respecto a variables históricas? ¿Coinciden con incendios detectados? | Clustering (no supervisado) |
| P3 | ¿Es posible clasificar en **periodos y regiones** situaciones de alto riesgo de incendio? ¿Qué variable meteorológica tiene un mayor peso en la predicción de incendios? | Clasificación (supervisado) |

**Dos escalas.** Los datos vienen a la mejor resolución común, **píxel 0.1° × día** (`pixel_dia`). Las preguntas P1 y P2 se plantean por **región × mes**, así que esa tabla se arma agregando los píxeles. P3 se responde en las dos escalas.""")

md("## 0. Configuración")

code('''import os, sys, subprocess
from pathlib import Path

EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    if not Path("/content/proyecto-mineria").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/fleqi/proyecto-mineria", "/content/proyecto-mineria"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "plotly"], check=True)
    REPO = Path("/content/proyecto-mineria")
else:
    REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == "notebooks" else Path.cwd()

DATA = REPO / "hito1" / "data"
H2 = REPO / "hito2" / "data"
print(REPO, DATA.exists())''')

code('''import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"  # tambien en los procesos de joblib
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.dpi"] = 100
SEED = 0
# paleta categorica (validada para daltonismo); el orden es fijo: cluster 0 -> azul, 1 -> naranjo, ...
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARCADORES = ["o", "s", "^", "D"]
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=PAL)
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False

import plotly.express as px
import plotly.io as pio
pio.renderers.default = "colab" if EN_COLAB else "notebook_connected"''')

# =========================================================================
md("""## 1. Datos
La lectura, limpieza y unión de las fuentes se hace en el notebook [`preprocesamiento.ipynb`](preprocesamiento.ipynb), que genera dos tablas:
- **`pixel_dia_*.csv`** (5 partes por bloques de años, con las mismas columnas): una fila por **píxel 0.1° × día**, con el clima del día, los antecedentes (lluvia de los días previos, racha seca), el historial de fuego del píxel, anomalías climáticas (`z_*`), los focos FIRMS y el área quemada MCD64A1. Las filas `region = "CHILE"` son la media nacional diaria de temperatura y precipitación.
- **`focos.csv`**: los focos FIRMS limpios, uno por fila, con su píxel, su región y el clima de ese píxel ese día.

**La tabla píxel-día es una muestra.** Chile tiene ~73 millones de píxel-días, y más del 99,9 % sin fuego. Están **todos** los píxel-días con fuego (focos o área quemada, `peso = 1`) y una muestra aleatoria de 10 sin fuego por cada uno con fuego (`peso ≈ 92`). Por eso:
- los **totales de fuego** (focos, área quemada) se obtienen sumando, sin pesos, y son exactos;
- los **promedios** de clima y las **tasas** se calculan ponderando por `peso`.

Resumen de la limpieza (detalle en el notebook de preprocesamiento):
- **FIRMS:** se conservan los focos `type == 0` (vegetación) con `confidence >= 30` y se eliminan las **fuentes persistentes** detectadas con DBSCAN espacial (clusters compactos, ≤ 2 km, activos en ≥ 10 años: fundiciones, faenas mineras, plantas industriales). Se descartan los focos fuera de Chile.
- **ERA5-Land y MCD64A1:** solo píxeles cuyo centro está en Chile; cada píxel lleva la región que contiene su centro (13 regiones históricas: XV→I, XIV→X, XVI→VIII).""")

code('''REGIONES = ["I", "II", "III", "IV", "V", "RM", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
tabla = pd.concat([pd.read_csv(f, parse_dates=["fecha"]) for f in sorted(H2.glob("pixel_dia_*.csv"))], ignore_index=True)
nac = tabla.loc[tabla.region == "CHILE", ["fecha", "t2m_mean", "tp_sum"]].reset_index(drop=True)   # media nacional diaria
# las filas CHILE tienen columnas vacias, que al leer el CSV vuelven float las columnas enteras
pix = (tabla[tabla.region != "CHILE"]
      .astype({"pixel": int, "focos": int, "dias_sin_lluvia": int, "anio": int, "mes_num": int, "doy": int, "temporada": int})
      .reset_index(drop=True))
del tabla
pix["fuego"] = ((pix.focos > 0) | (pix.area_quemada_km2 > 0)).astype(int)
firms = pd.read_csv(H2 / "focos.csv")
print(f"píxel-días: {len(pix):,} filas ({pix.fuego.sum():,} con fuego) que representan {pix.peso.sum():,.0f} píxel-días reales")
print(f"tasa real de píxel-días con fuego: {np.average(pix.fuego, weights=pix.peso):.3%} | filas CHILE: {len(nac):,} | focos: {len(firms):,}")
pix.head()''')

md("""### 1.1 Tabla región × mes
Para P1 y P2 agregamos los píxel-días por región y mes:
- **Fuego (exacto):** focos y superficie quemada sumados.
- **Clima del mes (estimado con la muestra):** media ponderada por `peso` de las variables diarias de los píxeles de la región. Las sumas mensuales (lluvia en mm, radiación solar en MJ/m², evaporación en mm) son la media diaria × días del mes; los días secos (< 1 mm) y cálidos (máx > 30 °C) son la fracción ponderada × días del mes.
- **Meses pasados:** la lluvia acumulada de los 90, 180 y 365 días previos, promediada en el mes (≈ lluvia de los 3, 6 y 12 meses previos); humedad de suelo y T máx del mes anterior.

Cada región-mes se estima con decenas o cientos de píxel-días (menos en las regiones chicas, como RM y V), así que el clima mensual tiene algo de ruido de muestreo.""")

code('''pix["mes"] = pix.fecha.dt.to_period("M")
pix["dia_seco"], pix["dia_calido"] = (pix.tp_sum < 1).astype(float), (pix.t2m_max > 30).astype(float)
MEDIAS = {"t2m_mean": "t2m_mean", "t2m_max": "t2m_max_mean", "t2m_min": "t2m_min_mean", "tp_sum": "tp_dia",
          "rh_mean": "rh_mean", "rh_min": "rh_min_mean", "ws10_mean": "ws10_mean", "ws10_max": "ws10_max_mean",
          "swvl1": "swvl1_mean", "ssrd_sum": "ssrd_dia", "evap": "evap_dia", "dia_seco": "frac_secos",
          "dia_calido": "frac_calidos", "dias_sin_lluvia": "dias_sin_lluvia", "tp_prev90": "tp_prev3",
          "tp_prev180": "tp_prev6", "tp_prev365": "tp_prev12"}
X, w = pix[list(MEDIAS)], pix.peso
llave = [pix.region, pix.mes]
df = (X.fillna(0).mul(w, axis=0).groupby(llave).sum() / X.notna().mul(w, axis=0).groupby(llave).sum()).rename(columns=MEDIAS)
dias = df.index.get_level_values("mes").days_in_month.values
for diaria, mensual in [("tp_dia", "tp_mes"), ("ssrd_dia", "ssrd_mes"), ("evap_dia", "evap_mes"),
                        ("frac_secos", "dias_secos"), ("frac_calidos", "dias_calidos")]:
    df[mensual] = df.pop(diaria) * dias
df = df.join(pix.groupby(llave).agg(focos=("focos", "sum"), frp=("frp", "sum"), area_quemada_km2=("area_quemada_km2", "sum"),
                                   n_filas=("peso", "size"))).reset_index().sort_values(["region", "mes"])
g = df.groupby("region")
df["swvl1_prev1"], df["t2m_max_prev1"] = g.swvl1_mean.shift(1), g.t2m_max_mean.shift(1)
df["anio"], df["mes_num"] = df.mes.dt.year, df.mes.dt.month
df["temporada"] = df.anio + (df.mes_num >= 7)  # temporada jul-jun (temporada 2017 = jul-2016 a jun-2017)
df["log_focos"], df["log_area"] = np.log1p(df.focos), np.log1p(df.area_quemada_km2)
df = df.reset_index(drop=True)
assert len(df) == 13 * 306
print(df.shape, "| píxel-días por región-mes: mínimo", df.n_filas.min(), "mediana", int(df.n_filas.median()))
df.head()''')

md("""**Focos vs superficie quemada.** FIRMS cuenta focos activos; MCD64A1 mide la cicatriz. Compararlos dice qué tan buen *proxy* es cada uno del otro.""")

code('''from scipy.stats import spearmanr
temp_fa = df.groupby("temporada")[["focos", "area_quemada_km2"]].sum()
print(f"Spearman focos vs área quemada — región-mes: {spearmanr(df.focos, df.area_quemada_km2).statistic:.2f} | "
      f"por temporada (Chile): {spearmanr(temp_fa.focos, temp_fa.area_quemada_km2).statistic:.2f}")
print(f"región-meses sin área quemada: {(df.area_quemada_km2 == 0).mean():.0%} | sin focos: {(df.focos == 0).mean():.0%}")
df.drop(columns=["n_filas"]).describe().T.round(2)''')

# =========================================================================
md("""## 2. Exploración

### 2.1 La tendencia de temperatura del hito 1, corregida
En el hito 1, el promedio de las estaciones DMC daba una tendencia de **−0,52 °C/década**. ERA5-Land promedia todo el territorio de forma homogénea (sin estaciones que aparecen o desaparecen), así que permite revisar ese resultado. Usamos las filas `CHILE` (media nacional diaria, ponderada por el área de cada píxel).""")

code('''nac_a = (nac[(nac.fecha.dt.year >= 2000) & (nac.fecha.dt.year <= 2025)]
         .groupby(nac.fecha.dt.year).agg(t=("t2m_mean", "mean"), tp=("tp_sum", "sum")))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, col, lab, color in [(ax[0], "t", "Temperatura media (°C)", "tab:red"), (ax[1], "tp", "Precipitación anual (mm)", "tab:blue")]:
    a.plot(nac_a.index, nac_a[col], marker="o", color=color)
    p = np.polyfit(nac_a.index, nac_a[col], 1)
    a.plot(nac_a.index, np.polyval(p, nac_a.index), "--", color="gray",
           label=f"tendencia {p[0]*10:+.2f} {'°C' if col == 't' else 'mm'}/década")
    a.set(title=lab + " — Chile, ERA5-Land", xlabel="Año"); a.legend()
    print(f"{lab}: {p[0]*10:+.3f} por década")
plt.tight_layout()''')

md("""Con ERA5-Land, la tendencia de la temperatura media nacional 2000–2025 es de **+0,28 °C/década**: positiva y en línea con lo que reporta la DMC. La tendencia negativa del hito 1 (−0,52 °C/década) era un artefacto de la red de estaciones, que fue cambiando de composición en el tiempo. La precipitación anual cae ~53 mm/década, lo que refleja la megasequía.""")

md("### 2.2 Estacionalidad y distribución del fuego")

code('''fig, ax = plt.subplots(1, 3, figsize=(17, 4))
clim = df.groupby("mes_num")[["focos", "area_quemada_km2", "t2m_max_mean"]].mean()
ax[0].bar(clim.index - 0.2, clim.focos, width=0.4, color=PAL[1], label="focos")
ax[0].bar(clim.index + 0.2, clim.area_quemada_km2, width=0.4, color=PAL[7], label="área quemada (km²)")
ax[0].set(title="Media por mes (región promedio)", xlabel="Mes"); ax[0].legend(fontsize=8, loc="upper center")
a2 = ax[0].twinx(); a2.plot(clim.index, clim.t2m_max_mean, "k-o", ms=3); a2.set_ylabel("T máx media (°C)")
reg_tot = df.groupby("region")[["focos", "area_quemada_km2"]].sum().reindex(REGIONES)
reg_tot.plot.bar(ax=ax[1], color=[PAL[1], PAL[7]], logy=True, rot=0)
ax[1].set(title="Totales 2001-2026 por región", xlabel=""); ax[1].legend(["focos", "área quemada (km²)"], fontsize=8)
temp = df.groupby("temporada")[["focos", "area_quemada_km2"]].sum().loc[2002:2026]
ax[2].bar(temp.index, temp.area_quemada_km2, color=PAL[7]); ax[2].set(title="Área quemada por temporada (jul-jun)", ylabel="km²")
a3 = ax[2].twinx(); a3.plot(temp.index, temp.focos, "o-", color=PAL[1], ms=3); a3.set_ylabel("focos")
plt.tight_layout()
print("región-meses sin área quemada:", (df.area_quemada_km2 == 0).mean().round(3))''')

md("""- **La superficie quemada es más estacional que los focos.** El 72 % del área quemada ocurre entre enero y marzo; los focos, en cambio, se reparten entre enero y mayo, porque incluyen las quemas agrícolas de otoño, que dejan poca cicatriz.
- **Cuatro regiones concentran el ~85 % del área quemada:** IX (37 %), VIII (26 %), VII (15 %) y VI (8 %). Del norte árido (I–IV) prácticamente no hay área quemada.
- **Las temporadas 2017 y 2023 son extremas** (5.156 y 4.365 km², contra 2.346 de la siguiente). Corresponden a los megaincendios de Maule/O'Higgins y de Ñuble/Biobío/Araucanía.
- **La distribución es muy asimétrica:** el 70 % de los región-meses no tiene área quemada y unos pocos tienen cientos de km². Por eso en P1 modelamos `log(1 + km²)`.""")

md("""### 2.3 ¿Dónde y cuándo hay fuego?
Los dos mapas de calor muestran el patrón medio región × mes calendario de los focos (izquierda) y de la superficie quemada (derecha). La escala es logarítmica, porque los meses extremos tienen cientos de veces más fuego que un mes típico.""")

code('''from matplotlib.colors import LogNorm
ORDEN_MES = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]  # temporada jul-jun
NOM_MES = ["jul", "ago", "sep", "oct", "nov", "dic", "ene", "feb", "mar", "abr", "may", "jun"]
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
for a, col, titulo, unidad in [(ax[0], "focos", "Focos medios por región y mes", "focos / mes"),
                               (ax[1], "area_quemada_km2", "Superficie quemada media por región y mes", "km² / mes")]:
    rm = df.pivot_table(index="region", columns="mes_num", values=col, aggfunc="mean").reindex(index=REGIONES, columns=ORDEN_MES)
    sns.heatmap(rm + 0.1, ax=a, cmap="Oranges", norm=LogNorm(), xticklabels=NOM_MES, cbar_kws={"label": unidad})
    a.set(title=titulo, xlabel="", ylabel="Región (norte → sur)")
plt.tight_layout()''')

md("""Hay **dos patrones distintos**:
- En la zona central (V, RM, VI, VII) el fuego se concentra en **dic–feb**: entre 61 % y 86 % del área quemada de esas regiones cae en verano. Es la temporada de incendios forestales.
- En el sur agrícola (IX y X) el máximo está en **mar–may**: el 67 % del área quemada de la IX y el 55 % de la X son de otoño, y en los focos la proporción es parecida. Corresponde a las quemas agrícolas y de desechos forestales de otoño, que FIRMS detecta y que en la Araucanía también dejan cicatrices visibles para MCD64A1. La VIII es un caso mixto (65 % del área en verano, pero 51 % de los focos en otoño).

La sección 6 separa estos dos tipos de fuego con clustering de eventos.""")

md("""### 2.4 ¿Qué variables se relacionan con el fuego? (píxel × día)
A la escala más fina hay que separar dos preguntas:
- **Ocurrencia:** ¿el clima de un día cualquiera se relaciona con que *haya* fuego en el píxel? Se usan todos los píxel-días, ponderados por `peso`.
- **Severidad:** **cuando hay fuego**, ¿el clima se relaciona con *cuánto* se quema? Se usan solo los píxel-días con área quemada (todos con peso 1), con Spearman porque el área es muy asimétrica.""")

code('''VARS_PX = ["t2m_max", "t2m_min", "tp_sum", "rh_min", "ws10_max", "swvl1", "ssrd_sum",
           "tp_prev30", "tp_prev180", "dias_sin_lluvia", "t2m_max_prev7", "rh_min_prev7", "focos_prev365", "area_prev365"]

def corr_ponderada(d, cols, w):
    d = d[cols + [w]].dropna()
    c = np.cov(d[cols].T, aweights=d[w])
    s = np.sqrt(np.diag(c))
    return pd.DataFrame(c / np.outer(s, s), index=cols, columns=cols)

con_area = pix[pix.area_quemada_km2 > 0]
rel = pd.DataFrame({
    "ocurrencia (Pearson ponderado con fuego)": corr_ponderada(pix, VARS_PX + ["fuego"], "peso")["fuego"].drop("fuego"),
    "severidad (Spearman con área, solo días con área)": con_area[VARS_PX + ["area_quemada_km2"]].corr(method="spearman")["area_quemada_km2"].drop("area_quemada_km2"),
})
fig, ax = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.6, 1]})
sns.heatmap(corr_ponderada(pix, VARS_PX, "peso"), ax=ax[0], cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6})
ax[0].set_title("Correlación entre variables (ponderada, píxel-día)")
sns.heatmap(rel, ax=ax[1], cmap="RdBu_r", vmin=-0.4, vmax=0.4, annot=True, fmt=".2f", annot_kws={"size": 8})
ax[1].set_title(f"Relación con el fuego\\n({len(con_area):,} píxel-días con área quemada)")
ax[1].set_xticklabels(["ocurrencia", "severidad"], rotation=0)
plt.tight_layout()''')

md("""La correlación con la **ocurrencia** sale cercana a cero para todas las variables. No significa que el clima no importe: con un evento que ocurre en ~0,1 % de los píxel-días, la correlación de Pearson queda acotada a valores chicos aunque el efecto sea grande. Una medida más clara es la **tasa de fuego por decil** de cada variable: cuántas veces más frecuente es el fuego en los días más extremos.""")

code('''def tasa_por_decil(var):
    d = pix[[var, "fuego", "peso"]].dropna()
    d["decil"] = pd.qcut(d[var], 10, duplicates="drop")
    return d.groupby("decil", observed=True).apply(lambda g: np.average(g.fuego, weights=g.peso) * 100)

VARS_DECIL = ["t2m_max", "rh_min", "dias_sin_lluvia", "tp_prev30", "swvl1", "ws10_max", "ssrd_sum", "t2m_max_prev7", "focos_prev365"]
fig, axs = plt.subplots(3, 3, figsize=(15, 10))
razon = {}
for a, v in zip(axs.flat, VARS_DECIL):
    t = tasa_por_decil(v)
    a.bar(range(len(t)), t.values, color=PAL[1])
    a.set_xticks(range(len(t)), [f"{i.mid:.1f}" for i in t.index], rotation=45, fontsize=7)
    a.set(title=v, ylabel="% píxel-días con fuego")
    razon[v] = max(t.iloc[-1], t.iloc[0]) / max(min(t.iloc[-1], t.iloc[0]), 1e-6) * np.sign(t.iloc[-1] - t.iloc[0])
plt.tight_layout()
print("cuántas veces más fuego en el decil extremo (+: más fuego en valores altos, -: en valores bajos):")
print(pd.Series(razon).round(1).sort_values().to_string())''')

md("""- **Ocurrencia.** Medido por deciles, el clima sí importa. En el decil más caluroso de T máx hay ~70 veces más fuego que en el más frío, y en la semana más calurosa (`t2m_max_prev7`) ~38 veces más. También hay más fuego con más radiación (días despejados), con poca lluvia en los 30 días previos (4,5 veces) y con humedad mínima baja (3,2 veces). El historial del píxel pesa mucho (`focos_prev365`, 30 veces): los lugares que ya se quemaron se vuelven a quemar.
- **Cuidado con la geografía.** Varias de estas razones mezclan clima con lugar. Por ejemplo, el fuego es ~9 veces más frecuente con suelo *húmedo*, porque el norte desértico tiene suelo seco pero no tiene vegetación que quemar. Los modelos de P3 separan lugar y clima.
- **Severidad.** Cuando hay fuego, el clima sí se correlaciona con *cuánto* se quema, y con el signo esperado: más área con más calor (también de la semana previa), más días sin lluvia y más radiación; menos área con más humedad del aire y del suelo y con lluvia previa (Spearman ~0,15–0,25 en valor absoluto).

**Conclusión de la exploración:** el clima influye poco en *si* hay fuego en un píxel un día dado (eso depende sobre todo de la ignición, casi siempre humana), pero sí en *cuánto* se quema una vez que hay fuego. Por eso P1 apunta a la superficie quemada.""")

md("""### 2.5 Correlaciones a escala región × mes""")

code('''VARS_CLIMA = ["t2m_mean", "t2m_max_mean", "t2m_min_mean", "tp_mes", "dias_secos", "dias_calidos",
              "rh_mean", "rh_min_mean", "ws10_mean", "ws10_max_mean", "swvl1_mean", "ssrd_mes", "evap_mes",
              "dias_sin_lluvia", "tp_prev3", "tp_prev6", "tp_prev12", "swvl1_prev1", "t2m_max_prev1"]
plt.figure(figsize=(13, 10))
sns.heatmap(df[VARS_CLIMA + ["log_focos", "log_area"]].corr(method="spearman"), cmap="RdBu_r", vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 6})
plt.title("Correlación de Spearman, región-mes"); plt.tight_layout()''')

md("""A escala región-mes, las variables climáticas se correlacionan mucho entre sí. La temperatura, la radiación y los días secos van juntos, en sentido opuesto a la lluvia y las humedades: ese eje cálido-seco ↔ frío-húmedo es el que reaparece en el PCA de la sección 4. La superficie quemada (`log_area`) se correlaciona con los focos (0,60) y aumenta con la temperatura (~0,3), pero **casi no se relaciona con la humedad ni con la lluvia**, e incluso aumenta levemente con la lluvia de los 12 meses previos. No es que la sequedad no importe: entre regiones, el norte es el más seco y casi no tiene fuego porque no tiene vegetación. Esa mezcla de clima y geografía es la razón para trabajar con **anomalías** en P2 y para incluir la región en los modelos de P1 y P3.""")

# =========================================================================
md("""## 3. Pregunta 1 — ¿Se puede predecir la superficie quemada mensual de una región?

**Variable objetivo:** `log(1 + superficie quemada en km²)` del región-mes (MCD64A1). Se usa el logaritmo porque la superficie es muy asimétrica: la mayoría de los región-meses tiene 0 o casi 0 km² y unos pocos tienen cientos.

**Atributos**, en los tres grupos que menciona la pregunta:
- *Variables meteorológicas de este mes:* las 14 variables del mes (temperatura, lluvia, días secos y cálidos, humedad, viento, humedad de suelo, radiación, evaporación, racha seca).
- *Meses pasados:* lluvia acumulada de los ~3, 6 y 12 meses previos; humedad de suelo y T máx del mes anterior.
- *Datos históricos anuales:* superficie quemada del mes anterior, del mismo mes del año anterior y de los 12 meses previos; climatología de superficie quemada de esa región en ese mes calendario (calculada **solo con años de entrenamiento**); región (one-hot) y mes del año (seno y coseno).

**Partición temporal:** entrenamiento con las temporadas 2001–2018 y prueba con 2019–2026. Una partición aleatoria filtraría información, porque los meses consecutivos están correlacionados. Los hiperparámetros se eligen con `GridSearchCV` y `GroupKFold` por temporada, de modo que nunca se valida con meses de una temporada usada para entrenar.

**Modelos comparados:** Dummy (media), regresión Ridge, KNN, árbol de decisión, Random Forest y Gradient Boosting (HistGB).
**Métricas:** RMSE y MAE en escala log, R², y correlación de Spearman entre la superficie predicha y la real.""")

code('''from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn import metrics
from scipy.stats import spearmanr

d1 = df.copy()
d1["mes_sin"] = np.sin(2 * np.pi * d1.mes_num / 12)
d1["mes_cos"] = np.cos(2 * np.pi * d1.mes_num / 12)
d1 = d1.sort_values(["region", "mes"])
g1 = d1.groupby("region")
d1["log_area_prev1"] = g1.log_area.shift(1)
d1["log_area_prev12"] = g1.log_area.shift(12)
d1["log_area_12m"] = np.log1p(g1.area_quemada_km2.transform(lambda s: s.shift(1).rolling(12).sum()))
d1["log_focos_prev1"] = g1.log_focos.shift(1)
d1 = d1.dropna(subset=["tp_prev12", "log_area_prev12", "log_area_12m"])

CORTE = 2018
tr1, te1 = d1[d1.temporada <= CORTE].copy(), d1[d1.temporada > CORTE].copy()
clim_area = tr1.groupby(["region", "mes_num"]).log_area.mean().rename("log_area_clim")
tr1 = tr1.join(clim_area, on=["region", "mes_num"]); te1 = te1.join(clim_area, on=["region", "mes_num"])
print(f"train: {len(tr1)} region-meses (temporadas {tr1.temporada.min()}-{CORTE}) | test: {len(te1)} ({CORTE+1}-{te1.temporada.max()})")

HIST = ["log_area_prev1", "log_area_prev12", "log_area_12m", "log_area_clim", "log_focos_prev1", "mes_sin", "mes_cos"]
NUM1, CAT = VARS_CLIMA + HIST, ["region"]

def preproc(num, cat):
    t = [("num", StandardScaler(), num)]
    if cat:
        t.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(t)

REGRESORES = {
    "Dummy (media)": (DummyRegressor(), {}),
    "Ridge": (Ridge(), {"m__alpha": [0.1, 1, 10, 100]}),
    "KNN": (KNeighborsRegressor(), {"m__n_neighbors": [5, 15, 31], "m__weights": ["uniform", "distance"]}),
    "Árbol": (DecisionTreeRegressor(random_state=SEED), {"m__max_depth": [4, 8, None], "m__min_samples_leaf": [5, 20]}),
    "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
                      {"m__min_samples_leaf": [1, 5], "m__max_features": ["sqrt", 0.5]}),
    "HistGB": (HistGradientBoostingRegressor(random_state=SEED),
               {"m__learning_rate": [0.03, 0.1], "m__max_leaf_nodes": [15, 31], "m__l2_regularization": [0, 1]}),
}

def ajustar(modelos, num, cat, tr, y, scoring):
    out = {}
    for nombre, (est, grid) in modelos.items():
        gs = GridSearchCV(Pipeline([("pre", preproc(num, cat)), ("m", est)]), grid, scoring=scoring,
                          cv=GroupKFold(5), n_jobs=-1)
        gs.fit(tr[num + cat], tr[y], groups=tr.temporada)
        out[nombre] = gs
    return out

reg1 = ajustar(REGRESORES, NUM1, CAT, tr1, "log_area", "neg_root_mean_squared_error")
filas = []
for nombre, gs in reg1.items():
    p = gs.predict(te1[NUM1 + CAT])
    filas.append({"modelo": nombre, "RMSE CV": -gs.best_score_,
                  "RMSE test": metrics.root_mean_squared_error(te1.log_area, p),
                  "MAE test": metrics.mean_absolute_error(te1.log_area, p),
                  "R2 test": metrics.r2_score(te1.log_area, p),
                  "Spearman test": spearmanr(te1.log_area, p).statistic,
                  "mejores parámetros": gs.best_params_})
res1 = pd.DataFrame(filas).set_index("modelo")
res1.round(3)''')

md("""**¿El clima aporta algo por encima del historial?** Repetimos el mejor modelo con tres subconjuntos de atributos: solo historial (región, mes y fuego pasado), solo clima (sin región, mes ni fuego pasado) y ambos.""")

code('''mejor1 = res1.drop("Dummy (media)")["RMSE test"].idxmin()
print("mejor modelo:", mejor1)
SUBS = {"solo historial": (HIST, ["region"]), "solo clima": (VARS_CLIMA, []), "clima + historial": (NUM1, ["region"])}
abl = []
for nombre, (num, cat) in SUBS.items():
    gs = ajustar({mejor1: REGRESORES[mejor1]}, num, cat, tr1, "log_area", "neg_root_mean_squared_error")[mejor1]
    p = gs.predict(te1[num + cat])
    abl.append({"atributos": nombre, "RMSE test": metrics.root_mean_squared_error(te1.log_area, p),
                "R2 test": metrics.r2_score(te1.log_area, p), "Spearman": spearmanr(te1.log_area, p).statistic})
pd.DataFrame(abl).set_index("atributos").round(3)''')

code('''best = reg1[mejor1].best_estimator_
te1["pred"] = best.predict(te1[NUM1 + CAT])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].scatter(te1.log_area, te1.pred, s=8, alpha=0.4)
lim = te1.log_area.max() + 0.5
ax[0].plot([0, lim], [0, lim], "k--"); ax[0].set(xlabel="log(1 + km²) real", ylabel="predicho", title=f"{mejor1} — test {CORTE+1}-2026")
for r, c in [("VIII", "tab:red"), ("VII", "tab:orange"), ("V", "tab:blue")]:
    s = te1[te1.region == r].sort_values("mes")
    ax[1].plot(s.mes.dt.to_timestamp(), np.expm1(s.log_area), color=c, label=f"{r} real")
    ax[1].plot(s.mes.dt.to_timestamp(), np.expm1(s.pred), "--", color=c, label=f"{r} predicho")
ax[1].set(yscale="symlog", title="Superficie quemada mensual: real vs predicha", ylabel="km²"); ax[1].legend(ncol=3, fontsize=8)
plt.tight_layout()''')

code('''pi1 = permutation_importance(best, te1[NUM1 + CAT], te1.log_area, n_repeats=10, random_state=SEED,
                             scoring="neg_root_mean_squared_error", n_jobs=-1)
imp1 = pd.Series(pi1.importances_mean, index=NUM1 + CAT).sort_values()
print(imp1.tail(10).round(4).to_string())
imp1.tail(15).plot.barh(figsize=(7, 5), title=f"Importancia por permutación (aumento de RMSE) — {mejor1}")
plt.tight_layout()''')

code('''fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
sns.boxplot(data=te1.assign(residuo=te1.pred - te1.log_area), x="region", y="residuo", order=REGIONES,
            color=PAL[0], showfliers=True, fliersize=2, ax=ax[0])
ax[0].axhline(0, color="gray", lw=1); ax[0].set(title="Residuo (predicho − real) por región, test", ylabel="error en log(1 + km²)")
err_mes = te1.assign(abs_err=(te1.pred - te1.log_area).abs()).groupby("mes_num").abs_err.mean().reindex(ORDEN_MES)
ax[1].bar(NOM_MES, err_mes.values, color=PAL[0]); ax[1].set(title="Error absoluto medio por mes del año", ylabel="MAE (log)")
plt.tight_layout()''')

md("""Los errores se concentran en las regiones con más fuego (VI a IX) y en **diciembre–marzo**, donde el error medio es 2 a 3 veces el de invierno. La mediana del residuo es positiva en casi todas las regiones: el modelo **sobreestima un poco los meses típicos**, pero en los extremos (los puntos bajo cero en VIII y IX) **subestima mucho**.""")

code('''# casos cualitativos: mayores subestimaciones del modelo
te1["error"] = te1.pred - te1.log_area
cols = ["region", "mes", "area_quemada_km2", "pred_km2", "error", "focos", "t2m_max_mean", "rh_min_mean", "ws10_max_mean", "tp_prev6"]
print("Mayores subestimaciones (el modelo no anticipó el evento):")
display(te1.assign(pred_km2=np.expm1(te1.pred)).nsmallest(8, "error")[cols].round(2))''')

md("""**Respuesta P1.**
- **Sí se puede predecir el orden de magnitud de la superficie quemada mensual.** En temporadas nunca vistas (2019–2026), Random Forest obtiene R² = 0,54 y Spearman = 0,64 sobre `log(1 + km²)` (RMSE 0,78, contra 1,15 del Dummy). Ridge, KNN y HistGB quedan muy cerca; el árbol individual es el peor modelo no trivial.
- **Los tres grupos de variables aportan, pero ninguno basta solo.** Con solo historial se llega a R² = 0,50; con solo clima, a R² = 0,49 (el clima ya codifica región y estación). Juntos llegan a R² = 0,54. Por permutación domina la **climatología de superficie quemada de la región y el mes** (el "dato histórico anual"); le siguen el fuego del mes anterior y, entre las meteorológicas, los **días sin lluvia**, el **viento**, la **lluvia de los 3 y 12 meses previos**, la humedad de suelo y la T máx del mes anterior.
- **Los errores (análisis cualitativo) están en los extremos.** La peor subestimación es febrero de 2023 en Biobío: 2.167 km² reales contra 15 predichos. El modelo reconoce un mes de riesgo (T máx alta, humedad mínima ~31 %), pero no la magnitud del megaincendio, que depende de la ignición y de la propagación. También falla en eventos fuera de temporada (Aysén feb-2019, Valparaíso jul-2019 y nov-2019).
- **Comparación con focos.** En la versión anterior de este notebook, el mismo planteamiento con focos como objetivo llegaba a R² ≈ 0,70, pero los focos mezclan incendios con quemas agrícolas. La superficie quemada es la variable que pide la pregunta, y es más difícil de predecir porque está dominada por unos pocos incendios grandes.
- **Conclusión:** la meteorología mensual sirve para anticipar *cuánta* superficie quemada esperar en general, pero no los eventos catastróficos.""")

md("""## 4. Pregunta 2 — Outliers con clustering: ¿qué meses son climáticamente atípicos? ¿Coinciden con incendios?

**Preprocesamiento: anomalías.** Comparar enero con julio directamente no dice nada sobre atipicidad ("con respecto a variables históricas"). Por eso cada variable se transforma en un **z-score respecto a la climatología de su región y mes calendario** (media y desviación de 2001–2020). Por ejemplo, un enero de la VII región con `z(t2m_max) = +2` es un enero inusualmente caluroso *para esa región*.

**Clustering.**
- K-Means con *k* entre 2 y 10, eligiendo *k* por coeficiente de silueta y método del codo. Lo comparamos con clustering jerárquico aglomerativo (Ward).
- Un mes se considera **atípico** si está lejos de su centroide (distancia sobre el percentil 95). Lo contrastamos con **DBSCAN**, que marca outliers como ruido sin necesidad de fijar *k*.

**¿Coinciden con incendios detectados?** Definimos un **mes con incendios anómalos**: focos FIRMS sobre el percentil 90 de esa región y mes calendario (con al menos 1 foco). Usamos los focos porque la pregunta habla de incendios *detectados*. Luego medimos:
- la tasa de incendios anómalos por cluster y en los meses atípicos versus los normales (*lift* y prueba χ²);
- un **clasificador binario** que predice "incendio anómalo" a partir de las anomalías climáticas.""")

code('''ANOM = ["t2m_max_mean", "t2m_min_mean", "tp_mes", "rh_min_mean", "ws10_max_mean", "swvl1_mean", "ssrd_mes", "tp_prev6"]
d2 = df.dropna(subset=ANOM).copy()
base = d2[d2.anio <= 2020].groupby(["region", "mes_num"])[ANOM].agg(["mean", "std"])
for v in ANOM:
    mu = d2.set_index(["region", "mes_num"]).index.map(base[(v, "mean")])
    sd = d2.set_index(["region", "mes_num"]).index.map(base[(v, "std")])
    d2[f"z_{v}"] = (d2[v].values - np.asarray(mu)) / np.asarray(sd)
Z = [f"z_{v}" for v in ANOM]
d2 = d2.replace([np.inf, -np.inf], np.nan).dropna(subset=Z)
d2[Z] = d2[Z].clip(-5, 5)  # tp en regiones desérticas tiene std ~0
# incendio anomalo: focos sobre el p90 de su region y mes calendario
p90 = d2[d2.anio <= 2020].groupby(["region", "mes_num"]).focos.quantile(0.9).rename("focos_p90")
d2 = d2.join(p90, on=["region", "mes_num"])
d2["incendio_anomalo"] = ((d2.focos > d2.focos_p90) & (d2.focos >= 1)).astype(int)
print(d2.shape, "| tasa de incendio anómalo:", d2.incendio_anomalo.mean().round(3))''')

code('''from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

X2 = d2[Z].values
ks = range(2, 11)
inercia, sil_km, sil_ag = [], [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=SEED).fit(X2)
    inercia.append(km.inertia_)
    sil_km.append(metrics.silhouette_score(X2, km.labels_, sample_size=3000, random_state=SEED))
    ag = AgglomerativeClustering(k, linkage="ward").fit(X2)
    sil_ag.append(metrics.silhouette_score(X2, ag.labels_, sample_size=3000, random_state=SEED))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(ks, inercia, "o-"); ax[0].set(title="Codo (K-Means)", xlabel="k", ylabel="inercia")
ax[1].plot(ks, sil_km, "o-", label="K-Means"); ax[1].plot(ks, sil_ag, "s-", label="Aglomerativo Ward")
ax[1].set(title="Silueta", xlabel="k"); ax[1].legend(); plt.tight_layout()''')

md("""La silueta es baja para todos los *k* (< 0,2): las anomalías climáticas forman un continuo más que grupos bien separados, algo esperable en datos climáticos. Elegimos *k* = 4, cerca del codo, porque es interpretable y su silueta es comparable a la de otros *k*. Cada cluster se nombra por las tres anomalías más marcadas de su centroide.""")

code('''K = 4
km = KMeans(K, n_init=20, random_state=SEED).fit(X2)
d2["cluster"] = km.labels_
perfil = d2.groupby("cluster")[Z].mean()
perfil.columns = ANOM

DESCRIPTOR = {"t2m_max_mean": ("días cálidos", "días fríos"), "t2m_min_mean": ("noches cálidas", "noches frías"),
              "tp_mes": ("lluvioso", "sin lluvia"), "rh_min_mean": ("aire húmedo", "aire seco"),
              "ws10_max_mean": ("ventoso", "calmo"), "swvl1_mean": ("suelo húmedo", "suelo seco"),
              "ssrd_mes": ("despejado", "nublado"), "tp_prev6": ("semestre lluvioso", "semestre seco")}

def nombrar(row):
    top = row.abs().sort_values(ascending=False).index[:3]
    return ", ".join(DESCRIPTOR[v][0 if row[v] > 0 else 1] for v in top)

nombres = pd.Series([f"C{c}: {nombrar(r)}" for c, r in perfil.iterrows()], index=perfil.index)
d2["cluster_nombre"] = d2.cluster.map(nombres)
plt.figure(figsize=(9, 3))
sns.heatmap(perfil.set_axis(list(nombres)), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Centroides (z-score respecto a la climatología región-mes)"); plt.tight_layout()
print(perfil.round(2).to_string())

resumen = d2.groupby("cluster_nombre").agg(n=("focos", "size"), tasa_incendio_anomalo=("incendio_anomalo", "mean"),
                                           focos_medianos=("focos", "median"))
resumen["lift"] = resumen.tasa_incendio_anomalo / d2.incendio_anomalo.mean()
resumen.round(3)''')

code('''# meses atipicos: lejos de su centroide (p95) y ruido de DBSCAN
dist = np.linalg.norm(X2 - km.cluster_centers_[km.labels_], axis=1)
d2["atipico_km"] = dist > np.quantile(dist, 0.95)
# eps de DBSCAN por el codo de la distancia al 10-vecino
kd = np.sort(NearestNeighbors(n_neighbors=10).fit(X2).kneighbors(X2)[0][:, -1])
eps = np.quantile(kd, 0.95)
d2["atipico_dbscan"] = DBSCAN(eps=eps, min_samples=10).fit(X2).labels_ == -1
print(f"eps={eps:.2f} | atípicos K-Means: {d2.atipico_km.sum()} | DBSCAN ruido: {d2.atipico_dbscan.sum()} | ambos: {(d2.atipico_km & d2.atipico_dbscan).sum()}")

from scipy.stats import chi2_contingency
for col in ["atipico_km", "atipico_dbscan"]:
    tab = pd.crosstab(d2[col], d2.incendio_anomalo)
    tasa = d2.groupby(col).incendio_anomalo.mean()
    print(f"{col}: tasa incendio anómalo atípico={tasa[True]:.3f} vs normal={tasa[False]:.3f} "
          f"(lift {tasa[True]/tasa[False]:.2f}), chi2 p={chi2_contingency(tab)[1]:.2g}")

pca = PCA(2, random_state=SEED).fit(X2)
P = pca.transform(X2)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for c in range(K):
    ax[0].scatter(*P[d2.cluster.values == c].T, s=5, alpha=0.4, label=nombres[c])
ax[0].scatter(*P[d2.atipico_km.values].T, s=12, facecolors="none", edgecolors="k", label="atípico (p95)")
ax[0].set(title=f"Clusters K-Means en PCA ({pca.explained_variance_ratio_.sum():.0%} var.)"); ax[0].legend(fontsize=8)
sc = ax[1].scatter(*P.T, c=d2.incendio_anomalo, cmap="coolwarm", s=5, alpha=0.5)
ax[1].set(title="Rojo = mes con incendio anómalo"); plt.tight_layout()''')

code('''print("Meses atípicos (K-Means p95) en temporada de incendios (nov-mar), regiones V a IX:")
cols = ["region", "mes", "cluster_nombre", "focos", "focos_p90", "incendio_anomalo"] + Z[:5]
display(d2[d2.atipico_km & d2.mes_num.isin([11, 12, 1, 2, 3]) & d2.region.isin(["V", "RM", "VI", "VII", "VIII", "IX"])]
        .sort_values("focos", ascending=False)[cols].head(12).round(2))''')

md("""### 4.1 Visualizar los clusters en más dimensiones
El clustering se hace en **8 dimensiones**. El PCA 2D de arriba retiene solo una parte de la varianza, así que los grupos se ven superpuestos aunque en 8D estén mejor separados. Para verlos mejor usamos varias vistas complementarias:
1. **PCA 3D interactivo**: se puede rotar, y al pasar el cursor sobre un punto se ven su región, mes y focos.
2. **Cargas del PCA**: qué variable climática define cada eje.
3. **t-SNE**: una proyección no lineal que preserva los vecindarios locales. Las distancias globales no se interpretan, pero sí qué puntos son vecinos.
4. **Pairplot** de las 4 anomalías más relevantes, en sus unidades originales (sin proyectar).
5. **Distribución de las 8 variables por cluster**: muestra todas las dimensiones a la vez.
6. **Silueta por muestra**: qué tan bien asignado está cada mes a su cluster.""")

code('''pca3 = PCA(3, random_state=SEED).fit(X2)
P3 = pca3.transform(X2)
orden_cl = [nombres[c] for c in range(K)]
vis = d2.assign(PC1=P3[:, 0], PC2=P3[:, 1], PC3=P3[:, 2], mes_txt=d2.mes.astype(str),
                tipo=np.where(d2.atipico_km, "atípico (p95)", "normal"))
fig = px.scatter_3d(vis, x="PC1", y="PC2", z="PC3", color="cluster_nombre", symbol="tipo",
                    symbol_map={"normal": "circle", "atípico (p95)": "diamond"},
                    color_discrete_sequence=PAL, category_orders={"cluster_nombre": orden_cl},
                    hover_data={"region": True, "mes_txt": True, "focos": True, "incendio_anomalo": True,
                                "PC1": False, "PC2": False, "PC3": False, "tipo": False},
                    opacity=0.65, height=650,
                    title=f"Clusters K-Means en PCA 3D ({pca3.explained_variance_ratio_.sum():.0%} de la varianza) — arrastrar para rotar")
fig.update_traces(marker=dict(size=3, line=dict(width=0)))
fig.update_layout(legend=dict(title="", itemsizing="constant"), margin=dict(l=0, r=0, t=50, b=0))
fig.show()''')

code('''cargas = pd.DataFrame(pca3.components_.T, index=ANOM, columns=[f"PC{i+1} ({v:.0%})" for i, v in enumerate(pca3.explained_variance_ratio_)])
plt.figure(figsize=(6, 4))
sns.heatmap(cargas, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.7, vmax=0.7)
plt.title("Cargas del PCA: qué variable define cada eje"); plt.tight_layout()''')

md("""**Cómo leer los ejes.** PC1 (44 % de la varianza) es un eje **frío-húmedo ↔ cálido-seco**: lluvia, humedad del aire y humedad de suelo de un lado; temperatura máxima y radiación del otro. PC2 (21 %) es la **temperatura**, sobre todo la nocturna. PC3 (13 %) es casi solo el **viento**. Por eso el cluster cálido-seco y el lluvioso quedan en extremos opuestos de PC1.""")

code('''from sklearn.manifold import TSNE
T = TSNE(2, perplexity=40, init="pca", random_state=SEED).fit_transform(X2)
fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
for c in range(K):
    m = d2.cluster.values == c
    ax[0].scatter(*T[m].T, s=6, alpha=0.55, color=PAL[c], marker=MARCADORES[c], label=nombres[c])
ax[0].scatter(*T[d2.atipico_km.values].T, s=28, facecolors="none", edgecolors="#0b0b0b", lw=0.8, label="atípico (p95)")
ax[0].set(title="t-SNE coloreado por cluster", xticks=[], yticks=[]); ax[0].legend(fontsize=8, markerscale=2, loc="lower left")
m = d2.incendio_anomalo.values == 1
ax[1].scatter(*T[~m].T, s=5, color="#c9c8c3", alpha=0.5, label="mes sin incendio anómalo")
ax[1].scatter(*T[m].T, s=9, color=PAL[7], alpha=0.8, label="mes con incendio anómalo")
ax[1].set(title="t-SNE: ¿dónde caen los incendios anómalos?", xticks=[], yticks=[]); ax[1].legend(fontsize=8, markerscale=2, loc="lower left")
plt.tight_layout()''')

md("""En el t-SNE los clusters aparecen como regiones contiguas de un continuo, no como islas separadas, lo que es consistente con la silueta baja. Los meses atípicos (círculos negros) están en los bordes, sobre todo en el extremo lluvioso. Los incendios anómalos (derecha) son más densos en la zona del cluster cálido-seco (izquierda), pero aparecen en todo el mapa.""")

code('''VIS4 = ["z_t2m_max_mean", "z_rh_min_mean", "z_swvl1_mean", "z_ws10_max_mean"]
muestra = d2.sample(1500, random_state=SEED)
g = sns.pairplot(muestra, vars=VIS4, hue="cluster_nombre", hue_order=orden_cl, palette=PAL[:K], markers=MARCADORES[:K],
                 plot_kws=dict(s=10, alpha=0.5, linewidth=0), diag_kind="kde", corner=True, height=2.2)
g.figure.suptitle("Pairplot de anomalías (z) por cluster — muestra de 1.500 región-meses", y=1.02)
sns.move_legend(g, "upper right", bbox_to_anchor=(0.95, 0.95), title="")''')

code('''largo = d2.melt(id_vars="cluster_nombre", value_vars=Z, var_name="variable", value_name="z")
largo["variable"] = largo.variable.str.replace("z_", "", regex=False)
plt.figure(figsize=(16, 4.5))
sns.boxplot(data=largo, x="variable", y="z", hue="cluster_nombre", hue_order=orden_cl, palette=PAL[:K],
            showfliers=False, width=0.75, gap=0.1)
plt.axhline(0, color="gray", lw=1)
plt.title("Las 8 dimensiones del clustering: distribución de cada anomalía por cluster")
plt.ylabel("anomalía (z-score)"); plt.xlabel(""); plt.legend(title="", fontsize=8, ncol=2); plt.tight_layout()''')

code('''sil = metrics.silhouette_samples(X2, d2.cluster.values)
fig, ax = plt.subplots(figsize=(8, 5))
y0 = 0
for c in range(K):
    v = np.sort(sil[d2.cluster.values == c])
    ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=PAL[c], alpha=0.85)
    ax.text(-0.05, y0 + len(v) / 2, nombres[c], ha="right", va="center", fontsize=8)
    y0 += len(v) + 40
ax.axvline(sil.mean(), color="#0b0b0b", ls="--", lw=1, label=f"silueta media {sil.mean():.2f}")
ax.set(title="Silueta por muestra", xlabel="coeficiente de silueta", yticks=[], xlim=(-0.6, 0.8)); ax.legend()
plt.tight_layout()''')

md("""La mayoría de los meses tiene silueta positiva pero baja (media 0,17). Los pocos valores negativos, casi todos en el cluster lluvioso, son meses "en la frontera" entre dos tipos de clima. Ningún cluster es claramente más cohesionado que otro: todos llegan a siluetas máximas de ~0,4.""")

code('''fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
comp_mes = pd.crosstab(d2.mes_num, d2.cluster_nombre, normalize="index").reindex(index=ORDEN_MES, columns=orden_cl)
sns.heatmap(comp_mes.T, ax=ax[0], cmap="Blues", vmin=0, annot=True, fmt=".0%", annot_kws={"size": 7},
            xticklabels=NOM_MES, cbar=False)
ax[0].set(title="% de región-meses en cada cluster, por mes del año", xlabel="", ylabel="")
comp_reg = pd.crosstab(d2.region, d2.cluster_nombre, normalize="index").reindex(index=REGIONES, columns=orden_cl)
sns.heatmap(comp_reg.T, ax=ax[1], cmap="Blues", vmin=0, annot=True, fmt=".0%", annot_kws={"size": 7}, cbar=False, yticklabels=False)
ax[1].set(title="... por región", xlabel="", ylabel="")
plt.tight_layout()''')

md("""Como trabajamos con anomalías, los clusters **no son estaciones del año**: cada tipo de mes aparece en proporciones parecidas (entre ~15 % y ~35 %) en todos los meses del año y en todas las regiones. Esto confirma que el clustering captura desviaciones respecto a lo normal y no la estacionalidad.""")

code('''fig, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
atip = d2[d2.atipico_km].groupby(["temporada", "cluster_nombre"]).size().unstack(fill_value=0).reindex(columns=orden_cl, fill_value=0)
atip = atip.reindex(range(d2.temporada.min(), d2.temporada.max() + 1), fill_value=0)
abajo = np.zeros(len(atip))
for c, col in enumerate(orden_cl):
    ax[0].bar(atip.index, atip[col], bottom=abajo, color=PAL[c], label=col, edgecolor="white", linewidth=1)
    abajo += atip[col].values
ax[0].set(title="Meses atípicos (K-Means p95) por temporada y tipo", ylabel="n° región-meses"); ax[0].legend(fontsize=8, ncol=2)
fpt = d2.groupby("temporada").focos.sum().reindex(atip.index)
ax[1].bar(fpt.index, fpt.values, color="#c9c8c3")
ax[1].set(title="Focos MODIS por temporada (contexto)", ylabel="focos", xlabel="Temporada (jul-jun)")
plt.tight_layout()''')

md("""### 4.2 Clustering de regímenes de fuego (sin anomalías)
Las anomalías son, por construcción, una nube centrada en cero, y por eso no forman grupos nítidos. Un clustering complementario con **grupos naturales** es agrupar los **156 perfiles región × mes calendario** (13 regiones × 12 meses) según su clima *típico* y su actividad de fuego típica: T máx media, humedad mínima, humedad de suelo, log de la lluvia y log de los focos medios. La pregunta es: ¿qué combinaciones región-mes se comportan igual?

Aquí la geografía y la estacionalidad sí generan grupos separados: el desierto del norte, el verano mediterráneo, el invierno lluvioso del sur, la Patagonia.""")

code('''from sklearn.mixture import GaussianMixture
perfil_rm = df.groupby(["region", "mes_num"]).agg(t2m_max=("t2m_max_mean", "mean"), rh_min=("rh_min_mean", "mean"),
                                                   swvl1=("swvl1_mean", "mean"), tp=("tp_mes", "mean"),
                                                   focos=("focos", "mean")).reset_index()
perfil_rm["log_tp"] = np.log1p(perfil_rm.tp)
perfil_rm["log_focos"] = np.log1p(perfil_rm.focos)
ATR_RM = ["t2m_max", "rh_min", "swvl1", "log_tp", "log_focos"]
Xr = StandardScaler().fit_transform(perfil_rm[ATR_RM])
filas = []
for k in range(2, 8):
    l_km = KMeans(k, n_init=20, random_state=SEED).fit_predict(Xr)
    filas.append({"k": k, "silueta K-Means": metrics.silhouette_score(Xr, l_km),
                  "ARI K-Means vs Ward": metrics.adjusted_rand_score(l_km, AgglomerativeClustering(k, linkage="ward").fit_predict(Xr)),
                  "ARI K-Means vs GMM": metrics.adjusted_rand_score(l_km, GaussianMixture(k, random_state=SEED, n_init=5).fit(Xr).predict(Xr))})
display(pd.DataFrame(filas).set_index("k").round(2))''')

code('''KR = 4
km_r = KMeans(KR, n_init=20, random_state=SEED).fit(Xr)
perfil_rm["regimen"] = km_r.labels_
res_r = perfil_rm.groupby("regimen").agg(n=("region", "size"), t2m_max=("t2m_max", "mean"), rh_min=("rh_min", "mean"),
                                          swvl1=("swvl1", "mean"), lluvia_mm=("tp", "mean"), focos_medios=("focos", "mean"))

def nombrar_regimen(r):
    if r.focos_medios == res_r.focos_medios.max(): return "Temporada de incendios (verano seco)"
    if r.rh_min == res_r.rh_min.min(): return "Árido"
    if r.lluvia_mm == res_r.lluvia_mm.max(): return "Frío y lluvioso"
    return "Templado de transición"

nom_r = pd.Series({i: nombrar_regimen(r) for i, r in res_r.iterrows()})
ORDEN_R = ["Árido", "Temporada de incendios (verano seco)", "Templado de transición", "Frío y lluvioso"]
COL_R = dict(zip(ORDEN_R, [PAL[3], PAL[1], PAL[2], PAL[0]]))
perfil_rm["regimen_nombre"] = perfil_rm.regimen.map(nom_r)
res_r.index = nom_r
display(res_r.reindex(ORDEN_R).round(1))''')

code('''from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
mapa = perfil_rm.assign(cod=perfil_rm.regimen_nombre.map({n: i for i, n in enumerate(ORDEN_R)})) \\
                .pivot(index="region", columns="mes_num", values="cod").reindex(index=REGIONES, columns=ORDEN_MES)
focos_txt = perfil_rm.pivot(index="region", columns="mes_num", values="focos").reindex(index=REGIONES, columns=ORDEN_MES)
sns.heatmap(mapa, ax=ax[0], cmap=ListedColormap([COL_R[n] for n in ORDEN_R]), cbar=False, linewidths=1.5, linecolor="white",
            annot=focos_txt.round(0).astype(int), fmt="d", annot_kws={"size": 7, "color": "#0b0b0b"}, xticklabels=NOM_MES)
ax[0].set(title="Régimen de cada región-mes (número = focos medios/mes)", xlabel="", ylabel="Región (norte → sur)")
ax[0].tick_params(axis="y", rotation=0)
for n in ORDEN_R:
    sub = perfil_rm[perfil_rm.regimen_nombre == n]
    ax[1].scatter(sub.rh_min, sub.t2m_max, s=15 + 12 * sub.log_focos ** 2, color=COL_R[n], alpha=0.8,
                  edgecolor="white", linewidth=1, label=n)
ax[1].set(xlabel="humedad relativa mínima media (%)", ylabel="T máx media (°C)",
          title="Los 156 perfiles región-mes (tamaño = focos)")
ax[1].legend(fontsize=8, markerscale=0.7, loc="lower left")
plt.tight_layout()''')

code('''fig = px.scatter_3d(perfil_rm.assign(mes=perfil_rm.mes_num.map(dict(zip(range(1, 13), ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"])))),
                    x="rh_min", y="t2m_max", z="log_focos", color="regimen_nombre",
                    color_discrete_map=COL_R, category_orders={"regimen_nombre": ORDEN_R},
                    hover_data={"region": True, "mes": True, "focos": ":.0f", "rh_min": ":.0f", "t2m_max": ":.1f", "log_focos": False},
                    labels={"rh_min": "humedad mínima (%)", "t2m_max": "T máx (°C)", "log_focos": "log(1+focos)", "regimen_nombre": ""},
                    height=600, title="Regímenes de fuego en 3D (variables originales) — arrastrar para rotar")
fig.update_traces(marker=dict(size=5, line=dict(width=0.5, color="white")))
fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
fig.show()''')

md("""**Resultado.** A diferencia de las anomalías, aquí los grupos sí están separados: la silueta es ~0,4, y con *k* = 4 K-Means coincide bastante con Ward (ARI 0,70) y con GMM (ARI 0,65). Los regímenes forman un mapa coherente del país:
- **Árido:** regiones I a IV casi todo el año. Casi sin fuego, porque falta combustible.
- **Temporada de incendios (verano seco):** regiones V a IX entre noviembre/diciembre y marzo/abril. Concentra la gran mayoría de los focos.
- **Templado de transición:** otoño y primavera en la zona central y sur. Tiene actividad intermedia, que incluye las quemas de otoño (VII y VIII en mayo, IX en abril).
- **Frío y lluvioso:** invierno de RM y del sur (incluida la X), y casi todo el año en Aysén y Magallanes.

El fuego necesita **las dos cosas a la vez**: vegetación (que falta en el régimen árido) y sequedad (que falta en el frío y lluvioso). Solo el régimen de verano seco tiene ambas.""")

md("""**Clasificación binaria: ¿las anomalías climáticas predicen un mes con incendios anómalos?** Usamos la misma partición temporal que en P1. Las métricas son ROC-AUC y *average precision* (AP), que es la más adecuada con clases desbalanceadas (~10 % de positivos). Como referencia, el AP de un clasificador aleatorio es igual a la tasa de positivos.""")

code('''tr2, te2 = d2[d2.temporada <= CORTE], d2[d2.temporada > CORTE]
CLF2 = {
    "Regresión logística": (LogisticRegression(class_weight="balanced", max_iter=2000), {"m__C": [0.01, 0.1, 1]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"m__min_samples_leaf": [5, 20], "m__max_features": ["sqrt", 0.5]}),
    "HistGB": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
               {"m__learning_rate": [0.03, 0.1], "m__max_leaf_nodes": [7, 15]}),
}
c2 = ajustar(CLF2, Z, [], tr2, "incendio_anomalo", "average_precision")
filas = []
for nombre, gs in c2.items():
    s = gs.predict_proba(te2[Z])[:, 1]
    filas.append({"modelo": nombre, "AP CV": gs.best_score_, "AP test": metrics.average_precision_score(te2.incendio_anomalo, s),
                  "ROC-AUC test": metrics.roc_auc_score(te2.incendio_anomalo, s)})
filas.append({"modelo": "Azar (tasa de positivos)", "AP test": te2.incendio_anomalo.mean(), "ROC-AUC test": 0.5})
display(pd.DataFrame(filas).set_index("modelo").round(3))
lr = c2["Regresión logística"].best_estimator_
coef = pd.Series(lr.named_steps["m"].coef_[0], index=ANOM).sort_values()
print(coef.round(3).to_string())
coef.plot.barh(figsize=(6, 3.5), title="Coeficientes regresión logística (z-scores)"); plt.tight_layout()''')

md("""**Respuesta P2.**
- **Hay cuatro tipos de mes:** (a) días cálidos, aire seco y suelo seco; (b) lluvioso, con aire y suelo húmedos; (c) noches y días fríos, despejado; (d) noches y días cálidos, nublado. Son zonas de un continuo más que grupos nítidos (silueta 0,17).
- **El tipo de mes sí se relaciona con los incendios.** El cluster cálido-seco tiene **1,7 veces** la tasa base de incendios anómalos (17 % contra 10 %); el lluvioso tiene la mitad (6 %).
- **Los meses atípicos (outliers) coinciden solo débilmente con los incendios.** Los meses lejos de su centroide K-Means (p95, 199 meses) tienen 1,3 veces más incendios anómalos, y el ruido de DBSCAN (59 meses) 1,7 veces más. Pero con tan pocos casos ninguna diferencia es estadísticamente significativa (χ², p = 0,19 y p = 0,12). Ambos métodos coinciden en 57 de los 59 meses de DBSCAN.
- **Importa hacia dónde es atípico el mes.** Febrero de 2024 en O'Higgins y RM es atípico *cálido* (noches y días muy calurosos) y sí coincide con incendios anómalos. Varios atípicos son *lluviosos* (marzo de 2026 en Biobío y Araucanía, enero de 2021 en el Maule), y ahí no hubo incendios anómalos. Por eso la atipicidad sola no basta.
- **Clasificación binaria.** Predecir un incendio anómalo solo con las anomalías climáticas funciona débilmente: la regresión logística obtiene AP = 0,20 contra 0,13 del azar (ROC-AUC 0,64). El coeficiente negativo más fuerte es la **humedad relativa mínima**; le siguen la ráfaga y la lluvia de los 6 meses previos. Los positivos son la radiación (días despejados) y la temperatura máxima. El coeficiente positivo de la lluvia del mes probablemente es un efecto de su colinealidad con la humedad.
- **Conclusión:** la hipótesis se cumple en dirección, pero la señal es débil. Muchos meses cálidos y secos no tienen incendios anómalos, porque falta la ignición.""")

md("""## 5. Pregunta 3 — ¿Se pueden clasificar periodos y regiones de alto riesgo? ¿Qué variable meteorológica pesa más?
La respondemos en dos escalas: **región × mes** (5.1), igual que P1 y P2, y **píxel × día** (5.2), la mayor resolución disponible.

### 5.1 Región-meses de alto riesgo
**Etiqueta:** un región-mes es de **alto riesgo** si su superficie quemada es ≥ *U* km², con *U* = percentil 90 de los región-meses con algo de superficie quemada en el periodo de entrenamiento. Así el umbral es fijo y absoluto (comparable entre regiones) y se calcula sin mirar el test. Usamos superficie quemada y no focos, porque los focos incluyen muchas quemas agrícolas chicas que MCD64A1 no registra.

**Atributos:** solo meteorológicos (del mes y de meses pasados), más región y mes del año. No usamos fuego pasado, porque la pregunta es qué variables *meteorológicas* pesan.

**Modelos comparados:** Dummy, regresión logística, KNN, árbol de decisión, Random Forest, HistGB y SVM-RBF.
- Hiperparámetros con `GridSearchCV` + `GroupKFold` por temporada, optimizando *average precision*.
- Desbalance tratado con `class_weight="balanced"`, que equivale a repesar solo el entrenamiento; el test nunca se modifica.

**Métricas:** F1, precisión, *recall*, AP y ROC-AUC sobre las temporadas 2019–2026. La importancia de las variables se mide por permutación en el test.""")

code('''d3 = d1.copy()
U = d3[(d3.temporada <= CORTE) & (d3.area_quemada_km2 > 0)].area_quemada_km2.quantile(0.9)
d3["alto_riesgo"] = (d3.area_quemada_km2 >= U).astype(int)
tr3, te3 = d3[d3.temporada <= CORTE], d3[d3.temporada > CORTE]
print(f"umbral U = {U:.1f} km²/mes | positivos train {tr3.alto_riesgo.mean():.3f}, test {te3.alto_riesgo.mean():.3f}")
NUM3 = VARS_CLIMA + ["mes_sin", "mes_cos"]

CLF3 = {
    "Dummy": (DummyClassifier(strategy="stratified", random_state=SEED), {}),
    "Regresión logística": (LogisticRegression(class_weight="balanced", max_iter=5000), {"m__C": [0.01, 0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"m__n_neighbors": [5, 15, 31], "m__weights": ["uniform", "distance"]}),
    "Árbol": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED), {"m__max_depth": [3, 5, 8], "m__min_samples_leaf": [5, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"m__min_samples_leaf": [1, 5], "m__max_features": ["sqrt", 0.5]}),
    "HistGB": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
               {"m__learning_rate": [0.03, 0.1], "m__max_leaf_nodes": [15, 31]}),
    "SVM-RBF": (SVC(class_weight="balanced", probability=True, random_state=SEED), {"m__C": [0.1, 1, 10]}),
}
c3 = ajustar(CLF3, NUM3, CAT, tr3, "alto_riesgo", "average_precision")
filas = []
for nombre, gs in c3.items():
    s = gs.predict_proba(te3[NUM3 + CAT])[:, 1]
    p = gs.predict(te3[NUM3 + CAT])
    filas.append({"modelo": nombre, "AP CV": gs.best_score_,
                  "F1": metrics.f1_score(te3.alto_riesgo, p), "Precisión": metrics.precision_score(te3.alto_riesgo, p, zero_division=0),
                  "Recall": metrics.recall_score(te3.alto_riesgo, p), "AP test": metrics.average_precision_score(te3.alto_riesgo, s),
                  "ROC-AUC": metrics.roc_auc_score(te3.alto_riesgo, s), "mejores parámetros": gs.best_params_})
res3 = pd.DataFrame(filas).set_index("modelo")
res3.round(3)''')

code('''mejor3 = res3.drop("Dummy")["AP test"].idxmax()
best3 = c3[mejor3].best_estimator_
print("mejor modelo:", mejor3)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
metrics.ConfusionMatrixDisplay.from_estimator(best3, te3[NUM3 + CAT], te3.alto_riesgo, ax=ax[0], colorbar=False,
                                              display_labels=["normal", "alto riesgo"])
ax[0].set_title(f"Matriz de confusión — {mejor3}")
for nombre in ["Regresión logística", "Random Forest", "HistGB", "SVM-RBF"]:
    metrics.PrecisionRecallDisplay.from_estimator(c3[nombre].best_estimator_, te3[NUM3 + CAT], te3.alto_riesgo, ax=ax[1], name=nombre)
ax[1].set_title("Curvas precisión-recall (test)")
pi3 = permutation_importance(best3, te3[NUM3 + CAT], te3.alto_riesgo, n_repeats=10, random_state=SEED,
                             scoring="average_precision", n_jobs=-1)
imp3 = pd.Series(pi3.importances_mean, index=NUM3 + CAT).sort_values()
print(imp3.tail(12).round(4).to_string())
imp3.tail(12).plot.barh(ax=ax[2], title="Importancia por permutación (caída de AP)")
plt.tight_layout()''')

code('''te3 = te3.assign(prob=best3.predict_proba(te3[NUM3 + CAT])[:, 1], pred=best3.predict(te3[NUM3 + CAT]))
cols = ["region", "mes", "area_quemada_km2", "focos", "prob", "t2m_max_mean", "rh_min_mean", "ws10_max_mean", "tp_prev6", "swvl1_mean"]
print("Aciertos con mayor probabilidad:"); display(te3[(te3.pred == 1) & (te3.alto_riesgo == 1)].nlargest(5, "prob")[cols].round(2))
print("Falsas alarmas más confiadas:"); display(te3[(te3.pred == 1) & (te3.alto_riesgo == 0)].nlargest(5, "prob")[cols].round(2))
print("Alto riesgo no detectado:"); display(te3[(te3.pred == 0) & (te3.alto_riesgo == 1)].nsmallest(5, "prob")[cols].round(2))''')

code('''fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for nombre in ["Regresión logística", "KNN", "Random Forest", "HistGB", "SVM-RBF"]:
    metrics.RocCurveDisplay.from_estimator(c3[nombre].best_estimator_, te3[NUM3 + CAT], te3.alto_riesgo, ax=ax[0], name=nombre)
ax[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1); ax[0].set_title("Curvas ROC (test)")
ax[1].hist(te3.loc[te3.alto_riesgo == 0, "prob"], bins=30, color="#c9c8c3", label="normal")
ax[1].hist(te3.loc[te3.alto_riesgo == 1, "prob"], bins=30, color=PAL[7], alpha=0.85, label="alto riesgo")
ax[1].set(title=f"Probabilidad predicha por {mejor3}", xlabel="P(alto riesgo)", ylabel="región-meses", yscale="log"); ax[1].legend()
plt.tight_layout()''')

code('''# calendario de riesgo en test: probabilidad predicha (color) y meses realmente de alto riesgo (marco)
fig, axs = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for a, r in zip(axs, ["V", "VII", "VIII"]):
    sub = te3[te3.region == r].assign(t=lambda d: d.mes.dt.year * 100 + d.mes.dt.month)
    cal = sub.pivot_table(index="anio", columns="mes_num", values="prob").reindex(columns=range(1, 13))
    real = sub.pivot_table(index="anio", columns="mes_num", values="alto_riesgo").reindex(columns=range(1, 13))
    sns.heatmap(cal, ax=a, cmap="Blues", vmin=0, vmax=1, cbar=(r == "VIII"), cbar_kws={"label": "P(alto riesgo)"},
                xticklabels=["e", "f", "m", "a", "m", "j", "j", "a", "s", "o", "n", "d"], yticklabels=True)
    a.tick_params(axis="y", rotation=0)
    for (i, j) in zip(*np.where(real.values == 1)):
        a.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor=PAL[7], lw=2.2))
    a.set(title=f"Región {r}", xlabel="mes", ylabel="año" if r == "V" else "")
fig.suptitle("Calendario de riesgo en test: color = probabilidad predicha; marco rojo = mes que realmente fue de alto riesgo", y=1.02)
plt.tight_layout()''')

md("""El calendario muestra que el modelo "enciende" correctamente la temporada de verano en la zona central y el otoño en el sur. Los marcos rojos sobre celdas claras son los eventos no anticipados. Las celdas oscuras sin marco son falsas alarmas.""")

md("""### 5.2 Píxel-días de alto riesgo
A la escala más fina, la pregunta es: **¿habrá fuego en este píxel este día?** (focos o superficie quemada).
- **Atributos:** solo meteorológicos: clima del día y antecedentes de los días previos (lluvia acumulada, racha seca, T máx y humedad de la última semana), más el mes del año y la latitud/longitud del píxel (que reemplazan a la región). Sin fuego pasado.
- **Entrenamiento:** HistGB con la muestra tal como viene (1 con fuego por cada 10 sin fuego). Misma partición temporal.
- **Evaluación con `peso`:** el test se pondera para que represente a la población completa (~0,1 % de píxel-días con fuego). Así las métricas son las que tendría el modelo aplicado a todo Chile.""")

code('''METEO_PX = ["t2m_max", "t2m_min", "tp_sum", "rh_mean", "rh_min", "ws10_mean", "ws10_max", "swvl1", "ssrd_sum", "evap",
            "tp_prev7", "tp_prev30", "tp_prev90", "tp_prev180", "tp_prev365", "dias_sin_lluvia", "t2m_max_prev7", "rh_min_prev7"]
ATR_PX = METEO_PX + ["mes_num", "lat", "lon"]
d5 = pix.dropna(subset=ATR_PX)
tr5, te5 = d5[d5.temporada <= CORTE], d5[d5.temporada > CORTE]
hgb5 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, random_state=SEED)
hgb5.fit(tr5[ATR_PX], tr5.fuego)
p5 = hgb5.predict_proba(te5[ATR_PX])[:, 1]
base5 = np.average(te5.fuego, weights=te5.peso)
print(f"train {len(tr5):,} filas | test {len(te5):,} filas ({te5.peso.sum():,.0f} píxel-días reales)")
print(f"ROC-AUC (ponderado): {metrics.roc_auc_score(te5.fuego, p5, sample_weight=te5.peso):.3f}")
print(f"AP (ponderado): {metrics.average_precision_score(te5.fuego, p5, sample_weight=te5.peso):.4f} | azar = {base5:.4f}")
orden = np.argsort(-p5)
acum = np.cumsum(te5.peso.values[orden]) / te5.peso.sum()
captura = {f"{q:.0%}": te5.fuego.values[orden][acum <= q].sum() / te5.fuego.sum() for q in (0.01, 0.05, 0.10, 0.20)}
print("fracción del fuego del test que cae en el X % de píxel-días con mayor riesgo predicho:", {k: f"{v:.0%}" for k, v in captura.items()})''')

code('''# ¿que variable meteorologica pesa mas? importancia por permutacion (caida de AUC ponderado) en una muestra del test
mu = pd.concat([te5[te5.fuego == k].sample(min((te5.fuego == k).sum(), 30_000), random_state=SEED) for k in (0, 1)])
pi5 = permutation_importance(hgb5, mu[ATR_PX], mu.fuego, sample_weight=mu.peso, scoring="roc_auc",
                             n_repeats=5, random_state=SEED, n_jobs=4)
imp5 = pd.Series(pi5.importances_mean, index=ATR_PX).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.4]})
imp5.plot.barh(ax=ax[0], color=[PAL[0] if v in METEO_PX else "#c9c8c3" for v in imp5.index])
ax[0].set_title("Importancia por permutación (caída de ROC-AUC)\\nazul = meteorológica, gris = lugar y época")
# calendario de riesgo: probabilidad media predicha vs tasa real, por region y mes (test, ponderado)
cal = te5.assign(p=p5).groupby(["region", "mes_num"]).apply(
    lambda g: pd.Series({"pred": np.average(g.p, weights=g.peso), "real": np.average(g.fuego, weights=g.peso)}))
ratio = (cal.pred.unstack() / cal.pred.mean()).reindex(index=REGIONES, columns=ORDEN_MES)
real = (cal.real.unstack() * 100).reindex(index=REGIONES, columns=ORDEN_MES)
sns.heatmap(ratio, ax=ax[1], cmap="Reds", norm=LogNorm(vmin=0.05, vmax=20), annot=real.round(2), fmt="", annot_kws={"size": 6},
            xticklabels=NOM_MES, cbar_kws={"label": "riesgo predicho / riesgo medio"})
ax[1].set(title="Riesgo predicho por región y mes (color) y % real de píxel-días con fuego (número), test", xlabel="", ylabel="")
plt.tight_layout()
print(imp5.sort_values(ascending=False).head(10).round(4).to_string())''')

md("""**¿Cuánto aporta la meteorología?** Con variables correlacionadas, la importancia por permutación reparte el peso entre ellas y subestima a cada una. Por eso también comparamos el mismo modelo con tres conjuntos de atributos (celda de abajo).""")

code('''filas = []
for nombre, cols in [("todas", ATR_PX), ("solo lugar y época (lat, lon, mes)", ["mes_num", "lat", "lon"]), ("solo meteorológicas", METEO_PX)]:
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, random_state=SEED).fit(tr5[cols], tr5.fuego)
    q = m.predict_proba(te5[cols])[:, 1]
    filas.append({"atributos": nombre, "ROC-AUC": metrics.roc_auc_score(te5.fuego, q, sample_weight=te5.peso),
                  "AP": metrics.average_precision_score(te5.fuego, q, sample_weight=te5.peso)})
comp5 = pd.DataFrame(filas).set_index("atributos")
comp5["AP / azar"] = comp5.AP / base5
comp5.round(4)''')

md("""**Respuesta P3.**
- **Sí es posible clasificar periodos y regiones de alto riesgo, en las dos escalas.**
  - *Región × mes* (alto riesgo = ≥ 41,6 km² quemados en el mes, 3 % de los región-meses): los mejores modelos alcanzan ROC-AUC ≈ 0,93–0,94 y AP 0,36–0,47, contra 0,03 del azar. Por AP gana KNN, pero es muy conservador: precisión 1,0 y recall 0,16, o sea, solo marca los casos más claros. Random Forest da el mejor equilibrio (F1 = 0,44, precisión 0,46, recall 0,42). La regresión logística detecta el 95 % de los meses de alto riesgo, con muchas falsas alarmas; si el objetivo es una alerta temprana, conviene priorizarla.
  - *Píxel × día:* el modelo ordena muy bien el riesgo. El 10 % de píxel-días con mayor riesgo predicho concentra el **89 % del fuego** de 2019–2026, y el 1 % concentra el 46 % (ROC-AUC 0,95; AP 0,070, 67 veces el azar). El calendario muestra que el riesgo predicho sigue al real: verano en la zona central, otoño en VIII y IX, casi nulo en el norte y en el extremo sur.
- **¿Qué variable meteorológica pesa más?**
  - *Región × mes:* la **lluvia acumulada de los 12 meses previos** es la meteorológica más importante. Le siguen la evaporación, el viento, los días sin lluvia, la T máx del mes anterior y la lluvia de los 3 y 6 meses previos. La variable más importante de todas es la región.
  - *Píxel × día:* lo que más pesa es **dónde y cuándo** (latitud, longitud, mes). Entre las meteorológicas, la **T máx del día**, la **lluvia de los 90 días previos**, la radiación y la humedad de suelo.
  - *Aporte del clima:* solo con lugar y época se obtiene AP = 0,056; al agregar la meteorología sube a 0,070 (**+25 %**). Solo con meteorología se llega a ROC-AUC 0,94, porque el clima también describe el lugar y la estación.
- **Hipótesis del hito 1.** Se confirma parcialmente. La temperatura máxima importa, pero el **déficit de lluvia acumulado** (meses previos) pesa tanto o más que el clima del mismo día o mes.
- **Análisis cualitativo.** Los aciertos más confiados son marzo–abril en la Araucanía, que corresponden en buena parte a **quemas agrícolas** de otoño (sección 6). Los no detectados son eventos fuera de temporada o con lluvia previa abundante (Valparaíso jul-2019, Aysén feb-2019, Araucanía abr-2025).""")

md("""## 6. Clustering exploratorio de incendios: ¿qué tipos de fuego hay?
Hasta aquí la unidad fue región × mes. Ahora cambiamos la unidad a **evento de incendio**, para caracterizar los incendios por su tamaño, duración e intensidad.

**Paso 1: de focos a eventos (DBSCAN espacio-temporal).** Dos focos pertenecen al mismo evento si están a ≤ 2 km y ≤ 2 días de distancia, en forma encadenada: un incendio que avanza 1 km por día sigue siendo un solo evento. Usamos `min_samples = 1`, así cada foco pertenece a algún evento (un foco aislado es un evento de tamaño 1). Los 2 km corresponden a ~2 píxeles MODIS; los 2 días cubren pasadas del satélite perdidas por nubes o humo.

**Paso 2: atributos de cada evento.**
- tamaño: n° de detecciones y área aproximada, como n° de píxeles distintos de ~1 km²;
- duración en días;
- energía: FRP total y FRP máximo (potencia radiativa, en MW);
- fracción de detecciones nocturnas (un incendio forestal sigue ardiendo de noche; una quema agrícola normalmente no);
- mes, latitud;
- clima del día de inicio (ERA5-Land, en el píxel de la primera detección): T máx, humedad mínima, viento máximo, humedad de suelo.

**Paso 3: clustering de eventos.** Usamos los eventos con ≥ 3 detecciones (los de 1–2 focos son demasiado chicos para caracterizarlos).

*Selección de variables.* Un primer intento con las 11 variables (tamaño, energía, mes, clima, etc.) dio una sola nube continua: silueta 0,15, y K-Means y GMM casi no coincidían (ARI 0,14), es decir, cualquier división era arbitraria. Por eso buscamos variables con **estructura de grupos real**. La clave es la **fracción de detecciones nocturnas**, que es bimodal: la mayoría de los eventos se ve solo de día, como las quemas agrícolas, que se hacen de día y se apagan al anochecer, y otro grupo sigue ardiendo de noche, como los incendios que se propagan. Combinada con duración, humedad mínima del aire y área, produce clusters que **distintos algoritmos reproducen** (tabla de abajo). Ese es el criterio para confiar en ellos.""")

code('''fe = firms.copy()
fe["dia_n"] = (pd.to_datetime(fe["acq_date"]) - pd.Timestamp("2000-01-01")).dt.days
x_km = fe.longitude * 111.32 * np.cos(np.deg2rad(fe.latitude))
y_km = fe.latitude * 110.57
EPS_KM, EPS_DIAS = 2.0, 2.0
fe["evento"] = DBSCAN(eps=1.0, min_samples=1, n_jobs=-1).fit(np.c_[x_km / EPS_KM, y_km / EPS_KM, fe.dia_n / EPS_DIAS]).labels_
fe["pix"] = list(zip((fe.latitude / 0.01).round().astype(int), (fe.longitude / 0.01).round().astype(int)))
fe["fecha"] = pd.to_datetime(fe.acq_date)

g = fe.groupby("evento")
ev = pd.DataFrame({
    "detecciones": g.size(),
    "area_km2": g.pix.nunique(),
    "duracion_dias": g.dia_n.max() - g.dia_n.min() + 1,
    "frp_total": g.frp.sum(),
    "frp_max": g.frp.max(),
    "frac_noche": g.daynight.apply(lambda s: (s == "N").mean()),
    "inicio": g.fecha.min(),
    "lat": g.latitude.mean(), "lon": g.longitude.mean(),
    "region": g.region.agg(lambda s: s.mode().iloc[0]),
})
# clima del dia de inicio: el del pixel y dia de la primera deteccion del evento (focos.csv viene ordenado por fecha)
ev = ev.join(g[["t2m_max", "rh_min", "ws10_max", "swvl1"]].first())
ev["mes_num"] = ev.inicio.dt.month
ev["temporada"] = ev.inicio.dt.year + (ev.mes_num >= 7)
print(f"{len(fe)} focos -> {len(ev)} eventos")
print(ev.detecciones.describe(percentiles=[.5, .9, .99]).round(1).to_string())
print("\\nLos 8 eventos más grandes:")
display(ev.nlargest(8, "detecciones")[["inicio", "region", "detecciones", "area_km2", "duracion_dias", "frp_total", "frac_noche"]].round(2))''')

md("""**Validación del agrupamiento.** Los eventos más grandes coinciden con incendios conocidos, por ejemplo el complejo **Las Máquinas** (VII región, enero de 2017) y los incendios de **Ñuble-Biobío-Araucanía** de febrero de 2023. Esto indica que el DBSCAN espacio-temporal reconstruye incendios reales a partir de los focos.""")

code('''fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
cnt = ev.detecciones.value_counts().sort_index()
ax[0].loglog(cnt.index, cnt.values, "o", ms=4, color=PAL[0])
ax[0].set(title="Distribución del tamaño de los eventos", xlabel="detecciones por evento", ylabel="n° de eventos")
ax[1].scatter(ev.duracion_dias, ev.area_km2, s=4, alpha=0.3, color=PAL[0])
ax[1].set(xscale="log", yscale="log", title="Duración vs área", xlabel="duración (días)", ylabel="área aprox. (km²)")
vol = ev.groupby("mes_num").agg(n=("detecciones", "size"), grandes=("area_km2", lambda s: (s >= 20).sum())).reindex(ORDEN_MES)
ax[2].bar(NOM_MES, vol.n, color="#c9c8c3", label="todos los eventos")
ax[2].bar(NOM_MES, vol.grandes * 20, color=PAL[1], label="eventos ≥ 20 km² (×20)")
ax[2].set(title="Eventos por mes de inicio", ylabel="n° de eventos"); ax[2].legend(fontsize=8)
plt.tight_layout()
print(f"Fracción de eventos de 1 sola detección: {(ev.detecciones == 1).mean():.0%}")''')

md("""El tamaño sigue aproximadamente una **ley de potencia**: hay decenas de miles de eventos de 1–2 focos y muy pocos megaincendios, algo típico de los regímenes de fuego. Los eventos chicos son mayoría en otoño (quemas), mientras que los eventos grandes se concentran en verano.""")

code('''from sklearn.mixture import GaussianMixture
evc = ev[ev.detecciones >= 3].dropna(subset=["t2m_max"]).copy()
evc["log_area"] = np.log(evc.area_km2)
evc["log_duracion"] = np.log(evc.duracion_dias)
evc["log_frp_max"] = np.log1p(evc.frp_max)
evc["log_frp_medio"] = np.log1p(evc.frp_total / evc.detecciones)
evc["mes_sin"] = np.sin(2 * np.pi * evc.mes_num / 12)
evc["mes_cos"] = np.cos(2 * np.pi * evc.mes_num / 12)
print(f"{len(evc)} eventos con >= 3 detecciones")

fig, ax = plt.subplots(1, 3, figsize=(16, 3.5))
ax[0].hist(evc.frac_noche, bins=20, color=PAL[0], edgecolor="white")
ax[0].set(title="Fracción de detecciones nocturnas por evento", xlabel="fracción nocturna", ylabel="eventos")
ax[1].hist(evc.log_area, bins=30, color=PAL[0], edgecolor="white"); ax[1].set(title="log(área km²)")
ax[2].hist(evc.rh_min, bins=30, color=PAL[0], edgecolor="white"); ax[2].set(title="Humedad mínima del día de inicio (%)")
plt.tight_layout()
print(f"eventos sin ninguna detección nocturna: {(evc.frac_noche == 0).mean():.0%}")''')

code('''CONJUNTOS = {
    "todas (11 variables)": ["log_area", "log_duracion", "log_frp_max", "log_frp_medio", "frac_noche", "mes_sin", "mes_cos",
                             "t2m_max", "rh_min", "ws10_max", "swvl1"],
    "tamaño + energía": ["log_area", "log_duracion", "log_frp_max", "log_frp_medio"],
    "noche + duración + humedad": ["frac_noche", "log_duracion", "rh_min"],
    "noche + duración + humedad + área": ["frac_noche", "log_duracion", "rh_min", "log_area"],
}
filas = []
for nombre, cols in CONJUNTOS.items():
    X = StandardScaler().fit_transform(evc[cols])
    for k in (3, 4, 5):
        l_km = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        l_gm = GaussianMixture(k, random_state=SEED).fit(X).predict(X)
        l_wd = AgglomerativeClustering(k, linkage="ward").fit_predict(X[:6000])
        filas.append({"variables": nombre, "k": k,
                      "silueta": metrics.silhouette_score(X, l_km, sample_size=5000, random_state=SEED),
                      "ARI K-Means vs GMM": metrics.adjusted_rand_score(l_km, l_gm),
                      "ARI K-Means vs Ward": metrics.adjusted_rand_score(l_km[:6000], l_wd)})
estab = pd.DataFrame(filas).set_index(["variables", "k"])
display(estab.round(2).style.background_gradient(cmap="Blues", vmin=0, vmax=1))''')

md("""Con todas las variables, la silueta es baja (0,15 con *k* = 4) y los métodos no coinciden (ARI ~0,15): no hay grupos, solo una nube. Con **noche + duración + humedad + área** y *k* = 4, la silueta sube a 0,37 y, sobre todo, K-Means coincide con GMM (ARI 0,85) y con Ward (ARI 0,74). Elegimos esa solución. Con *k* = 3 de "noche + duración + humedad" la coincidencia también es alta, pero se pierde el grupo de incendios grandes.""")

code('''ATR_EV = CONJUNTOS["noche + duración + humedad + área"]
KE = 4
Xe = StandardScaler().fit_transform(evc[ATR_EV])
km_e = KMeans(KE, n_init=20, random_state=SEED).fit(Xe)
evc["tipo"] = km_e.labels_

perf = evc.groupby("tipo").agg(n=("area_km2", "size"), area_mediana=("area_km2", "median"), area_p90=("area_km2", lambda s: s.quantile(.9)),
                               duracion_media=("duracion_dias", "mean"), frac_noche=("frac_noche", "mean"),
                               rh_min=("rh_min", "mean"), t2m_max=("t2m_max", "mean"), frp_max_mediano=("frp_max", "median"),
                               pct_verano=("mes_num", lambda s: s.isin([12, 1, 2]).mean()),
                               pct_otono=("mes_num", lambda s: s.isin([3, 4, 5]).mean()))

def nombrar_evento(t, r):
    if r.area_mediana == perf.area_mediana.max():
        return "Incendio grande de verano (varios días, aire seco)"
    if r.frac_noche == perf.frac_noche.max():
        return "Foco nocturno corto"
    if r.duracion_media == perf.duracion_media.min():
        return "Quema diurna de 1 día (otoño)"
    return "Fuego diurno de varios días (otoño)"

nombres_ev = pd.Series({t: f"T{t}: {nombrar_evento(t, r)}" for t, r in perf.iterrows()})
evc["tipo_nombre"] = evc.tipo.map(nombres_ev)
orden_ev = list(nombres_ev)
perf.index = nombres_ev
display(perf.round(2))''')

code('''cent = pd.DataFrame(km_e.cluster_centers_, columns=ATR_EV, index=orden_ev)
fig, ax = plt.subplots(1, 2, figsize=(17, 4), gridspec_kw={"width_ratios": [1, 1]})
sns.heatmap(cent, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax[0], cbar_kws={"label": "z"})
ax[0].set_title("Centroides de los tipos de incendio (z-score)")
comp = pd.crosstab(evc.mes_num, evc.tipo_nombre).reindex(index=ORDEN_MES, columns=orden_ev)
abajo = np.zeros(12)
for c, col in enumerate(orden_ev):
    ax[1].bar(NOM_MES, comp[col], bottom=abajo, color=PAL[c], label=col, edgecolor="white", linewidth=1)
    abajo += comp[col].values
ax[1].set(title="Eventos por mes y tipo", ylabel="n° de eventos"); ax[1].legend(fontsize=7)
plt.tight_layout()

g = sns.pairplot(evc.sample(4000, random_state=SEED), vars=ATR_EV, hue="tipo_nombre", hue_order=orden_ev,
                 palette=PAL[:KE], markers=MARCADORES[:KE], plot_kws=dict(s=8, alpha=0.5, linewidth=0),
                 diag_kind="kde", corner=True, height=2.3)
g.figure.suptitle("Las 4 variables del clustering de eventos (muestra de 4.000)", y=1.02)
sns.move_legend(g, "upper right", bbox_to_anchor=(0.95, 0.95), title="")''')

code('''fig, ax = plt.subplots(1, len(orden_ev), figsize=(16, 7), sharey=True)
for c, (a, col) in enumerate(zip(ax, orden_ev)):
    sub = evc[evc.tipo_nombre == col]
    a.scatter(ev.lon, ev.lat, s=0.2, color="#e3e2de")
    a.scatter(sub.lon, sub.lat, s=np.clip(sub.area_km2 / 3, 1, 150), color=PAL[c], alpha=0.5)
    a.set(title=col.replace(": ", ":\\n", 1).replace(" (", "\\n("), xlim=(-74.5, -69.5), ylim=(-42, -30), xlabel="lon"); a.set_aspect(1.25)
ax[0].set_ylabel("lat")
fig.suptitle("Dónde ocurre cada tipo de incendio (tamaño del punto ~ área)"); plt.tight_layout()''')

code('''vis_e = evc.assign(inicio_txt=evc.inicio.dt.strftime("%Y-%m-%d"))
fig = px.scatter_3d(vis_e, x="frac_noche", y="rh_min", z="log_area", color="tipo_nombre",
                    color_discrete_sequence=PAL, category_orders={"tipo_nombre": orden_ev},
                    hover_data={"inicio_txt": True, "region": True, "area_km2": True, "duracion_dias": True,
                                "frac_noche": ":.2f", "rh_min": ":.0f", "log_area": False},
                    labels={"frac_noche": "fracción nocturna", "rh_min": "humedad mínima (%)", "log_area": "log(área km²)"},
                    opacity=0.6, height=650, title="Tipos de incendio en 3 de sus 4 variables (sin proyectar) — arrastrar para rotar")
fig.update_traces(marker=dict(size=2.5, line=dict(width=0)))
fig.update_layout(legend=dict(title="", itemsizing="constant"), margin=dict(l=0, r=0, t=50, b=0))
fig.show()''')

code('''print("Eventos más representativos de cada tipo (los más cercanos al centroide):")
d_cent = np.linalg.norm(Xe - km_e.cluster_centers_[km_e.labels_], axis=1)
evc["dist_centroide"] = d_cent
cols = ["tipo_nombre", "inicio", "region", "area_km2", "duracion_dias", "frp_max", "frac_noche", "t2m_max", "rh_min"]
display(evc.sort_values("dist_centroide").groupby("tipo_nombre").head(3).sort_values("tipo_nombre")[cols].round(2))
print("\\n¿En qué tipo caen los 15 eventos más grandes?")
print(evc.nlargest(15, "area_km2").tipo_nombre.value_counts().to_string())''')

code('''# relacion con el resto del trabajo: ¿cuanto de los focos de cada region-mes viene de cada tipo?
fe_t = fe.merge(evc[["tipo_nombre"]], left_on="evento", right_index=True, how="left")
fe_t["tipo_nombre"] = fe_t.tipo_nombre.fillna("eventos de 1-2 focos")
part = pd.crosstab(fe_t.fecha.dt.month, fe_t.tipo_nombre, normalize="index").reindex(index=ORDEN_MES)
part = part[[c for c in orden_ev if c in part] + ["eventos de 1-2 focos"]]
ax = part.plot.bar(stacked=True, figsize=(13, 4), color=PAL[:KE] + ["#c9c8c3"], width=0.85, edgecolor="white")
ax.set(title="Composición de los focos de cada mes según el tipo de evento", xticklabels=NOM_MES, xlabel="", ylabel="fracción de focos")
ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left"); plt.xticks(rotation=0); plt.tight_layout()''')

md("""**Resultado del clustering exploratorio de incendios.**
- **Los focos FIRMS mezclan fenómenos distintos, y el clustering los separa.** K-Means y Ward reproducen los mismos cuatro tipos:
  - **Quema diurna de 1 día:** el grupo más numeroso. Se concentra en otoño (mar–may), con humedad normal y sin actividad nocturna. Corresponde a quemas agrícolas o de desechos.
  - **Fuego diurno de varios días:** también de otoño. Son quemas más extensas o reiteradas en el mismo sector.
  - **Foco nocturno corto:** eventos chicos que se detectan de noche, la mitad en verano.
  - **Incendio grande de verano:** el tipo minoritario. Dura varios días, ocurre con aire seco y arde de día y de noche. Contiene a todos los megaincendios conocidos (2017, 2023).
- **Esto explica el doble máximo** (verano en el centro, otoño en el sur) de la sección 2.3 y el problema de las quemas agrícolas en P3.
- **Siguiente paso:** usar la etiqueta de tipo para **filtrar o ponderar los focos antes de los modelos supervisados**, por ejemplo contando solo los "incendios grandes de verano" como variable objetivo en P1 y P3.""")

md("""## 7. Próximos pasos (hito 3)
- Incorporar cobertura de suelo (tipo de vegetación) y densidad de población o distancia a caminos, que explican la ignición, la parte que el clima no puede predecir. Usar VIIRS (375 m) a partir de 2012.
- Para P1, probar modelos en dos etapas (¿hay superficie quemada? / ¿cuánta?) y objetivos de conteo (Poisson / Tweedie), y predecir a escala píxel-mes.
- Usar los tipos de evento de la sección 6 para separar quemas agrícolas de incendios forestales en la variable objetivo.
- Para P2, probar Isolation Forest y calcular las anomalías por píxel en vez de por región.
- Para P3, calibrar las probabilidades de alto riesgo (la muestra 1:10 infla la probabilidad predicha) y validar por región.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "era5_firms.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("escrito", out)
