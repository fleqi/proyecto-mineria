"""Genera hito2/notebooks/p2_dias_forestales.ipynb: experimento autocontenido que responde P2 (por dias, solo incendios
forestales) y aporta evidencia para P3."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md('<a href="https://colab.research.google.com/github/fleqi/proyecto-mineria/blob/main/hito2/notebooks/p2_dias_forestales.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# P2 por días: ¿los días climáticamente atípicos coinciden con incendios forestales?
**P2 (hito 1):** ¿Qué periodos se comportan atípicamente con respecto a variables históricas? ¿Coinciden con incendios detectados?
**P3 (hito 1), evidencia:** ¿Se pueden reconocer situaciones de alto riesgo? ¿Qué variable meteorológica pesa más?

Experimento autocontenido (corre de principio a fin en ~1–2 minutos). Solo **incendios forestales**; las quemas agrícolas se usan como comparación.

### Resultados
| | Esperado sin relación | Incendio forestal | Quema |
|---|---|---|---|
| **P2:** inicios en días calurosos, de aire seco y suelo seco | 35 % (son el 35 % de los días) | **74 %** | 60 % |
| **P2:** inicios en días atípicos | 5 % | **20 %** | 10 % |
| **P3:** inicios con humedad mínima muy baja el día anterior | 10 % | **55 %** | 28 % |
| **P3:** inicios con T máx muy alta el día anterior | 10 % | **52 %** | 24 % |
| **P3:** inicios con un día cálido-seco 7 días antes | 35 % | **57 %** | 42 % |

**Respuesta corta.** Los días climáticamente atípicos (calurosos, secos y ventosos) **sí coinciden** con el inicio de incendios forestales, mucho más que con las quemas. Las variables que más pesan son las del **tiempo de los días previos** (humedad del aire, temperatura y viento), y la señal aparece con hasta **una semana de anticipación**.

**Cómo leer los resultados.**
- **Anomalía (z):** cuánto se aleja el clima de un día de lo normal para **ese píxel y ese mes** (2001–2020). 0 = normal, +2 = muy por encima.
- **Inicio:** primer día con fuego de ese tipo en un píxel (~10 × 10 km), después de un día sin fuego.
- **% de días vs % de incendios:** para cada tipo de día se compara qué fracción de **todos los días** es de ese tipo con qué fracción de los **inicios de incendio** cayó en ese tipo. Si un tipo es el 35 % de los días pero tiene el 75 % de los incendios, en ese tipo de día empiezan más incendios de lo esperado.
- **Rojo = incendio forestal, verde = quema.**""")

code('''import sys, subprocess
from pathlib import Path
if "google.colab" in sys.modules:
    if not Path("/content/proyecto-mineria").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/fleqi/proyecto-mineria", "/content/proyecto-mineria"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "netcdf4"], check=True)
    REPO = Path("/content/proyecto-mineria")
else:
    REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == "notebooks" else Path.cwd()
H2, ERA5 = REPO / "hito2" / "data", REPO / "hito1" / "data" / "era5land"

import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import normalized_mutual_info_score
warnings.filterwarnings("ignore")
SEED = 0
COL = {"forestal": "#e34948", "quema": "#1baf7a"}
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False''')

# =========================================================================
md("""## 1. Incendios forestales vs quemas
1. **Focos → eventos:** dos focos FIRMS son del mismo evento si están a ≤ 1 km y ≤ 1 día, en forma encadenada (DBSCAN).
2. **Eventos → tipos:** los eventos con ≥ 3 focos se agrupan en 4 tipos (K-Means) **solo por cómo se comporta el fuego**: fracción de detecciones nocturnas, duración y área. **Sin clima**, para no hacer trampa al compararlos con el clima después.
3. **Etiqueta:** el tipo de mayor área es **incendio forestal**; los tipos diurnos son **quemas**.

(Se usa la escala de 1 km y 1 día porque, en `incendios_forestales.ipynb`, dio el grupo forestal más limpio: 88 % en verano y 94 % con cicatriz en el satélite de área quemada.)""")

code('''fe = pd.read_csv(H2 / "focos.csv", parse_dates=["acq_date"])
pixeles = (pd.concat([pd.read_csv(f, usecols=["pixel", "lat", "lon", "region"]) for f in sorted(H2.glob("pixel_dia_*.csv"))])
           .query("region != 'CHILE'").drop_duplicates("pixel").astype({"pixel": int}).set_index("pixel"))

# focos -> eventos (1 km, 1 dia)
dia_n = (fe.acq_date - pd.Timestamp("2000-01-01")).dt.days
fe["evento"] = DBSCAN(eps=1.0, min_samples=1, n_jobs=-1).fit(
    np.c_[fe.longitude * 111.32 * np.cos(np.deg2rad(fe.latitude)), fe.latitude * 110.57, dia_n]).labels_
fe["celda"] = list(zip((fe.latitude / 0.01).round().astype(int), (fe.longitude / 0.01).round().astype(int)))
g = fe.assign(dia_n=dia_n).groupby("evento")
ev = pd.DataFrame({"focos": g.size(), "area": g.celda.nunique(), "dias": g.dia_n.max() - g.dia_n.min() + 1,
                   "noche": g.daynight.apply(lambda s: (s == "N").mean())})
ev = ev[ev.focos >= 3]

# eventos -> tipos, solo con el comportamiento del fuego
ev["tipo"] = KMeans(4, n_init=20, random_state=SEED).fit_predict(
    StandardScaler().fit_transform(np.c_[ev.noche, np.log(ev.dias), np.log(ev.area)]))
perf = ev.groupby("tipo")[["area", "noche"]].median()
ev["grupo"] = "quema"
ev.loc[ev.tipo == perf.noche.idxmax(), "grupo"] = "otro (nocturno corto)"
ev.loc[ev.tipo == perf.area.idxmax(), "grupo"] = "forestal"
DIAS = {k: fe.loc[fe.evento.isin(ev.index[ev.grupo == k]), ["pixel", "acq_date"]].drop_duplicates() for k in ["forestal", "quema"]}
print(ev.groupby("grupo").agg(eventos=("focos", "size"), focos_medianos=("focos", "median"), area_mediana_km2=("area", "median"),
                              dias_medios=("dias", "mean"), frac_nocturna=("noche", "mean")).round(2).to_string())
print({k: f"{len(v):,} píxel-días" for k, v in DIAS.items()})''')

# =========================================================================
md("""## 2. Clima diario y anomalías
De cada píxel con algún incendio forestal se leen **todos los días de 2000 a 2026** de ERA5-Land (archivo por archivo, solo esos píxeles): T máx, humedad relativa mínima, ráfaga máxima, humedad de suelo y lluvia. Con la lluvia se calculan la **lluvia de los 30 días previos** y los **días seguidos sin lluvia**. Todo se pasa a **anomalía (z)** respecto a ese píxel y mes calendario.

Las tablas son de **días × píxeles**: `Z[variable]` (anomalías) e `INICIO[tipo]` (verdadero el día en que empieza un fuego de ese tipo).""")

code('''PIX = np.array(sorted(DIAS["forestal"].pixel.unique()))
ARCHIVOS = sorted(ERA5.glob("era5land_*.nc"))
with xr.open_dataset(ARCHIVOS[0]) as ds0:
    IY = np.abs(ds0.latitude.values[None, :] - pixeles.loc[PIX, "lat"].values[:, None]).argmin(1)
    IX = np.abs(ds0.longitude.values[None, :] - pixeles.loc[PIX, "lon"].values[:, None]).argmin(1)
VARS = ["t2m_max", "rh_min", "ws10_max", "swvl1", "tp_sum"]
partes, fechas = {v: [] for v in VARS}, []
for f in ARCHIVOS:
    with xr.open_dataset(f) as ds:
        fechas.append(ds.time.values)
        for v in VARS:
            partes[v].append(ds[v].values[:, IY, IX].astype(np.float32))
FECHAS = pd.DatetimeIndex(np.concatenate(fechas))
S = {v: np.concatenate(partes[v]) for v in VARS}
del partes
NT, NP = S["t2m_max"].shape

# sequia: lluvia de los 30 dias previos y dias seguidos sin lluvia (< 1 mm) antes de cada dia
c = np.vstack([np.zeros((1, NP)), np.cumsum(np.nan_to_num(S["tp_sum"]), 0)])
S["tp_prev30"] = np.full((NT, NP), np.nan, np.float32); S["tp_prev30"][30:] = c[30:NT] - c[:NT - 30]
S["dias_sin_lluvia"] = np.zeros((NT, NP), np.float32)
for t in range(1, NT):
    S["dias_sin_lluvia"][t] = np.where(S["tp_sum"][t - 1] < 1, S["dias_sin_lluvia"][t - 1] + 1, 0)

# anomalias respecto a ese pixel y mes calendario (2001-2020)
ANOM = ["t2m_max", "rh_min", "ws10_max", "swvl1", "tp_prev30", "dias_sin_lluvia"]
NOMBRES = {"t2m_max": "T máx", "rh_min": "humedad mínima", "ws10_max": "ráfaga máxima", "swvl1": "humedad de suelo",
           "tp_prev30": "lluvia 30 días previos", "dias_sin_lluvia": "días sin lluvia"}
MES, BASE = FECHAS.month.values, (FECHAS.year >= 2001) & (FECHAS.year <= 2020)
Z = {}
for v in ANOM:
    Z[v] = np.full((NT, NP), np.nan, np.float32)
    for m in range(1, 13):
        sel = MES == m
        mu, sd = np.nanmean(S[v][sel & BASE], 0), np.nanstd(S[v][sel & BASE], 0)
        Z[v][sel] = np.clip((S[v][sel] - mu) / np.where(sd > 0, sd, np.nan), -5, 5)
del S

# inicios de fuego por (dia, pixel)
col_pix = {p: j for j, p in enumerate(PIX)}
VALIDO = (FECHAS >= "2001-01-01") & (FECHAS <= "2026-06-30")
INICIO = {}
for k, d in DIAS.items():
    d = d[d.pixel.isin(col_pix)]
    M = np.zeros((NT, NP), bool)
    t = FECHAS.get_indexer(d.acq_date)
    M[t[t >= 0], d.pixel.map(col_pix).values[t >= 0]] = True
    INICIO[k] = M & ~np.vstack([np.zeros((1, NP), bool), M[:-1]]) & VALIDO[:, None]
print(f"{NP} píxeles × {NT:,} días | inicios:", {k: int(v.sum()) for k, v in INICIO.items()})''')

# =========================================================================
md("""## 3. P2: tipos de día, días atípicos y coincidencia con incendios

### 3.1 Clustering de días (solo números, sin interpretar)
K-Means agrupa todos los días (≈ 6,5 millones de píxel-días, 2001–2026) en **4 grupos** según sus 6 anomalías. Se ajusta con una muestra de 300 mil días y se asigna a todos. El algoritmo solo entrega un número de grupo (C0–C3) y el centro de cada grupo.

Un día es **atípico** si está entre el 5 % más lejano del centro de su grupo. Este umbral se fija **antes** de ver los resultados.""")

code('''t_ok, p_ok = np.nonzero(VALIDO[:, None] & np.isfinite(np.stack([Z[v] for v in ANOM], -1)).all(-1))
XZ = np.stack([Z[v][t_ok, p_ok] for v in ANOM], 1)          # una fila por pixel-dia, una columna por anomalia
idx = np.random.default_rng(SEED).choice(len(XZ), 300_000, replace=False)
km = KMeans(4, n_init=10, random_state=SEED).fit(XZ[idx])   # se ajusta con una muestra y se asigna a todos
lab = km.predict(XZ)
cent = pd.DataFrame(km.cluster_centers_, columns=ANOM, index=[f"C{c}" for c in range(4)])
dist = np.linalg.norm(XZ - km.cluster_centers_[lab], axis=1)
LAB = np.full((NT, NP), -1, np.int8); LAB[t_ok, p_ok] = lab                                   # grupo de cada (dia, pixel)
ATIP = np.zeros((NT, NP), bool); ATIP[t_ok, p_ok] = dist > np.quantile(dist, 0.95)             # dia atipico
print("% de los días en cada grupo:", {f"C{c}": round(100 * (lab == c).mean(), 1) for c in range(4)})''')

md("""### 3.2 Gráfico de los clusters
- **Izquierda:** el centro de cada grupo, es decir, su anomalía promedio en cada variable. Rojo = sobre lo normal, azul = bajo lo normal.
- **Centro:** una muestra de 20 mil días proyectada en 2 dimensiones con PCA, coloreada por grupo. Las X negras son los centros de los grupos. Como el clustering usa 6 variables, la proyección en 2D pierde parte de la separación.
- **Derecha:** la misma proyección, con los **inicios de incendio forestal** en rojo sobre los días en gris. Muestra en qué zona de la nube empiezan los incendios.""")

code('''from sklearn.decomposition import PCA
COL_C = ["#2a78d6", "#eb6834", "#4a3aa7", "#eda100"]
pca = PCA(2, random_state=SEED).fit(XZ[idx])
m = np.random.default_rng(SEED + 1).choice(len(XZ), 20_000, replace=False)
P, C = pca.transform(XZ[m]), pca.transform(km.cluster_centers_)
y_f = INICIO["forestal"][t_ok, p_ok]
F = pca.transform(XZ[y_f])                                  # todos los inicios de incendio forestal

fig, ax = plt.subplots(1, 3, figsize=(19, 5), gridspec_kw={"width_ratios": [1.1, 1, 1]})
sns.heatmap(cent.set_axis([NOMBRES[v] for v in ANOM], axis=1), cmap="RdBu_r", center=0, vmin=-2, vmax=2,
            annot=True, fmt=".1f", ax=ax[0], cbar_kws={"label": "anomalía media (z)"})
ax[0].set_title("Centro de cada grupo")
for c in range(4):
    ax[1].scatter(*P[lab[m] == c].T, s=3, alpha=0.4, color=COL_C[c], label=f"C{c}")
ax[1].scatter(*C.T, s=200, marker="X", color="black", label="centros")
ax[2].scatter(*P.T, s=3, alpha=0.3, color="#c9c8c3", label="días (muestra)")
ax[2].scatter(*F.T, s=6, alpha=0.6, color=COL["forestal"], label="inicio de incendio forestal")
for a, t in zip(ax[1:], ["Días por grupo (PCA)", "¿Dónde empiezan los incendios forestales?"]):
    a.set(title=t, xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%} de la varianza)",
          ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ley = a.legend(fontsize=8, loc="upper right")
    for h in ley.legend_handles:
        h.set_sizes([30])   # mismo tamaño para todos los simbolos de la leyenda
plt.tight_layout()
print("cargas del PCA (qué variable define cada eje):")
pd.DataFrame(pca.components_.T, index=[NOMBRES[v] for v in ANOM], columns=["PC1", "PC2"]).round(2)''')

md("""### 3.3 Decisiones tomadas después de ver el gráfico
El algoritmo no sabe qué significa cada grupo; estas decisiones son **nuestras**, y salen de leer el mapa de calor:
1. **Nombre de cada grupo:** se describe con sus **tres anomalías más marcadas** (las celdas de color más intenso de su fila). Por ejemplo, el grupo con T máx +0,7, humedad mínima −0,7 y humedad de suelo −0,4 se llama "caluroso, aire seco, suelo seco". Sirve solo para leer los resultados; no cambia ningún cálculo.
2. **Grupo "cálido-seco":** el de mayor T máx y menor humedad del aire y del suelo. Es el que se sigue en la sección 5 para ver si anticipa incendios. Se elige por su clima, no por cuántos incendios tiene.

La regla se escribe en código para que sea reproducible, pero es la misma lectura que se haría a mano del mapa de calor.""")

code('''DESCR = {"t2m_max": ("caluroso", "frío"), "rh_min": ("aire húmedo", "aire seco"), "ws10_max": ("ventoso", "calmo"),
         "swvl1": ("suelo húmedo", "suelo seco"), "tp_prev30": ("mes lluvioso", "mes seco"), "dias_sin_lluvia": ("racha seca", "llovió hace poco")}
def nombrar(fila):
    """Las tres anomalias mas marcadas del centro del grupo, en palabras."""
    top = fila.abs().sort_values(ascending=False).index[:3]
    return ", ".join(DESCR[v][0 if fila[v] > 0 else 1] for v in top)
NOMBRE = {c: nombrar(cent.loc[f"C{c}"]) for c in range(4)}
CALIDO_SECO = int(np.argmax((cent.t2m_max - cent.rh_min - cent.swvl1).values))
for c in range(4):
    print(f"C{c}: {NOMBRE[c]}" + ("   <- grupo cálido-seco" if c == CALIDO_SECO else ""))''')

md("""### 3.4 ¿Coinciden con incendios forestales?
Tabla de contingencia (`pd.crosstab`) entre el **grupo** de cada día y si ese día **empezó un incendio**. Para cada grupo se comparan dos porcentajes:
- **% de los días:** qué fracción de todos los días es de ese grupo.
- **% de los inicios:** qué fracción de los inicios de incendio forestal (o de quema) cayó en días de ese grupo.

Si el clima no tuviera relación con el fuego, los dos porcentajes serían parecidos. Si un grupo tiene un % de inicios mucho **mayor** que su % de días, en ese tipo de día empiezan más incendios de lo esperado.""")

code('''def composicion(estado, k, desfase=0):
    """% de los dias que cumplen 'estado' y % de los inicios de 'k' cuyo dia 'desfase' dias antes lo cumplia."""
    e = np.zeros_like(estado); e[desfase:] = estado[:NT - desfase]
    e, y = e[t_ok, p_ok], INICIO[k][t_ok, p_ok]
    return 100 * e.mean(), 100 * e[y].mean()

y_f, y_q = INICIO["forestal"][t_ok, p_ok], INICIO["quema"][t_ok, p_ok]
nombre_dia = pd.Series(lab).map(lambda c: f"C{c}: {NOMBRE[c]}")
tabla = pd.DataFrame({"% de los días": 100 * pd.crosstab(nombre_dia, "n", normalize=True)["n"],
                      "% de los inicios forestales": 100 * pd.crosstab(nombre_dia[y_f], "n", normalize=True)["n"],
                      "% de los inicios de quema": 100 * pd.crosstab(nombre_dia[y_q], "n", normalize=True)["n"]}).rename_axis(None)
tabla.loc["atípico (5 % de los días)"] = [composicion(ATIP, "forestal")[0], composicion(ATIP, "forestal")[1], composicion(ATIP, "quema")[1]]
ax = tabla.plot.barh(figsize=(9, 4), color=["#c9c8c3", COL["forestal"], COL["quema"]])
ax.set(title="¿En qué tipo de día empiezan los incendios?", xlabel="%", ylabel=""); ax.invert_yaxis()
plt.tight_layout()
tabla.round(1)''')

md("""**Validación externa (clase Clustering III y tutorial 4).** El curso evalúa un clustering contra una etiqueta conocida con **pureza**, **entropía** e **información mutua normalizada (NMI)**. Aquí la etiqueta es "empezó un incendio forestal: sí / no".

Con un evento tan raro (≈ 1 inicio cada 5.000 días) estas medidas casi no informan: todos los grupos son > 99,9 % "sin incendio", así que la pureza sale ≈ 1 y la entropía y la NMI ≈ 0 **aunque el clima sí se relacione con el fuego**. Están pensadas para clases de tamaño parecido. Se muestran para dejarlo documentado; la comparación de porcentajes de arriba es la que responde la pregunta.""")

code('''cont = pd.crosstab(lab, y_f)                                   # grupos x (sin incendio, con incendio)
pureza = cont.max(axis=1).sum() / cont.values.sum()
frac = cont.div(cont.sum(axis=1), axis=0)
entropia = (cont.sum(axis=1) / cont.values.sum() * -(frac * np.log2(frac.where(frac > 0, 1))).sum(axis=1)).sum()
print(f"pureza: {pureza:.4f} | entropía: {entropia:.4f} bits | NMI: {normalized_mutual_info_score(y_f, lab):.4f}")
print(f"(referencia: con un solo grupo para todos los días, la pureza ya sería {1 - y_f.mean():.4f})")''')

md("""**Respuesta P2.**
- **Los días atípicos sí coinciden con incendios forestales.** Los días *calurosos, de aire seco y suelo seco* (C1) son el **35 %** de todos los días, pero en ellos empezó el **74 %** de los incendios forestales. Los días **atípicos** son el 5 % de los días y concentran el **20 %** de los inicios.
- **Las quemas siguen menos al clima:** en los días cálido-secos empezó el 60 % de las quemas, y en los atípicos el 10 %.
- **Los días húmedos casi no tienen incendios forestales:** los días lluviosos (C2) y fríos y húmedos (C3) son el 48 % de los días, pero tuvieron solo el 6 % de los inicios.
- **Validación externa del curso:** la pureza (≈ 1), la entropía y la NMI (≈ 0) no detectan esta relación, porque el incendio es un evento rarísimo (≈ 1 de cada 5.000 días) y todos los grupos son casi 100 % "sin incendio". Por eso la pregunta se responde comparando los porcentajes.
- *Nota:* los 4 tipos de día son zonas de un continuo, no grupos separados (ver el gráfico de PCA). Sirven para clasificar los días; la conclusión no depende de que sean grupos naturales.""")

# =========================================================================
md("""## 4. Evidencia para P3: ¿qué variable pesa más?
**a) El clima alrededor del inicio.** Alineamos todos los inicios en el día 0 y promediamos cada anomalía desde 30 días antes hasta 10 después. Si una curva se aleja de 0 **antes** del día 0, esa variable avisa antes del fuego.

**b) Cada variable por separado.** Para cada variable se marcan los días en su **10 % más extremo** en la dirección de riesgo (más calor, aire más seco, más viento, suelo más seco, menos lluvia, racha seca más larga). Por definición son el 10 % de los días. Luego se mira qué % de los inicios de incendio tuvo **el día anterior** en ese 10 % extremo. Si una variable no influyera, sería ~10 %; cuanto más alto, más pesa.""")

code('''DESDE, HASTA = -30, 10
offs = np.arange(DESDE, HASTA + 1)
fig, axs = plt.subplots(2, 3, figsize=(16, 6.5), sharex=True)
for a, v in zip(axs.flat, ANOM):
    for k in ["forestal", "quema"]:
        t, p = np.nonzero(INICIO[k])
        ok = (t + DESDE >= 0) & (t + HASTA < NT)
        V = Z[v][t[ok][:, None] + offs, p[ok][:, None]]
        m, ci = np.nanmean(V, 0), 1.96 * np.nanstd(V, 0) / np.sqrt(np.sum(~np.isnan(V), 0))
        a.plot(offs, m, color=COL[k], label=k); a.fill_between(offs, m - ci, m + ci, color=COL[k], alpha=0.2)
    a.axhline(0, color="gray", lw=1); a.axvline(0, color="k", lw=1, ls="--"); a.set_title(f"{NOMBRES[v]} (z)")
axs[0, 0].legend(); axs[1, 1].set_xlabel("días desde el inicio del fuego")
plt.tight_layout()

# b) % de los inicios cuyo dia anterior tuvo la variable en su 10 % mas extremo (esperado: 10 %)
SIGNO = {"t2m_max": 1, "rh_min": -1, "ws10_max": 1, "swvl1": -1, "tp_prev30": -1, "dias_sin_lluvia": 1}
peso = {}
for v in ANOM:
    x = SIGNO[v] * Z[v]
    extremo = x >= np.nanquantile(x[t_ok, p_ok], 0.9)
    peso[NOMBRES[v]] = {f"% inicios {k}": composicion(extremo, k, desfase=1)[1] for k in ["forestal", "quema"]}
peso = pd.DataFrame(peso).T.sort_values("% inicios forestal")
ax = peso.plot.barh(figsize=(8, 3.5), color=[COL["forestal"], COL["quema"]])
ax.axvline(10, color="gray", lw=1, ls="--"); ax.set(title="% de inicios con el día anterior en el 10 % extremo (línea: 10 % esperado)", xlabel="%")
plt.tight_layout()
peso.iloc[::-1].round(1)''')

md("""**Evidencia para P3: qué variable pesa más.**
- **El clima se deteriora antes del inicio** (gráfico de curvas). El aire se va secando durante semanas, la temperatura sube la última semana y el día anterior a la primera detección es el peor: muy caluroso, muy seco y con un pico de **viento**. En las quemas todo es mucho más débil. (El pico está en el día −1 probablemente porque MODIS detecta el fuego el día después de que se enciende.)
- **Ranking de variables:** % de los inicios de incendio forestal cuyo día anterior estuvo en el 10 % más extremo de cada variable (sin relación sería 10 %):
  1. **Humedad mínima muy baja: 55 %** (quemas: 28 %).
  2. **T máx muy alta: 52 %** (quemas: 24 %).
  3. **Ráfaga muy fuerte: 40 %** (quemas: 17 %).
  4. Racha sin lluvia larga: 14 %. La lluvia de los 30 días previos (10 %) y la humedad de suelo (7 %) **no discriminan** por sí solas.
- **Interpretación:** para que **empiece** un incendio forestal pesa más el **tiempo de los días previos** (aire seco, calor, viento) que la sequía acumulada. Cada variable se mide por separado y están correlacionadas (los días calurosos suelen ser secos), así que el ranking indica importancia relativa, no efectos independientes.""")

# =========================================================================
md("""## 5. Evidencia para P3: ¿se puede anticipar?
Qué % de los inicios de incendio tuvo un día **cálido-seco** (o **atípico**) **k días antes**, comparado con el % de días que son de ese tipo (lo esperado si no hubiera relación). Con *k* ≥ 1 es información disponible **antes** del fuego. Ojo: las olas de calor duran varios días, así que parte del efecto a 1–3 días es que el día del incendio también es cálido y seco; lo más confiable es el efecto a 7 días y la diferencia con las quemas.""")

code('''K = [0, 1, 2, 3, 7, 14]
ESTADOS = [("cálido-seco", LAB == CALIDO_SECO), ("atípico", ATIP)]
ant = pd.DataFrame({(e, k): [composicion(est, k, d)[1] for d in K] for e, est in ESTADOS for k in ["forestal", "quema"]}, index=K)
esperado = {e: composicion(est, "forestal")[0] for e, est in ESTADOS}    # % de los dias que son de ese tipo
ant.index.name = "días antes"
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for a, (e, _) in zip(ax, ESTADOS):
    for k in ["forestal", "quema"]:
        a.plot(K, ant[(e, k)], marker="o", color=COL[k], label=f"% de inicios de {k}")
    a.axhline(esperado[e], color="gray", lw=1, ls="--", label=f"% de días {e} ({esperado[e]:.0f} %, esperado)")
    a.set(title=f"Inicios con un día {e} k días antes", xlabel="k (días antes)", ylabel="%"); a.legend(fontsize=8)
plt.tight_layout()
print({f"% de días {e}": round(v, 1) for e, v in esperado.items()})
ant.round(1)''')

md("""## Conclusión
**P2.** Sí hay periodos climáticamente atípicos que coinciden con incendios forestales: los días calurosos y secos son un tercio de los días, pero en ellos empiezan tres de cada cuatro incendios forestales. La relación es más fuerte que en las quemas, lo que confirma la hipótesis del hito 1 para los incendios forestales.

**Evidencia para P3.**
- **Se pueden reconocer situaciones de alto riesgo, y con anticipación:** el 77 % de los incendios forestales tuvo un día cálido-seco el día anterior y el 57 % lo tuvo 7 días antes (lo esperado sin relación es 35 %). A los 14 días ya no hay señal (35 %).
- **La variable que más pesa es la humedad mínima del aire**, seguida de la temperatura máxima y el viento de los días previos.
- **Esto sugiere cómo armar el clasificador de P3:** a escala **diaria**, con el tiempo de los días previos (no el promedio mensual), y entrenado solo con incendios forestales.

**Limitaciones.**
- Solo se miran los píxeles donde hubo incendios forestales: dice **cuándo** hay más riesgo en lugares que se queman, no **dónde** ocurrirá el próximo incendio.
- Los días consecutivos se parecen (las olas de calor duran varios días), así que parte de la señal a 1–3 días es persistencia. Lo más sólido es el contraste con las quemas y la señal a 7 días.
- La etiqueta forestal sale de un clustering (sin clima), no de registros de terreno.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "p2_dias_forestales.ipynb"
nbf.write(nb, out)
print("escrito", out)
