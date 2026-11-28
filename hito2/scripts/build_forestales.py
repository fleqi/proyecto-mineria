"""Genera hito2/notebooks/incendios_forestales.ipynb.

Eventos de incendio (con control de fusiones) -> etiqueta forestal vs quemas y otros -> P1, P2 y P3 para cada tipo de fuego.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md('<a href="https://colab.research.google.com/github/fleqi/proyecto-mineria/blob/main/hito2/notebooks/incendios_forestales.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# Hito 2 — Las preguntas del hito 1, separando incendios forestales de quemas
Los focos FIRMS y la superficie quemada MCD64A1 registran **todo** el fuego: incendios forestales, pero también quemas agrícolas y de desechos. Las preguntas del hito 1 son sobre **incendios forestales**, así que este notebook las responde dos veces y compara:

| Parte | Fuego que se analiza |
|---|---|
| **A** | **Incendios forestales** (quemas y otros filtrados) |
| **B** | **Quemas y otros** (todo el fuego que no es incendio forestal) |
| **C** | Comparación de los modelos de A, B y todo el fuego junto |

Antes hay que etiquetar cada fuego (secciones 1 y 2), con dos cuidados:
- **Fusión de incendios.** Al agrupar focos en eventos, dos incendios distintos (o muchas quemas vecinas) se pueden encadenar en un solo "evento grande". Se controla con dos escalas de agrupamiento.
- **Etiqueta no circular.** Los eventos se clasifican **solo con el comportamiento del fuego** (duración, área, actividad nocturna), sin clima, porque después los modelos predicen la etiqueta con el clima.

Este notebook es independiente del principal (`era5_firms.ipynb`): solo lee `pixel_dia_*.csv` y `focos.csv`.

**Preguntas del hito 1:**
- **P1:** ¿Es posible predecir la superficie quemada mensual de una región a partir de variables meteorológicas de este mes, de meses pasados y datos históricos anuales? (regresión)
- **P2:** ¿Qué meses se comportan atípicamente con respecto a variables históricas? ¿Coinciden con incendios detectados? (clustering)
- **P3:** ¿Es posible clasificar en periodos y regiones situaciones de alto riesgo de incendio? ¿Qué variable meteorológica tiene un mayor peso? (clasificación)""")

md("## 0. Configuración")

code('''import os, sys, subprocess
from pathlib import Path

EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    if not Path("/content/proyecto-mineria").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/fleqi/proyecto-mineria", "/content/proyecto-mineria"], check=True)
    REPO = Path("/content/proyecto-mineria")
else:
    REPO = Path.cwd().resolve().parents[1] if Path.cwd().name == "notebooks" else Path.cwd()
H2 = REPO / "hito2" / "data"

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn import metrics
from scipy.stats import spearmanr, chi2_contingency

warnings.filterwarnings("ignore")
SEED = 0
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
COL = {"A: forestal": PAL[7], "B: quemas y otros": PAL[2], "todo el fuego": "#7a7a7a"}
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=PAL)
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
REGIONES = ["I", "II", "III", "IV", "V", "RM", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
NOM_MES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
CORTE = 2018  # entrenamiento: temporadas <= 2018; prueba: 2019-2026''')

code('''tabla = pd.concat([pd.read_csv(f, parse_dates=["fecha"]) for f in sorted(H2.glob("pixel_dia_*.csv"))], ignore_index=True)
pix = (tabla[tabla.region != "CHILE"]
       .astype({"pixel": int, "focos": int, "dias_sin_lluvia": int, "anio": int, "mes_num": int, "temporada": int})
       .reset_index(drop=True))
del tabla
pix["fuego"] = ((pix.focos > 0) | (pix.area_quemada_km2 > 0)).astype(int)
fe = pd.read_csv(H2 / "focos.csv", parse_dates=["acq_date"])
print(f"píxel-días: {len(pix):,} ({pix.fuego.sum():,} con fuego) | focos: {len(fe):,}")''')

# =========================================================================
md("""## 1. Eventos de incendio y fusión
**De focos a eventos (DBSCAN espacio-temporal).** Dos focos son del mismo evento si están cerca en espacio y tiempo, en forma encadenada. Lo hacemos en dos escalas:
- **amplia:** ≤ 2 km y ≤ 2 días. Tolera días sin detección (nubes, humo), pero puede **fusionar** incendios distintos o quemas vecinas.
- **estricta:** ≤ 1 km y ≤ 1 día. Fusiona menos, pero puede **partir** un incendio real cuando el satélite no lo ve un día.

Como los vecinos de la escala estricta son un subconjunto de los de la amplia, cada evento estricto queda dentro de un evento amplio. Un evento amplio es **fusionado** si contiene **2 o más subeventos estrictos con ≥ 3 detecciones cada uno**: núcleos de fuego que, mirados de cerca, están separados.""")

code('''fe["dia_n"] = (fe.acq_date - pd.Timestamp("2000-01-01")).dt.days
X_KM = fe.longitude * 111.32 * np.cos(np.deg2rad(fe.latitude))
Y_KM = fe.latitude * 110.57
ESCALAS = {"amplia": (2.0, 2.0), "estricta": (1.0, 1.0)}
for esc, (eps_km, eps_dias) in ESCALAS.items():
    fe[f"ev_{esc}"] = DBSCAN(eps=1.0, min_samples=1, n_jobs=-1).fit(np.c_[X_KM / eps_km, Y_KM / eps_km, fe.dia_n / eps_dias]).labels_
fe["celda_1km"] = list(zip((fe.latitude / 0.01).round().astype(int), (fe.longitude / 0.01).round().astype(int)))

# ¿el foco esta en un pixel con area quemada MCD64A1 dentro de +-3 dias? (validacion externa, no entra al clustering)
quem = pix.loc[pix.area_quemada_km2 > 0, ["pixel", "fecha"]]
cerca = pd.concat([quem.assign(fecha=quem.fecha + pd.Timedelta(days=d)) for d in range(-3, 4)]).drop_duplicates().assign(cicatriz=True)
fe = fe.merge(cerca, left_on=["pixel", "acq_date"], right_on=["pixel", "fecha"], how="left").drop(columns="fecha")
fe["cicatriz"] = fe.cicatriz.fillna(False).astype(bool)

def tabla_eventos(col):
    g = fe.groupby(col)
    ev = pd.DataFrame({"detecciones": g.size(), "area_km2": g.celda_1km.nunique(),
                       "duracion_dias": g.dia_n.max() - g.dia_n.min() + 1,
                       "frac_noche": g.daynight.apply(lambda s: (s == "N").mean()),
                       "con_cicatriz": g.cicatriz.any(), "inicio": g.acq_date.min(),
                       "region": g.region.agg(lambda s: s.mode().iloc[0])})
    ev["mes_num"] = ev.inicio.dt.month
    return ev

EV = {esc: tabla_eventos(f"ev_{esc}") for esc in ESCALAS}
# fusion: subeventos estrictos con >= 3 detecciones dentro de cada evento amplio
grandes_est = EV["estricta"].index[EV["estricta"].detecciones >= 3]
n_sub = fe[fe.ev_estricta.isin(grandes_est)].groupby("ev_amplia").ev_estricta.nunique()
EV["amplia"]["n_subeventos"] = n_sub.reindex(EV["amplia"].index).fillna(0).astype(int)
EV["amplia"]["fusionado"] = EV["amplia"].n_subeventos >= 2
for esc, ev in EV.items():
    print(f"escala {esc}: {len(ev):,} eventos | con >= 3 detecciones: {(ev.detecciones >= 3).sum():,}")
ea = EV["amplia"]
print(f"eventos amplios fusionados: {ea.fusionado.sum():,} ({ea.fusionado.mean():.1%}) | "
      f"entre los 100 más grandes: {ea.nlargest(100, 'detecciones').fusionado.mean():.0%}")''')

code('''fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
ea3 = ea[ea.detecciones >= 3]
bins = np.logspace(np.log10(3), np.log10(ea3.detecciones.max() + 1), 25)
ax[0].hist([ea3[~ea3.fusionado].detecciones, ea3[ea3.fusionado].detecciones], bins=bins, stacked=True,
           color=["#c9c8c3", PAL[1]], label=["un solo núcleo", "fusionado (≥ 2 núcleos)"])
ax[0].set(xscale="log", yscale="log", title="Eventos amplios por tamaño", xlabel="detecciones", ylabel="eventos"); ax[0].legend()
fus = ea3.groupby(ea3.mes_num).fusionado.mean().reindex(range(1, 13))
ax[1].bar(NOM_MES, 100 * fus.values, color=PAL[1])
ax[1].set(title="% de eventos amplios (≥ 3 detecciones) que son fusiones, por mes de inicio", ylabel="%")
plt.tight_layout()
display(ea.nlargest(8, "detecciones")[["inicio", "region", "detecciones", "area_km2", "duracion_dias", "frac_noche", "n_subeventos"]].round(2))''')

md("""**Resultado: la prueba de fusión no distingue fusiones de fragmentación.**
- Con este criterio solo el 1,4 % de los eventos amplios son "fusionados", pero lo son **los 100 más grandes**. El incendio de Las Máquinas (Maule, enero de 2017, 3.195 detecciones) contiene **186** subeventos estrictos.
- Eso no significa que esté formado por 186 incendios distintos. A 1 km y 1 día (la escala estricta), un incendio grande real se **parte** en muchos pedazos: 1 km es aproximadamente el tamaño de un píxel MODIS, y basta un día sin detección (nubes, humo) para cortar la cadena.
- Por lo tanto, en los eventos grandes **no podemos saber** con estos datos si hubo fusión de incendios distintos o un solo incendio fragmentado. Para separarlos haría falta seguir los incendios día a día desde sus puntos de ignición (ver `hito2/notas/incendios_pequenos.txt`).
- **Cómo lo manejamos:** en vez de corregir eventos uno por uno, comparamos las dos escalas. La amplia puede sobrestimar el tamaño (fusiones) y la estricta puede subestimarlo (fragmentación). Si una conclusión se mantiene con ambas, no depende de cómo se resolvieron las fusiones.""")

# =========================================================================
md("""## 2. Tipos de evento y etiqueta forestal
En cada escala clasificamos los eventos con ≥ 3 detecciones con K-Means (*k* = 4) usando solo **`frac_noche`, `log_duracion` y `log_area`**. Los grupos se nombran por su perfil: el de mayor área mediana es **"grande"** (→ incendio forestal), el de mayor fracción nocturna es **"nocturno corto"**, y los otros dos son **diurnos** (quemas).

**¿Qué escala usar?** Se decide **antes de entrenar** cualquier modelo, con dos criterios que **no** entran al clustering y que un grupo "forestal" limpio debería cumplir:
- **% en verano (dic–feb):** los incendios forestales en Chile son sobre todo de verano; las quemas, de otoño.
- **% con cicatriz:** que MCD64A1 registre área quemada en el píxel de alguno de sus focos (±3 días).

Se elige la escala con mayor suma de ambos porcentajes en su grupo "grande". La otra escala se usa como **sensibilidad** en P3.

*Advertencia.* Estos tipos son zonas de un continuo, no grupos naturales: la única separación clara es diurno vs nocturno, y el tamaño es un gradiente. El acuerdo entre algoritmos (ARI) que se muestra está inflado porque las variables son discretas (días y celdas enteras).""")

code('''def tipificar(ev, k=4):
    evc = ev[ev.detecciones >= 3].copy()
    evc["log_area"], evc["log_duracion"] = np.log(evc.area_km2), np.log(evc.duracion_dias)
    X = StandardScaler().fit_transform(evc[["frac_noche", "log_duracion", "log_area"]])
    km = KMeans(k, n_init=20, random_state=SEED).fit(X)
    evc["tipo"] = km.labels_
    p = evc.groupby("tipo").agg(eventos=("area_km2", "size"), area_mediana=("area_km2", "median"),
                                duracion_media=("duracion_dias", "mean"), frac_noche=("frac_noche", "mean"),
                                pct_verano=("mes_num", lambda m: 100 * m.isin([12, 1, 2]).mean()),
                                pct_otono=("mes_num", lambda m: 100 * m.isin([3, 4, 5]).mean()),
                                pct_con_cicatriz=("con_cicatriz", lambda s: 100 * s.mean()))
    p["grupo"] = "diurno (quema)"
    p.loc[p.frac_noche.idxmax(), "grupo"] = "nocturno corto"
    p.loc[p.area_mediana.idxmax(), "grupo"] = "grande (forestal)"
    if "fusionado" in evc:
        p["pct_fusionados"] = evc.groupby("tipo").fusionado.mean() * 100
    evc["grupo"] = evc.tipo.map(p.grupo)
    idx = np.random.default_rng(SEED).choice(len(X), min(len(X), 6000), replace=False)
    calidad = {"silueta": metrics.silhouette_score(X, km.labels_, sample_size=5000, random_state=SEED),
               "ARI vs GMM": metrics.adjusted_rand_score(km.labels_, GaussianMixture(k, random_state=SEED).fit(X).predict(X)),
               "ARI vs Ward": metrics.adjusted_rand_score(km.labels_[idx], AgglomerativeClustering(k, linkage="ward").fit_predict(X[idx]))}
    return evc, p, calidad

TIP, PERF = {}, {}
for esc, ev in EV.items():
    TIP[esc], PERF[esc], cal = tipificar(ev)
    print(f"escala {esc}: " + " | ".join(f"{k} {v:.2f}" for k, v in cal.items()))
    display(PERF[esc].set_index("grupo").round(1))

criterio = pd.DataFrame({esc: PERF[esc].set_index("grupo").loc["grande (forestal)", ["eventos", "pct_verano", "pct_con_cicatriz"]]
                         for esc in ESCALAS}).T
criterio["puntaje (verano + cicatriz)"] = criterio.pct_verano + criterio.pct_con_cicatriz
ESC = criterio["puntaje (verano + cicatriz)"].idxmax()
ESC_ALT = [e for e in ESCALAS if e != ESC][0]
display(criterio.round(1))
print(f"escala elegida para la etiqueta forestal: {ESC} (sensibilidad: {ESC_ALT})")''')

md("""**Etiquetas de cada píxel-día** (con la escala elegida):
- **A: forestal**: tiene al menos un foco de un evento "grande".
- **B: quemas y otros**: tiene fuego (focos o área quemada) pero ningún foco forestal. Incluye las quemas diurnas, los focos nocturnos cortos, los eventos de 1–2 focos y el área quemada sin focos.

**Superficie quemada.** El día de quema de MCD64A1 tiene incertidumbre de algunos días, así que el área de un píxel-día cuenta como **forestal** si hay un foco forestal en ese píxel dentro de ±3 días. El resto del área cuenta como **B**.""")

code('''def etiquetar(esc):
    forest_ev = TIP[esc].index[TIP[esc].grupo == "grande (forestal)"]
    fd = fe.loc[fe[f"ev_{esc}"].isin(forest_ev), ["pixel", "acq_date"]].drop_duplicates().rename(columns={"acq_date": "fecha"})
    dia = pd.MultiIndex.from_frame(fd)
    ventana = pd.MultiIndex.from_frame(pd.concat([fd.assign(fecha=fd.fecha + pd.Timedelta(days=d)) for d in range(-3, 4)]).drop_duplicates())
    llave = pd.MultiIndex.from_frame(pix[["pixel", "fecha"]])
    return llave.isin(dia), llave.isin(ventana)

for esc, sufijo in [(ESC, ""), (ESC_ALT, "_alt")]:
    foco_forestal, area_forestal = etiquetar(esc)
    pix[f"A{sufijo}"] = (foco_forestal & (pix.focos > 0)).astype(int)
    pix[f"B{sufijo}"] = ((pix.fuego == 1) & (pix[f"A{sufijo}"] == 0)).astype(int)
    if sufijo == "":
        pix["area_A"] = pix.area_quemada_km2.where(area_forestal, 0.0)
        pix["area_B"] = pix.area_quemada_km2 - pix.area_A

print("píxel-días con fuego:", {k: int(pix[k].sum()) for k in ["A", "B", "A_alt", "B_alt"]})
tot = pix.area_quemada_km2.sum()
print(f"superficie quemada: A forestal {pix.area_A.sum() / tot:.1%} | B quemas y otros {pix.area_B.sum() / tot:.1%}")

fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
mens = pix.groupby("mes_num")[["area_A", "area_B"]].sum()
mens.plot.bar(stacked=True, ax=ax[0], color=[COL["A: forestal"], COL["B: quemas y otros"]], rot=0, width=0.85)
ax[0].set(title="Superficie quemada por mes", xlabel="", ylabel="km²"); ax[0].set_xticklabels(NOM_MES)
ax[0].legend(["A: forestal", "B: quemas y otros"])
reg = pix.groupby("region")[["area_A", "area_B"]].sum().reindex(REGIONES[3:])
reg.div(reg.sum(1), axis=0).plot.bar(stacked=True, ax=ax[1], color=[COL["A: forestal"], COL["B: quemas y otros"]], rot=0, width=0.85, legend=False)
ax[1].set(title="Fracción de la superficie quemada de cada región", xlabel="", ylabel="fracción")
plt.tight_layout()''')

md("""**Resultado del etiquetado.**
- **Se eligió la escala estricta**, con el criterio fijado antes de entrenar: su grupo "grande" es mucho más limpio. El 88 % ocurre en verano (contra 68 % en la amplia) y el 94 % deja cicatriz en MCD64A1 (contra 87 %). Con la escala amplia, el 28 % de los "grandes" es de otoño: ahí se cuelan quemas vecinas encadenadas.
- **El costo es la cantidad.** Los eventos "grandes" estrictos son los **núcleos más intensos** de los incendios grandes (duran ~1 día cada uno, por la fragmentación). Solo hay **1.153 píxel-días forestales** (627 para entrenar), contra 4.379 con la escala amplia. Es el equilibrio pureza vs cantidad: la etiqueta es muy limpia, pero hay pocos ejemplos.
- **Superficie quemada:** el **39 %** se asigna a incendios forestales y el 61 % a quemas y otros. Es menos que el ~50 % de la versión anterior, porque la etiqueta estricta es más exigente.
- **Consecuencia:** en las partes A y B, la parte B ("quemas y otros") contiene el 98 % de los píxel-días con fuego, así que se comporta casi igual que "todo el fuego".""")

# =========================================================================
md("""## Preparación común de los modelos
- **Región × mes** (P1 y P2): clima mensual estimado con la media ponderada por `peso` de los píxel-días de la región (igual que el notebook principal), y el fuego de cada tipo sumado.
- **Píxel × día** (P3): las variables del día y de los días previos.
- **Partición temporal:** entrenamiento con temporadas ≤ 2018 y prueba con 2019–2026.""")

code('''pix["mes"] = pix.fecha.dt.to_period("M")
pix["dia_seco"], pix["dia_calido"] = (pix.tp_sum < 1).astype(float), (pix.t2m_max > 30).astype(float)
MEDIAS = {"t2m_mean": "t2m_mean", "t2m_max": "t2m_max_mean", "t2m_min": "t2m_min_mean", "tp_sum": "tp_dia", "rh_mean": "rh_mean",
          "rh_min": "rh_min_mean", "ws10_mean": "ws10_mean", "ws10_max": "ws10_max_mean", "swvl1": "swvl1_mean",
          "ssrd_sum": "ssrd_dia", "evap": "evap_dia", "dia_seco": "frac_secos", "dia_calido": "frac_calidos",
          "dias_sin_lluvia": "dias_sin_lluvia", "tp_prev90": "tp_prev3", "tp_prev180": "tp_prev6", "tp_prev365": "tp_prev12"}
X, w, llave = pix[list(MEDIAS)], pix.peso, [pix.region, pix.mes]
rm = (X.fillna(0).mul(w, axis=0).groupby(llave).sum() / X.notna().mul(w, axis=0).groupby(llave).sum()).rename(columns=MEDIAS)
dias = rm.index.get_level_values("mes").days_in_month.values
for diaria, mensual in [("tp_dia", "tp_mes"), ("ssrd_dia", "ssrd_mes"), ("evap_dia", "evap_mes"),
                        ("frac_secos", "dias_secos"), ("frac_calidos", "dias_calidos")]:
    rm[mensual] = rm.pop(diaria) * dias
rm = rm.join(pix.groupby(llave).agg(area_total=("area_quemada_km2", "sum"), area_A=("area_A", "sum"), area_B=("area_B", "sum"),
                                    dias_A=("A", "sum"), dias_B=("B", "sum"), dias_total=("fuego", "sum"))).reset_index()
rm = rm.sort_values(["region", "mes"]).reset_index(drop=True)
g = rm.groupby("region")
rm["swvl1_prev1"], rm["t2m_max_prev1"] = g.swvl1_mean.shift(1), g.t2m_max_mean.shift(1)
rm["anio"], rm["mes_num"] = rm.mes.dt.year, rm.mes.dt.month
rm["temporada"] = rm.anio + (rm.mes_num >= 7)
rm["mes_sin"], rm["mes_cos"] = np.sin(2 * np.pi * rm.mes_num / 12), np.cos(2 * np.pi * rm.mes_num / 12)
VARS_CLIMA = ["t2m_mean", "t2m_max_mean", "t2m_min_mean", "tp_mes", "dias_secos", "dias_calidos", "rh_mean", "rh_min_mean",
              "ws10_mean", "ws10_max_mean", "swvl1_mean", "ssrd_mes", "evap_mes", "dias_sin_lluvia",
              "tp_prev3", "tp_prev6", "tp_prev12", "swvl1_prev1", "t2m_max_prev1"]
METEO = ["t2m_max", "t2m_min", "tp_sum", "rh_mean", "rh_min", "ws10_mean", "ws10_max", "swvl1", "ssrd_sum", "evap",
         "tp_prev7", "tp_prev30", "tp_prev90", "tp_prev180", "tp_prev365", "dias_sin_lluvia", "t2m_max_prev7", "rh_min_prev7"]
LUGAR = ["mes_num", "lat", "lon"]
print(rm.shape, "| región-meses con área A > 0:", (rm.area_A > 0).mean().round(3), "| con área B > 0:", (rm.area_B > 0).mean().round(3))''')

code('''# ---------- P1: regresion region x mes ----------
def p1(obj):
    d = rm.copy()
    d["y"] = np.log1p(d[obj])
    g = d.groupby("region")
    d["y_prev1"], d["y_prev12"] = g.y.shift(1), g.y.shift(12)
    d["y_12m"] = np.log1p(g[obj].transform(lambda s: s.shift(1).rolling(12).sum()))
    d = d.dropna(subset=["tp_prev12", "y_prev12", "y_12m", "swvl1_prev1"])
    clim = d[d.temporada <= CORTE].groupby(["region", "mes_num"]).y.mean().rename("y_clim")
    d = d.join(clim, on=["region", "mes_num"])
    d["region_nombre"] = d.region
    d = pd.get_dummies(d, columns=["region"], prefix="reg", dtype=float)
    tr, te = d[d.temporada <= CORTE], d[d.temporada > CORTE].copy()
    HIST = ["y_prev1", "y_prev12", "y_12m", "y_clim", "mes_sin", "mes_cos"] + [c for c in d if c.startswith("reg_")]
    filas = []
    for atr, cols in [("solo historial", HIST), ("solo clima", VARS_CLIMA), ("clima + historial", VARS_CLIMA + HIST)]:
        rf = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=4).fit(tr[cols], tr.y)
        p = rf.predict(te[cols])
        filas.append({"atributos": atr, "R2 test": metrics.r2_score(te.y, p), "Spearman": spearmanr(te.y, p).statistic,
                      "RMSE": metrics.root_mean_squared_error(te.y, p)})
        if atr == "clima + historial":
            mejor, cols_m = rf, cols
            te["pred"] = p
    pi = permutation_importance(mejor, te[cols_m], te.y, n_repeats=5, random_state=SEED, n_jobs=4, scoring="neg_root_mean_squared_error")
    imp = pd.Series(pi.importances_mean, index=cols_m)
    return pd.DataFrame(filas).set_index("atributos"), imp.loc[VARS_CLIMA].sort_values(ascending=False), te

# ---------- P2: clustering de anomalias region x mes (comun) y coincidencia con cada tipo de fuego ----------
ANOM = ["t2m_max_mean", "t2m_min_mean", "tp_mes", "rh_min_mean", "ws10_max_mean", "swvl1_mean", "ssrd_mes", "tp_prev6"]
d2 = rm.dropna(subset=ANOM).copy()
base = d2[d2.anio <= 2020].groupby(["region", "mes_num"])[ANOM].agg(["mean", "std"])
llave2 = pd.MultiIndex.from_frame(d2[["region", "mes_num"]])
for v in ANOM:
    d2[f"z_{v}"] = (d2[v].values - base[(v, "mean")].reindex(llave2).values) / base[(v, "std")].reindex(llave2).values
Z = [f"z_{v}" for v in ANOM]
d2 = d2.replace([np.inf, -np.inf], np.nan).dropna(subset=Z)
d2[Z] = d2[Z].clip(-5, 5)
km2 = KMeans(4, n_init=20, random_state=SEED).fit(d2[Z].values)
d2["cluster"] = km2.labels_
DESCR = {"t2m_max_mean": ("días cálidos", "días fríos"), "t2m_min_mean": ("noches cálidas", "noches frías"),
         "tp_mes": ("lluvioso", "sin lluvia"), "rh_min_mean": ("aire húmedo", "aire seco"), "ws10_max_mean": ("ventoso", "calmo"),
         "swvl1_mean": ("suelo húmedo", "suelo seco"), "ssrd_mes": ("despejado", "nublado"), "tp_prev6": ("semestre lluvioso", "semestre seco")}
cent2 = d2.groupby("cluster")[Z].mean().set_axis(ANOM, axis=1)
NOMBRE2 = {c: ", ".join(DESCR[v][0 if r[v] > 0 else 1] for v in r.abs().sort_values(ascending=False).index[:3]) for c, r in cent2.iterrows()}
d2["cluster_nombre"] = d2.cluster.map(NOMBRE2)
dist = np.linalg.norm(d2[Z].values - km2.cluster_centers_[km2.labels_], axis=1)
d2["atipico"] = dist > np.quantile(dist, 0.95)
CALIDO_SECO = cent2.eval("t2m_max_mean - rh_min_mean - swvl1_mean").idxmax()   # cluster mas calido y seco

def p2(col):
    p90 = d2[d2.anio <= 2020].groupby(["region", "mes_num"])[col].quantile(0.9).rename("p90")
    a = d2.join(p90, on=["region", "mes_num"])
    a["anomalo"] = ((a[col] > a.p90) & (a[col] >= 1)).astype(int)
    tasa = a.anomalo.mean()
    lift = a.groupby("cluster_nombre").anomalo.mean() / tasa
    t_at = a.groupby("atipico").anomalo.mean()
    return {"tasa base": tasa, "lift cálido-seco": lift[NOMBRE2[CALIDO_SECO]],
            "lift atípicos": t_at[True] / t_at[False], "p (χ², atípicos)": chi2_contingency(pd.crosstab(a.atipico, a.anomalo))[1]}, lift

# ---------- P3: clasificacion pixel x dia ----------
d5 = pix.dropna(subset=METEO + LUGAR)
tr5, te5 = d5[d5.temporada <= CORTE], d5[d5.temporada > CORTE]

def p3(y):
    filas, modelos = [], {}
    base5 = np.average(te5[y], weights=te5.peso)
    for atr, cols in [("lugar y época", LUGAR), ("solo meteorológicas", METEO), ("todas", METEO + LUGAR)]:
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, random_state=SEED).fit(tr5[cols], tr5[y])
        p = m.predict_proba(te5[cols])[:, 1]
        modelos[atr] = m
        orden = np.argsort(-p)
        acum = np.cumsum(te5.peso.values[orden]) / te5.peso.sum()
        filas.append({"atributos": atr, "positivos train": int(tr5[y].sum()),
                      "ROC-AUC": metrics.roc_auc_score(te5[y], p, sample_weight=te5.peso),
                      "AP / azar": metrics.average_precision_score(te5[y], p, sample_weight=te5.peso) / base5,
                      "% del fuego en el 10 % de mayor riesgo": 100 * te5[y].values[orden][acum <= 0.10].sum() / te5[y].sum()})
    res = pd.DataFrame(filas).set_index("atributos")
    mu = pd.concat([te5[te5[y] == k].sample(min((te5[y] == k).sum(), 30_000), random_state=SEED) for k in (0, 1)])
    pi = permutation_importance(modelos["todas"], mu[METEO + LUGAR], mu[y], sample_weight=mu.peso, scoring="roc_auc",
                                n_repeats=5, random_state=SEED, n_jobs=4)
    imp = pd.Series(pi.importances_mean, index=METEO + LUGAR)
    return res, imp.loc[METEO].sort_values(ascending=False)
print("funciones listas | cluster cálido-seco de P2:", NOMBRE2[CALIDO_SECO])''')

# =========================================================================
TEXTO_PARTE = {"A": """## Respuestas — Parte A (incendios forestales)
- **P1 (superficie quemada mensual): no se logra predecir bien.** R² = 0,12 con clima + historial y 0,15 solo con historial; agregar el clima **no mejora** (ΔR² −0,03). Solo el 5 % de los región-meses tiene superficie forestal: es un evento raro, dominado por unos pocos megaincendios (febrero de 2023 en Biobío: 1.989 km² reales contra ~8 predichos). Las variables meteorológicas con más peso son los **días sin lluvia** y el **viento**, pero no alcanzan para anticipar la magnitud.
- **P2 (meses atípicos): es la respuesta más clara.** Los meses del cluster **cálido, de aire seco y suelo seco** tienen **2,2 veces** más incendios forestales anómalos que la tasa base, más que para las quemas (1,65). Los meses atípicos (lejos de su centroide) **no** coinciden más con incendios forestales (*lift* 0,39, p = 0,25): lo que importa es que el mes sea cálido y seco, no que sea raro en cualquier dirección.
- **P3 (alto riesgo y variable de más peso): resultado inestable.** Con solo 627 ejemplos forestales para entrenar, el modelo con todas las variables generaliza mal (ROC-AUC 0,61). El modelo solo con meteorología rinde igual que el de lugar y época (AP/azar 33,6 vs 32,8). Las variables meteorológicas con más peso sí son las de la hipótesis del hito 1: **T máx de los 7 días previos**, lluvia de los 7 y 180 días previos y T mínima, es decir, calor sostenido y sequía acumulada.
- **Sensibilidad (escala amplia, 4.379 ejemplos):** ahí el clima sí aporta. Solo meteorología rinde 1,34 veces más que solo lugar y época (AP/azar 31 vs 23), y todas las variables llegan a 37. **La conclusión de P3 depende de cómo se definen los eventos**, así que no es robusta.""", "B": """## Respuestas — Parte B (quemas y otros)
Como B contiene el 98 % de los píxel-días con fuego, sus resultados son casi los mismos que los de todo el fuego (notebook principal).
- **P1:** se predice bien. R² = 0,57 con clima + historial; el historial solo ya da 0,53. Son fuegos **habituales** (mismo lugar y época cada año). Variables con más peso: T máx del mes anterior, lluvia de los 3 y 12 meses previos y días sin lluvia.
- **P2:** los meses cálido-secos tienen 1,65 veces más fuego anómalo. Los meses atípicos no coinciden con más fuego (*lift* 1,13, p = 0,64).
- **P3:** el modelo ordena muy bien el riesgo (ROC-AUC 0,95; el 10 % de píxel-días de mayor riesgo concentra el 88 % del fuego), pero **casi todo lo explica el lugar y la época**: solo con meteorología se obtiene la mitad del AP (0,57 veces). Las variables meteorológicas con más peso son la T máx del día, la radiación solar y la lluvia de los 90 días previos."""}
PARTES = [("A", "A: forestal", "area_A", "dias_A", "incendios forestales",
           "# PARTE A — Incendios forestales (quemas y otros filtrados)\nLa variable objetivo es solo el fuego de eventos **grandes** (forestales). Todo lo demás (quemas, focos nocturnos cortos, eventos de 1–2 focos, área sin focos) queda fuera."),
          ("B", "B: quemas y otros", "area_B", "dias_B", "quemas y otros",
           "# PARTE B — Quemas y otros\nLa variable objetivo es todo el fuego que **no** es incendio forestal: quemas diurnas, focos nocturnos cortos, eventos de 1–2 focos y área quemada sin focos.")]
for clave, nombre, area, dias_col, texto_fuego, titulo in PARTES:
    md(titulo)
    md(f"""### {clave}.P1 — ¿Se puede predecir la superficie quemada mensual de una región? ({nombre})
Regresión de `log(1 + km²)` por región-mes con Random Forest. Se comparan tres conjuntos de atributos: **solo historial** (superficie de meses y años anteriores, climatología región-mes, región, mes), **solo clima** (del mes y de meses pasados) y **ambos**.""")
    code(f'''res_p1_{clave}, imp_p1_{clave}, te_p1_{clave} = p1("{area}")
display(res_p1_{clave}.round(3))
print("variables meteorológicas con más peso (permutación):", list(imp_p1_{clave}.head(5).index))
print("mayores subestimaciones en test:")
(te_p1_{clave}.assign(real_km2=np.expm1(te_p1_{clave}.y), pred_km2=np.expm1(te_p1_{clave}.pred), error=te_p1_{clave}.pred - te_p1_{clave}.y)
 .nsmallest(5, "error")[["region_nombre", "mes", "real_km2", "pred_km2", "t2m_max_mean", "rh_min_mean", "tp_prev6"]].round(1))''')
    md(f"""### {clave}.P2 — ¿Los meses climáticamente atípicos coinciden con {texto_fuego}?
El clustering de anomalías climáticas región-mes es el mismo para A y B (K-Means *k* = 4 sobre z-scores respecto a la climatología región × mes calendario). Lo que cambia es el fuego con que se compara: un mes tiene **fuego anómalo** si su número de píxel-días con fuego de este tipo supera el percentil 90 de esa región y mes calendario (y es ≥ 1). Se mide el *lift*: cuántas veces más frecuente es el fuego anómalo en el cluster cálido-seco y en los meses atípicos (lejos de su centroide, p95) que en el resto.""")
    code(f'''res_p2_{clave}, lift_{clave} = p2("{dias_col}")
print({{k: round(float(v), 3) for k, v in res_p2_{clave}.items()}})
lift_{clave}.round(2).sort_values()''')
    md(f"""### {clave}.P3 — ¿Se pueden clasificar situaciones de alto riesgo? ¿Qué variable meteorológica pesa más? ({nombre})
Clasificación píxel × día (HistGB, métricas ponderadas por `peso` para representar a todo Chile). Para medir el aporte del clima se entrena con tres conjuntos de atributos: **lugar y época** (lat, lon, mes), **solo meteorológicas** y **todas**.""")
    code(f'''res_p3_{clave}, imp_p3_{clave} = p3("{clave}")
display(res_p3_{clave}.round(3))
print("AP(solo meteorológicas) / AP(lugar y época):", round(res_p3_{clave}.loc["solo meteorológicas", "AP / azar"] / res_p3_{clave}.loc["lugar y época", "AP / azar"], 2))
print("variables meteorológicas con más peso (permutación):", list(imp_p3_{clave}.head(6).index))''')
    md(TEXTO_PARTE[clave])

# =========================================================================
md("""# PARTE C — Comparación de los modelos
Como referencia se agrega **todo el fuego junto** (lo que hace el notebook principal), y como **sensibilidad** la etiqueta forestal con la otra escala de eventos (más o menos fusión).""")

code('''res_p1_T, imp_p1_T, _ = p1("area_total")
res_p2_T, _ = p2("dias_total")
res_p3_T, imp_p3_T = p3("fuego")
res_p3_alt, imp_p3_alt = p3("A_alt")

def fila(nombre, r1, i1, r2, r3, i3):
    return {"fuego": nombre,
            "P1 R² (clima + historial)": r1.loc["clima + historial", "R2 test"],
            "P1 R² solo historial": r1.loc["solo historial", "R2 test"],
            "P1 R² solo clima": r1.loc["solo clima", "R2 test"],
            "P1 aporte del clima (ΔR² sobre historial)": r1.loc["clima + historial", "R2 test"] - r1.loc["solo historial", "R2 test"],
            "P2 lift cálido-seco": r2["lift cálido-seco"], "P2 lift atípicos": r2["lift atípicos"], "P2 p atípicos": r2["p (χ², atípicos)"],
            "P3 ROC-AUC (todas)": r3.loc["todas", "ROC-AUC"], "P3 AP/azar (todas)": r3.loc["todas", "AP / azar"],
            "P3 AP meteo / AP lugar": r3.loc["solo meteorológicas", "AP / azar"] / r3.loc["lugar y época", "AP / azar"],
            "P3 % fuego en 10 % de mayor riesgo": r3.loc["todas", "% del fuego en el 10 % de mayor riesgo"],
            "P1 top meteo": ", ".join(i1.index[:3]), "P3 top meteo": ", ".join(i3.index[:3])}

comp = pd.DataFrame([fila("A: forestal", res_p1_A, imp_p1_A, res_p2_A, res_p3_A, imp_p3_A),
                     fila("B: quemas y otros", res_p1_B, imp_p1_B, res_p2_B, res_p3_B, imp_p3_B),
                     fila("todo el fuego", res_p1_T, imp_p1_T, res_p2_T, res_p3_T, imp_p3_T)]).set_index("fuego")
sens = pd.DataFrame({f"A con escala {ESC} (principal)": res_p3_A["AP / azar"], f"A con escala {ESC_ALT} (sensibilidad)": res_p3_alt["AP / azar"]})
display(comp.T)
print("P3, AP/azar de la etiqueta forestal según la escala de eventos:")
display(sens.round(1))''')

code('''fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
orden = ["A: forestal", "B: quemas y otros", "todo el fuego"]
colores = [COL[o] for o in orden]
r2 = pd.DataFrame({o: r.loc[["solo historial", "solo clima", "clima + historial"], "R2 test"]
                   for o, r in zip(orden, [res_p1_A, res_p1_B, res_p1_T])})
r2.T.plot.bar(ax=ax[0], rot=0, color=["#c9c8c3", PAL[0], "#0b0b0b"])
ax[0].set(title="P1: R² en test (2019–2026)", ylabel="R²"); ax[0].legend(fontsize=8)
comp.loc[orden, "P2 lift cálido-seco"].plot.bar(ax=ax[1], rot=0, color=colores)
ax[1].axhline(1, color="gray", lw=1); ax[1].set(title="P2: fuego anómalo en meses cálido-secos\\n(veces la tasa base)", xlabel="")
comp.loc[orden, "P3 AP meteo / AP lugar"].plot.bar(ax=ax[2], rot=0, color=colores)
ax[2].axhline(1, color="gray", lw=1)
ax[2].set(title="P3: ¿el clima solo predice mejor que el lugar?\\n(AP solo meteo / AP lugar y época; > 1 = sí)", xlabel="")
plt.tight_layout()''')

md("""## Conclusiones (comparación A vs B)
**Lo que se sostiene:**
- **Los incendios forestales dependen más del clima que las quemas.** Se ve en P2: los meses cálidos y secos concentran 2,2 veces más incendios forestales anómalos, contra 1,65 en quemas y otros. Y en P3, las variables meteorológicas que más pesan para el fuego forestal son el calor de los días previos y la sequía acumulada, como planteaba la hipótesis del hito 1.
- **Las quemas y el fuego pequeño son predecibles por lugar y época.** Por eso, con todo el fuego mezclado (notebook principal), los modelos parecen buenos (R² 0,54, ROC-AUC 0,95) pero el clima aparece como secundario.

**Lo que no se sostiene o queda abierto:**
- **No podemos afirmar que el clima solo prediga mejor los incendios forestales que el lugar.** Con la etiqueta limpia (escala estricta) el resultado es un empate (1,03 veces), y con la escala amplia el clima gana (1,34 veces). La versión anterior de este notebook reportaba 1,9 veces, pero esa etiqueta usaba la humedad y era circular.
- **La superficie forestal mensual no se puede predecir con estos datos** (R² 0,12): los megaincendios son pocos y su tamaño depende de la ignición y del combate, que no están en los datos.
- **La fusión de incendios no se pudo resolver:** a 1 km y 1 día no se distingue un incendio fragmentado de varios fusionados.

**Para el hito 3:**
- seguir los incendios día a día desde su ignición, o usar el Global Fire Atlas, para resolver fusiones y tener más ejemplos forestales;
- un modelo en dos etapas (ignición vs crecimiento), que aprovecha los fuegos pequeños como casos de "no creció";
- validar la etiqueta forestal con los incendios de magnitud de CONAF.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "incendios_forestales.ipynb"
nbf.write(nb, out)
print("escrito", out)
