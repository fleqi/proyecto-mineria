"""Genera hito2/notebooks/clustering_exploratorio.ipynb (clustering de píxeles y de días con fuego, desde pixel_dia)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md('<a href="https://colab.research.google.com/github/fleqi/proyecto-mineria/blob/main/hito2/notebooks/clustering_exploratorio.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>')

md("""# Hito 2 — Clustering exploratorio (píxel × día)
Este notebook es independiente del principal (`era5_firms.ipynb`): solo lee las tablas `pixel_dia_*.csv` y se corre en ~2 minutos. Explora con aprendizaje no supervisado dos preguntas que complementan la P2:

1. **¿Qué zonas de Chile se comportan igual frente al fuego?** Agrupamos los ~7.400 píxeles de 0.1° según su clima típico y su régimen de fuego.
2. **¿En qué condiciones climáticas ocurre el fuego?** Agrupamos los ~75 mil píxel-días con fuego según sus anomalías climáticas.

**Criterio para confiar en un clustering.** Una silueta alta no basta. Exigimos además que algoritmos distintos (K-Means, mezcla gaussiana GMM y aglomerativo Ward) lleguen a casi la misma partición, medido con el índice de Rand ajustado (ARI). Si no coinciden, los "grupos" son cortes arbitrarios de una nube continua.""")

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
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn import metrics

warnings.filterwarnings("ignore")
SEED = 0
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=PAL)
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
REGIONES = ["I", "II", "III", "IV", "V", "RM", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
NOM_MES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]''')

code('''tabla = pd.concat([pd.read_csv(f, parse_dates=["fecha"]) for f in sorted(H2.glob("pixel_dia_*.csv"))], ignore_index=True)
pix = (tabla[tabla.region != "CHILE"]
       .astype({"pixel": int, "focos": int, "anio": int, "mes_num": int, "temporada": int})
       .reset_index(drop=True))
del tabla
pix["fuego"] = ((pix.focos > 0) | (pix.area_quemada_km2 > 0)).astype(int)
ANIOS = pix.fecha.dt.year.nunique() - 0.5   # 2001-01 a 2026-06
print(f"{len(pix):,} píxel-días ({pix.fuego.sum():,} con fuego), {pix.pixel.nunique():,} píxeles, {ANIOS} años")''')

def validar_code():
    return '''def validar(X, ks, n_ward=6000):
    """Silueta de K-Means y acuerdo (ARI) de K-Means con GMM y con Ward para cada k."""
    idx = np.random.default_rng(SEED).choice(len(X), min(len(X), n_ward), replace=False)
    filas = []
    for k in ks:
        l_km = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
        l_gm = GaussianMixture(k, n_init=3, random_state=SEED).fit(X).predict(X)
        l_wd = AgglomerativeClustering(k, linkage="ward").fit_predict(X[idx])
        filas.append({"k": k, "silueta": metrics.silhouette_score(X, l_km, sample_size=min(len(X), 8000), random_state=SEED),
                      "ARI K-Means vs GMM": metrics.adjusted_rand_score(l_km, l_gm),
                      "ARI K-Means vs Ward": metrics.adjusted_rand_score(l_km[idx], l_wd)})
    return pd.DataFrame(filas).set_index("k")'''

code(validar_code())

# =========================================================================
md("""## 1. Tipos de píxel: ¿qué zonas se comportan igual frente al fuego?
Para cada píxel resumimos los ~25 años en un perfil. Las medias de clima se ponderan por `peso`, y los totales de fuego se suman sin pesos, porque todos los píxel-días con fuego están en la tabla.

| Grupo | Variable | Qué mide |
|---|---|---|
| Clima típico | `t2m_max` | T máx media (°C) |
| | `rh_min` | humedad relativa mínima media (%) |
| | `log_tp_anual` | log de la lluvia anual (mm) |
| | `swvl1` | humedad de suelo media |
| Fuego | `log_dias_fuego` | log(1 + días con fuego por año) |
| | `log_area_anual` | log(1 + km² quemados por año) |
| | `frac_verano` | fracción de los días con fuego que caen en dic–feb (vs. el resto del año) |

`frac_verano` distingue el fuego de verano (incendios forestales) del de otoño (quemas agrícolas). En los píxeles sin fuego no está definida; la fijamos en 0,5 (neutral).""")

code('''def media_pond(d, cols):
    w = d.peso.values[:, None]
    X = d[cols].values
    return pd.DataFrame(np.nansum(X * w, 0) / np.nansum(~np.isnan(X) * w, 0), index=cols)

CLIMA = ["t2m_max", "rh_min", "tp_sum", "swvl1"]
clima_px = pix.groupby("pixel").apply(lambda g: media_pond(g, CLIMA)[0], include_groups=False)
fu = pix[pix.fuego == 1]
fuego_px = pd.DataFrame({
    "dias_fuego_anio": fu.groupby("pixel").size() / ANIOS,
    "area_anual": fu.groupby("pixel").area_quemada_km2.sum() / ANIOS,
    "frac_verano": fu.groupby("pixel").mes_num.apply(lambda m: m.isin([12, 1, 2]).mean()),
})
perfil = clima_px.join(fuego_px).join(pix.groupby("pixel")[["lat", "lon", "region"]].first())
perfil[["dias_fuego_anio", "area_anual"]] = perfil[["dias_fuego_anio", "area_anual"]].fillna(0)
perfil["frac_verano"] = perfil.frac_verano.fillna(0.5)
perfil["log_tp_anual"] = np.log1p(perfil.tp_sum * 365.25)
perfil["log_dias_fuego"] = np.log1p(perfil.dias_fuego_anio)
perfil["log_area_anual"] = np.log1p(perfil.area_anual)
ATR_PX = ["t2m_max", "rh_min", "log_tp_anual", "swvl1", "log_dias_fuego", "log_area_anual", "frac_verano"]
print(perfil.shape, "| píxeles sin ningún día con fuego:", (perfil.dias_fuego_anio == 0).sum())
perfil[ATR_PX].describe().T.round(2)''')

code('''Xp = StandardScaler().fit_transform(perfil[ATR_PX])
val_px = validar(Xp, range(3, 9))
display(val_px.round(2).style.background_gradient(cmap="Blues", vmin=0, vmax=1))''')

md("""La silueta es ~0,43–0,46 para todos los *k*, mucho más alta que en los clusterings de anomalías, y los tres algoritmos coinciden bastante. Elegimos ***k* = 6**: tiene el mayor acuerdo con Ward (ARI 0,86) y un acuerdo aceptable con GMM (0,64). Con *k* = 4 se juntan el desierto cálido y el altiplano, y se pierde la separación entre el núcleo de incendios y el fuego frecuente. Con *k* = 7–8 el acuerdo es parecido, pero los tipos adicionales son subdivisiones difíciles de interpretar.""")

code('''KP = 6
km_p = KMeans(KP, n_init=20, random_state=SEED).fit(Xp)
perfil["tipo"] = km_p.labels_
res_p = perfil.groupby("tipo").agg(
    pixeles=("lat", "size"), lat_media=("lat", "mean"), t2m_max=("t2m_max", "mean"), rh_min=("rh_min", "mean"),
    lluvia_anual_mm=("tp_sum", lambda s: s.mean() * 365.25), swvl1=("swvl1", "mean"),
    dias_fuego_anio=("dias_fuego_anio", "mean"), km2_quemados_anio=("area_anual", "mean"), frac_verano=("frac_verano", "mean"))
res_p["% área quemada de Chile"] = 100 * perfil.groupby("tipo").area_anual.sum() / perfil.area_anual.sum()
res_p = res_p.sort_values("lat_media", ascending=False)
display(res_p.round(2))''')

md("""Cada tipo se nombra a partir de su perfil: los tres con más días de fuego por año, por orden de frecuencia, y los otros tres por su clima (temperatura y lluvia).""")

code('''# nombres por reglas sobre el perfil (no por el numero de etiqueta, que es arbitrario)
por_fuego = res_p.dias_fuego_anio.sort_values(ascending=False).index

def nombrar_px(t):
    r = res_p.loc[t]
    if t == por_fuego[0]: return "Núcleo de incendios"
    if t == por_fuego[1]: return "Fuego frecuente"
    if t == por_fuego[2]: return "Fuego esporádico, fuera del verano"
    if r.t2m_max > 18: return "Desierto cálido"
    if r.lluvia_anual_mm < 1000: return "Altiplano, cordillera y estepa (frío y seco)"
    return "Sur frío y lluvioso"

NOMBRE_PX = {t: nombrar_px(t) for t in res_p.index}
print(NOMBRE_PX)
perfil["tipo_nombre"] = perfil.tipo.map(NOMBRE_PX)
ORDEN_PX = [NOMBRE_PX[t] for t in res_p.index]
COL_PX = dict(zip(ORDEN_PX, PAL))
fig, ax = plt.subplots(1, 3, figsize=(17, 9), gridspec_kw={"width_ratios": [1, 1, 1.5]})
for n in ORDEN_PX:
    s = perfil[perfil.tipo_nombre == n]
    ax[0].scatter(s.lon, s.lat, s=3, marker="s", color=COL_PX[n], label=n)
ax[0].set(title="Tipos de píxel", xlabel="lon", ylabel="lat", xlim=(-76, -66)); ax[0].set_aspect(1.25)
ax[0].legend(markerscale=4, fontsize=7, loc="lower left")
sc = ax[1].scatter(perfil.lon, perfil.lat, s=3, marker="s", c=perfil.log_area_anual, cmap="inferno_r")
ax[1].set(title="log(1 + km² quemados/año)", xlabel="lon", xlim=(-76, -66)); ax[1].set_aspect(1.25)
plt.colorbar(sc, ax=ax[1], shrink=0.5)
cent = perfil.groupby("tipo_nombre")[ATR_PX].mean().reindex(ORDEN_PX)
cent_z = (cent - perfil[ATR_PX].mean()) / perfil[ATR_PX].std()
sns.heatmap(cent_z, ax=ax[2], cmap="RdBu_r", center=0, vmin=-2, vmax=2, annot=cent.round(2), fmt="", annot_kws={"size": 8},
            cbar_kws={"label": "z (color)"})
ax[2].set(title="Perfil de cada tipo (número = media, color = z)", ylabel="")
plt.tight_layout()''')

code('''# composicion por region y estacionalidad del fuego de cada tipo
fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
comp = pd.crosstab(perfil.region, perfil.tipo_nombre, normalize="index").reindex(index=REGIONES, columns=ORDEN_PX)
comp.plot.bar(stacked=True, ax=ax[0], color=[COL_PX[n] for n in ORDEN_PX], width=0.85, rot=0, legend=False)
ax[0].set(title="Composición de cada región por tipo de píxel", ylabel="fracción de píxeles", xlabel="")
fu_t = fu.merge(perfil[["tipo_nombre"]], left_on="pixel", right_index=True)
est = pd.crosstab(fu_t.mes_num, fu_t.tipo_nombre).reindex(columns=ORDEN_PX)
(est / est.sum()).plot(ax=ax[1], color=[COL_PX[n] for n in ORDEN_PX], marker="o", ms=3)
ax[1].set(title="Estacionalidad del fuego en cada tipo (días con fuego por mes / total del tipo)", xlabel="", ylabel="fracción")
ax[1].set_xticks(range(1, 13), NOM_MES); ax[1].legend(fontsize=7)
plt.tight_layout()''')

md("""**Resultado.** Los tipos de píxel forman un mapa coherente, y esta vez son grupos reales (los tres algoritmos los reproducen):
- **Dos de cada tres píxeles de Chile (65 %) no tuvieron ningún día con fuego en 25 años**, y casi todos caen en tres tipos: el **desierto cálido** del norte (T máx ~23 °C, ~50 mm de lluvia al año), el **altiplano, la cordillera y la estepa**, fríos y secos, y el **sur frío y lluvioso** (~3.000 mm al año). Uno porque no hay vegetación y los otros porque la vegetación casi nunca está seca.
- **El fuego se concentra en una franja muy angosta.** El **núcleo de incendios** tiene solo 233 píxeles (3 % del país), entre la VI y la IX región, con ~5 días con fuego y ~3,4 km² quemados por píxel al año. Ahí está el **69 % de toda la superficie quemada** de Chile. El tipo **fuego frecuente**, que lo rodea (713 píxeles, ~2 días con fuego al año), suma otro 24 %.
- **El clima del núcleo es intermedio.** T máx ~18 °C, humedad mínima ~54 % y ~1.100 mm de lluvia al año: ni árido ni muy húmedo. Es el clima mediterráneo con plantaciones forestales y agricultura, donde coinciden vegetación abundante y veranos secos. Es la misma conclusión de los regímenes región-mes del notebook principal, ahora a 10 km de resolución.
- **Ojo con la estación.** Aunque la superficie quemada del núcleo es sobre todo de verano, sus *días con fuego* llegan al máximo en **marzo–abril**: el núcleo incluye la Araucanía y el Biobío, donde a los incendios de verano se suman muchas quemas de otoño (más días con fuego, pero de poca área cada uno).
- **Fuego esporádico, fuera del verano** (950 píxeles, repartidos entre la IV y la X región): fuego raro (~0,3 días al año), casi nunca en dic–feb y con máximo en mar–may. Es consistente con quemas agrícolas o de desechos ocasionales más que con incendios forestales.""")

# =========================================================================
md("""## 2. Tipos de día con fuego: ¿en qué condiciones climáticas ocurre?
Ahora la unidad es cada **píxel-día con fuego** (~75 mil, todos con peso 1). Las variables son **anomalías** (z-score respecto a la climatología de ese píxel y ese mes calendario, 2001–2020), calculadas en el preprocesamiento. Así un "día cálido" significa cálido *para ese lugar y esa época*, y los grupos no reproducen el norte vs el sur ni el verano vs el invierno.

| Variable | Qué mide |
|---|---|
| `z_t2m_max` | temperatura máxima del día |
| `z_rh_min` | humedad relativa mínima del día |
| `z_ws10_max` | ráfaga máxima de viento del día |
| `z_swvl1` | humedad de suelo |
| `z_tp_prev30` | lluvia de los 30 días previos |
| `z_tp_prev180` | lluvia de los 180 días previos |

La severidad (área quemada, focos) **no** entra al clustering; se usa después para describir los grupos.""")

code('''Z = ["z_t2m_max", "z_rh_min", "z_ws10_max", "z_swvl1", "z_tp_prev30", "z_tp_prev180"]
dias = pix[pix.fuego == 1].dropna(subset=Z).copy()
Xd = dias[Z].values
print(f"{len(dias):,} píxel-días con fuego")
fig, ax = plt.subplots(1, 2, figsize=(14, 3.5))
dias[Z].plot.box(ax=ax[0], showfliers=False); ax[0].axhline(0, color="gray", lw=1)
ax[0].set(title="Anomalías en los días con fuego (0 = lo normal)"); ax[0].tick_params(axis="x", rotation=20)
sin = pix[pix.fuego == 0].dropna(subset=Z)
(dias[Z].mean() - pd.Series(np.average(sin[Z], axis=0, weights=sin.peso), index=Z)).plot.bar(ax=ax[1], color=PAL[1], rot=20)
ax[1].set(title="Diferencia de la anomalía media: días con fuego − días sin fuego")
plt.tight_layout()''')

code('''val_d = validar(Xd, range(2, 8))
display(val_d.round(2).style.background_gradient(cmap="Blues", vmin=0, vmax=1))''')

md("""**Aquí no hay grupos reales.** La silueta es baja (≤ 0,23) y K-Means, GMM y Ward no coinciden (ARI ≤ 0,5) para ningún *k*. Los días con fuego forman una **nube continua** de condiciones climáticas. Igual usamos K-Means con *k* = 4 como una partición **descriptiva** (zonas de la nube) para resumir esa nube, sin afirmar que haya cuatro "tipos" naturales de día con fuego.""")

code('''KD = 4
km_d = KMeans(KD, n_init=20, random_state=SEED).fit(Xd)
dias["tipo"] = km_d.labels_
DESCR = {"z_t2m_max": ("caluroso", "frío"), "z_rh_min": ("aire húmedo", "aire seco"), "z_ws10_max": ("ventoso", "calmo"),
         "z_swvl1": ("suelo húmedo", "suelo seco"), "z_tp_prev30": ("mes lluvioso", "mes seco"), "z_tp_prev180": ("semestre lluvioso", "semestre seco")}
cent_d = dias.groupby("tipo")[Z].mean()

def nombrar(row):
    top = row.abs().sort_values(ascending=False)
    top = top[top > 0.4].index[:3]
    return ", ".join(DESCR[v][0 if row[v] > 0 else 1] for v in top) if len(top) else "condiciones normales"

NOMBRE_D = {t: f"D{t}: {nombrar(r)}" for t, r in cent_d.iterrows()}
dias["tipo_nombre"] = dias.tipo.map(NOMBRE_D)
res_d = dias.groupby("tipo_nombre").agg(
    n=("fuego", "size"), area_media_km2=("area_quemada_km2", "mean"), focos_medios=("focos", "mean"),
    pct_con_area=("area_quemada_km2", lambda s: 100 * (s > 0).mean()),
    pct_verano=("mes_num", lambda m: 100 * m.isin([12, 1, 2]).mean()), pct_otono=("mes_num", lambda m: 100 * m.isin([3, 4, 5]).mean()),
    lat_media=("lat", "mean"))
res_d["% del área quemada"] = 100 * dias.groupby("tipo_nombre").area_quemada_km2.sum() / dias.area_quemada_km2.sum()
fig, ax = plt.subplots(figsize=(8, 0.6 * KD + 1.5))
sns.heatmap(cent_d.set_axis(list(NOMBRE_D.values())), cmap="RdBu_r", center=0, vmin=-1.5, vmax=1.5, annot=True, fmt=".2f", ax=ax)
ax.set_title("Centroides: anomalía media de cada tipo de día con fuego"); plt.tight_layout()
display(res_d.round(2))''')

code('''fig, ax = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
orden_d = list(NOMBRE_D.values())
pd.crosstab(dias.mes_num, dias.tipo_nombre, normalize="index").reindex(columns=orden_d).plot.bar(
    stacked=True, ax=ax[0], width=0.85, rot=0, color=PAL[:KD])
ax[0].set(title="Tipo de día con fuego, por mes", xlabel="", ylabel="fracción"); ax[0].set_xticklabels(NOM_MES)
ax[0].legend(fontsize=7, loc="lower left")
sns.boxplot(data=dias[dias.area_quemada_km2 > 0], x="tipo_nombre", y="area_quemada_km2", order=orden_d, palette=PAL[:KD],
            showfliers=False, ax=ax[1], log_scale=True)
ax[1].set(title="Área quemada en los días con área > 0", xlabel="", ylabel="km² (log)"); ax[1].tick_params(axis="x", labelsize=0)
grandes = dias[dias.area_quemada_km2 >= dias.area_quemada_km2.quantile(0.99)]
(grandes.tipo_nombre.value_counts(normalize=True).reindex(orden_d) /
 dias.tipo_nombre.value_counts(normalize=True).reindex(orden_d)).plot.bar(ax=ax[2], color=PAL[:KD], rot=0)
ax[2].axhline(1, color="gray", lw=1); ax[2].set_xticklabels([n.split(":")[0] for n in orden_d])
ax[2].set(title="Sobrerrepresentación en el 1 % de píxel-días\\ncon más área quemada (1 = igual que el total)")
plt.tight_layout()''')

md("""**Resultado.**
- **Los días con fuego son, en promedio, anómalos en la dirección esperada.** Comparados con los días sin fuego (anomalía media ~0), son más calurosos (+0,43 desviaciones estándar en T máx), con aire más seco (−0,41 en humedad mínima), suelo más seco (−0,32) y un semestre previo más seco (−0,25). El viento no se diferencia (~0).
- **Las zonas de la nube se distinguen por su severidad, aunque no sean grupos separados:**
  - **Caluroso, aire seco, semestre seco** (D3): las tres condiciones a la vez. Es el 30 % de los días con fuego, pero el **46 % del área quemada**, y está **2,1 veces sobrerrepresentado** en el 1 % de píxel-días con más área quemada. Es la condición de los grandes incendios.
  - **Mes lluvioso, suelo húmedo** (D1): el 15 % de los días con fuego, el 73 % en otoño y con poca área por día. El fuego ocurre aunque el clima no acompaña, lo que apunta a **quemas agrícolas** y no a incendios forestales.
  - Las otras dos zonas son intermedias: días calurosos con un semestre previo lluvioso (D0), y días normales con un semestre algo seco (D2).""")

md("""## 3. Conclusiones
- **El espacio sí tiene grupos; el clima del día no.** Los píxeles se agrupan en tipos estables (silueta ~0,43, los tres algoritmos coinciden), mientras que las condiciones climáticas de los días con fuego son un continuo, igual que las anomalías región-mes de la P2.
- **El fuego necesita vegetación y sequedad a la vez.** Por eso se concentra en un 3 % del territorio (centro-sur mediterráneo), que reúne el 69 % de la superficie quemada.
- **Lo que hace grande un incendio es la combinación calor + aire seco + sequía previa.** Esos días son el 30 % de los días con fuego, pero el 46 % del área quemada.
- **Hay fuego que no depende del clima** (días lluviosos y de suelo húmedo, píxeles con fuego solo fuera del verano). Esto es consistente con las quemas agrícolas que el notebook principal identifica en la sección 6, y es la parte del fuego que ningún modelo meteorológico puede anticipar.
- **Para el hito 3:** usar el tipo de píxel como atributo o para estratificar los modelos de P1 y P3, y separar las quemas agrícolas de la variable objetivo.""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "clustering_exploratorio.ipynb"
nbf.write(nb, out)
print("escrito", out)
