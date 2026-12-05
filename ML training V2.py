import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.linear_model import (ElasticNet, ElasticNetCV, LinearRegression, LogisticRegression,
                                  LogisticRegressionCV)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

# [2.7] Antes: warnings.filterwarnings("ignore") ocultaba los ConvergenceWarning de saga.
# Ahora solo se silencian los FutureWarning (avisos de deprecación de scikit-learn); los de convergencia se cuentan en run().
warnings.filterwarnings("ignore", category=FutureWarning)

# =====================================================================
# CONFIGURACIÓN  (rutas por línea de comandos o variable de entorno)
# =====================================================================
DATA_FILENAME = "ACEs_Novemeber_SDH_actualizado.xlsx"
# Ruta por defecto (actualización de noviembre). Se puede cambiar con --data=RUTA.xlsx o la variable de entorno ACES_DATA.
DEFAULT_DATA_PATH = r"D:\brainlat\Datos CP\Actualización Noviembre\ACEs_Novemeber_SDH_actualizado.xlsx"


def _arg(prefix, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith(prefix + "=")), default)


VARIANT = "sin_fp" if "sin_fp" in sys.argv else "all"
WITH_DX = "--sin_dx" not in sys.argv       # diagnóstico AD como covariable por defecto
DIAGNOSES_TO_KEEP = ["CN", "AD"]          # FTD siempre excluido
NBOOT, SEED = 200, 2026
L1 = [0.2, 0.5, 0.8, 0.95]
SELECTION_THRESHOLD = 0.8
# [2.1] Covariables no penalizadas en la logística (M2): scikit-learn no permite excluir columnas de la penalización,
# así que las covariables se multiplican por COV_SCALE antes de ajustar y su coeficiente se vuelve a multiplicar por
# COV_SCALE. Probado con datos simulados contra un ajuste exacto (statsmodels, penalización 0 en covariables):
# con 1000 saga no converge y anula efectos reales; 30 con tol=1e-6 reproduce el ajuste exacto (dif. < 0.005) y es rápido.
COV_SCALE = 30
CLF_TOL, CLF_MAXITER = 1e-6, 20000
# [2.5] Lectura de cada modelo: "predicción" solo para el dolor; amenaza/privación son asociaciones ajustadas
LECTURA = {"M1_severidad_con_dolor": "predicción", "M2_CP1_si_no": "predicción",
           "M3_amenaza": "asociación ajustada", "M4_privacion": "asociación ajustada"}
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                          # p. ej. ejecución línea a línea en una consola
    _HERE = os.getcwd()
# Ruta del Excel, en este orden: --data=RUTA.xlsx  >  variable de entorno ACES_DATA  >  DEFAULT_DATA_PATH
#   >  DATA_FILENAME junto a este script (si la ruta por defecto no existe en este computador)
DATA_PATH = (_arg("--data") or os.environ.get("ACES_DATA")
             or (DEFAULT_DATA_PATH if os.path.exists(DEFAULT_DATA_PATH) else os.path.join(_HERE, DATA_FILENAME)))
OUT =os.path.join(_arg("--out", _HERE), f"resultados_enet_{VARIANT}" + ("" if WITH_DX else "_sin_dx"))

# ---------------- ítems de adversidad infantil (nombres en la hoja "Variables binarizadas") ----------------
ASSET = ["msoc_elec_0", "msoc_wat_0", "msoc_runn_0", "msoc_bath_0", "msoc_line_0", "msoc_ref_0", "msoc_wash_0",
         "msoc_tv_0", "msoc_rad_0", "msoc_comp_0", "msoc_inter_0", "msoc_smrt_0", "msoc_sound_0", "msoc_car_0",
         "msoc_bedr_0", "msoc_ob1_0", "msoc_ob2_0", "msoc_ob3_0", "msoc_ob4_0", "msoc_ob5_0"]
BASIC = ["msoc_fin_0", "msoc_prov_period___1", "msoc_prov_period___2", "msoc_eat_0", "msoc_bal_0", "msoc_bas_0",
         "msoc_care_0"]
PHYS = ["msoc_hit_period___1", "msoc_hit_period___2", "msoc_att_period___1", "msoc_att_period___2",
        "msoc_prop_period___1", "msoc_prop_period___2"]
PSYCH = ["msoc_humi_period___1", "msoc_humi_period___2", "msoc_forb_period___1", "msoc_forb_period___2",
         "msoc_mon_period___1", "msoc_mon_period___2", "msoc_deman_period___1", "msoc_deman_period___2"]
EXPOSURES = {"threat": PHYS + PSYCH,              # amenaza = violencia física + psicológica
             "deprivation": ASSET + BASIC}        # privación = carencia material + de cuidados

# ---------------- dolor ----------------
# Nº de regiones dolorosas = suma de 5 grupos anatómicos con al menos una región marcada
PAIN_REGION_GROUPS = {
    "axial": ["CP_Neck_1", "CP_UpperBack_1", "CP_LowerBack_1", "CP_Chest_1", "CP_Abdomen_1"],
    "upper": ["CP_Shoulders_1", "CP_Arms_1", "CP_Elbows_1", "CP_wrists_1", "CP_Hands_1"],
    "lower": ["CP_Legs_1", "CP_Knees_1", "CP_Ankles_1", "CP_Feet_1"],
    "head": ["CP_Head_1", "CP_Face_1"],
    "other": ["CP_Other_1"]}
CP_FREQUENCY_ORDER = {2: 1, 3: 2, 4: 3, 1: 4}     # recodificación de CP_Frequency a orden creciente

# ---------------- tests: columna -> (signo, transformación) ----------------
# signo -1: puntaje alto = mejor desempeño, se invierte para que alto = peor en todos los tests
TESTS = {
    "mmse_total": (-1, None),
    "cog_mint_total": (-1, None),
    "cog_digits_forward_total": (-1, None),
    "cog_digits_backward_total": (-1, None),
    "minisea_em_total": (-1, None),
    "minisea_fp_total": (-1, None),
    "udsfaq_total": (+1, "log1p"),
    "uls_total": (+1, None),
    "gad_total": (+1, "log1p"),
    "gds_total": (+1, "log1p"),
    "npi_total": (+1, "log1p"),
}


def zs(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and sd > 0 else s * np.nan


def title(t):
    print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)


# =====================================================================
# 1. CARGA Y LIMPIEZA
# =====================================================================
def load():
    """Lee todo de ACEs_julio_final.xlsx:
       - hoja "Variables binarizadas" (encabezado en la fila 2): demografía, dolor, tests e ítems ya binarizados
       - hoja "data raw": solo udsfaq_total, que no está en la hoja binarizada (se une por ID)."""
    f = DATA_PATH
    if not os.path.exists(f):
        raise FileNotFoundError(
            f"No existe el archivo: {f}\n"
            f"Indique la ruta con --data=RUTA.xlsx, con la variable de entorno ACES_DATA, "
            f"o coloque {DATA_FILENAME} junto a este script.")
    hojas = pd.ExcelFile(f).sheet_names
    for h in ("Variables binarizadas", "data raw"):
        if h not in hojas:
            raise ValueError(f"El archivo no tiene la hoja '{h}'. Hojas disponibles: {hojas}")

    u = pd.read_excel(f, sheet_name="Variables binarizadas", header=1)
    u.columns = u.columns.astype(str).str.strip().str.replace(r"\s+", "_", regex=True)
    u = u.replace(-99, np.nan)

    raw = pd.read_excel(f, sheet_name="data raw")
    raw.columns = raw.columns.astype(str).str.strip()
    extra = [c for c in TESTS if c not in u.columns and c in raw.columns]      # hoy: udsfaq_total
    if extra:
        u = u.merge(raw[["ID"] + extra].replace(-99, np.nan), on="ID", how="left")
    falt = [c for c in TESTS if c not in u.columns]
    if falt:
        raise ValueError(f"Tests no encontrados en ninguna hoja: {falt}")

    # Auditoría de columnas: imprescindibles (error si faltan) vs. ítems (aviso; se promedian los que existan)
    required = ["ID", "CP_1", "clinical_diagnosis", "CP_Intensity", "CP_Frequency",
                "demo_age", "demo_sex", "cog_ed", "demo_smoke", "demo_smoke_cpd", "demo_smoke_years"]
    falt_req = [c for c in required if c not in u.columns]
    if falt_req:
        raise ValueError(f"Columnas imprescindibles no encontradas en 'Variables binarizadas': {falt_req}")
    title("AUDITORÍA DE COLUMNAS")
    groups = {**{f"exposición {k}": v for k, v in EXPOSURES.items()},
              **{f"dolor región {k}": v for k, v in PAIN_REGION_GROUPS.items()}}
    for name, cols in groups.items():
        miss = [c for c in cols if c not in u.columns]
        print(f"  {name:<24} {len(cols) - len(miss):>2}/{len(cols)} encontradas"
              + (f"  | FALTAN: {miss}" if miss else ""))

    # Tests a numérico: textos como '2,900,925' (placeholder imputado guardado como texto) -> NaN
    for t in TESTS:
        txt = u[t].notna() & pd.to_numeric(u[t], errors="coerce").isna()
        if txt.any():
            print(f"  {t}: {int(txt.sum())} valores de texto -> NaN ({u.loc[txt, t].unique()[:3].tolist()})")
        u[t] = pd.to_numeric(u[t], errors="coerce")

    u = u.dropna(subset=["CP_1"]).copy()
    n_ftd = int((u["clinical_diagnosis"] == "FTD").sum())
    u = u[u["clinical_diagnosis"].isin(DIAGNOSES_TO_KEEP)].copy()
    title("CARGA Y FILTROS")
    print(f"Archivo: {f}  (udsfaq_total desde 'data raw': {'sí' if extra else 'no'})")
    print(f"N tras CP_1 + CN/AD: {len(u)} (FTD excluidos: {n_ftd})")
    print(u["clinical_diagnosis"].value_counts().to_string())
    print(f"CP_1: con dolor={int((u.CP_1 == 1).sum())}, sin dolor={int((u.CP_1 == 0).sum())}")
    return u


def clean_tests(d):
    """Valores imposibles (punto decimal perdido) o placeholders imputados -> NaN."""
    title("LIMPIEZA DE VALORES CORRUPTOS EN TESTS (-> NaN)")

    def setnan(col, mask, why):
        d.loc[mask, col] = np.nan
        print(f"  {col:<14} {int(mask.sum()):>3} valores -> NaN  ({why})")

    setnan("gds_total", d["gds_total"] > 15, "GDS-15: máx 15")
    setnan("npi_total", d["npi_total"] > 144, "NPI-12: máx 144")
    setnan("udsfaq_total", d["udsfaq_total"] > 30, "FAQ: máx 30")
    for col, val in (("gds_total", 2.900925), ("npi_total", 4.285323)):
        setnan(col, np.isclose(d[col], val, atol=1e-5), f"valor repetido {val} = placeholder imputado")
    return d


# =====================================================================
# 2. CONSTRUCCIÓN DE VARIABLES
# =====================================================================
def build(d):
    # Exposiciones: media de ítems binarios, exigiendo >= 50% de ítems observados
    for name, cols in EXPOSURES.items():
        cols = [c for c in cols if c in d.columns]
        X = d[cols].apply(pd.to_numeric, errors="coerce")
        m = X.mean(axis=1)
        m[X.notna().mean(axis=1) < 0.5] = np.nan
        d[f"{name}_raw"] = m

    # Dolor: sin dolor (CP_1 == 0) = 0 en los tres indicadores
    nopain = d["CP_1"] == 0
    d["pain_int_raw"] = pd.to_numeric(d["CP_Intensity"], errors="coerce")
    d.loc[nopain, "pain_int_raw"] = 0
    d["pain_freq_raw"] = pd.to_numeric(d["CP_Frequency"], errors="coerce").map(CP_FREQUENCY_ORDER)
    d.loc[nopain, "pain_freq_raw"] = 0
    d["pain_reg_raw"] = sum(
        d[[c for c in cols if c in d.columns]].apply(pd.to_numeric, errors="coerce").fillna(0).max(axis=1)
        for cols in PAIN_REGION_GROUPS.values())
    d.loc[nopain, "pain_reg_raw"] = 0

    # Covariables
    d["age_raw"] = pd.to_numeric(d["demo_age"], errors="coerce")
    d["sex_female_raw"] = np.where(d["demo_sex"].isna(), np.nan, (d["demo_sex"] == 1).astype(float))
    d["edu_raw"] = pd.to_numeric(d["cog_ed"], errors="coerce")
    pk = (pd.to_numeric(d["demo_smoke_cpd"], errors="coerce") / 20.0) * pd.to_numeric(d["demo_smoke_years"], errors="coerce")
    pk[pd.to_numeric(d["demo_smoke"], errors="coerce") == 0] = 0.0       # nunca fumó -> 0 pack-years
    d["pack_years_raw"] = pk
    d["dx_AD_raw"] = (d["clinical_diagnosis"] == "AD").astype(float)

    # Tests orientados (alto = peor) y transformados
    for t, (sign, tr) in TESTS.items():
        x = pd.to_numeric(d[t], errors="coerce")
        d[t + "_raw"] = sign * (np.log1p(x) if tr == "log1p" else x)
    return d


def finalize(d, covars):
    """Fija la muestra (exposiciones, covariables e indicadores de dolor completos) y estandariza una vez."""
    need = ["threat_raw", "deprivation_raw", "pain_int_raw", "pain_freq_raw", "pain_reg_raw"] + [c + "_raw" for c in covars]
    n0 = len(d)
    s = d.dropna(subset=need).copy()
    title("MUESTRA DE ANÁLISIS")
    print(f"N = {len(s)} (de {n0}; se pierden {n0 - len(s)} por datos faltantes en exposición/covariables/dolor)")
    for v in ["threat", "deprivation", "pain_int", "pain_freq", "pain_reg"] + covars:
        s[v + "_z"] = zs(s[v + "_raw"])
    for t in TESTS:
        s[t + "_z"] = zs(s[t + "_raw"])
    return s


def prep():
    covars = ["age", "sex_female", "pack_years", "edu"] + (["dx_AD"] if WITH_DX else [])
    s = finalize(build(clean_tests(load())), covars)
    tests = [t for t in TESTS if not (VARIANT == "sin_fp" and t == "minisea_fp_total")]
    cols, cv = [t + "_z" for t in tests], [c + "_z" for c in covars]
    s = s.dropna(subset=cols + cv).copy()                      # casos completos en tests
    s["cp1"] = s["CP_1"].astype(int)

    # Parte 2 del hurdle: severidad solo en quienes tienen dolor, con z calculado dentro de ese grupo
    # (en toda la muestra, el 66% de ceros hacía que el compuesto midiera sobre todo "hay / no hay dolor")
    pain = s["cp1"] == 1
    s["pain_sev"] = np.nan
    s.loc[pain, "pain_sev"] = pd.concat([zs(s.loc[pain, v + "_raw"])
                                         for v in ["pain_int", "pain_freq", "pain_reg"]], axis=1).mean(axis=1)
    print(f"\nN para Elastic Net = {len(s)} (con dolor: {int(pain.sum())}) | tests = {len(tests)} | covariables = {covars}")
    return s, tests, cols, cv


# =====================================================================
# 3. MODELOS
# =====================================================================
def fit_reg(X, y, seed):
    kf = KFold(5, shuffle=True, random_state=seed)
    return ElasticNetCV(l1_ratio=L1, cv=kf, alphas=60, max_iter=20000, random_state=seed).fit(X, y)


def fit_clf(X, y, seed):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    return LogisticRegressionCV(penalty="elasticnet", solver="saga", l1_ratios=L1, Cs=12, cv=skf,
                                scoring="roc_auc", max_iter=CLF_MAXITER, tol=CLF_TOL,
                                random_state=seed).fit(X, y)


class Resid:
    """Residualiza columnas sobre las covariables con MCO. Se ajusta en entrenamiento y se aplica a prueba."""
    def fit(self, C, M):
        self.lr = LinearRegression().fit(C, M)
        return self

    def __call__(self, C, M):
        return M - self.lr.predict(C)


def fit_model(T, C, y, kind, seed, hyper=None):
    """Ajusta un modelo con tests T (penalizados) y covariables C (sin penalizar).
    hyper=None -> elige hiperparámetros por CV; si no, usa los dados (bootstrap).
    Devuelve una función predict(T, C) y los coeficientes de tests y covariables."""
    # [2.6] Estandarización dentro del ajuste: medias y DE salen solo de los datos de entrenamiento
    # (en la CV anidada, del pliegue de entrenamiento; en el bootstrap, de la remuestra).
    sT, sC = StandardScaler().fit(T), StandardScaler().fit(C)
    Ts, Cs = sT.transform(T), sC.transform(C)
    rx = Resid().fit(Cs, Ts)
    Tr = rx(Cs, Ts)
    if kind == "reg":
        ry = Resid().fit(Cs, y)
        yr = ry(Cs, y)
        if hyper is None:
            m = fit_reg(Tr, yr, seed)
            hyper = dict(alpha=float(m.alpha_), l1=float(m.l1_ratio_))
        else:
            m = ElasticNet(alpha=hyper["alpha"], l1_ratio=hyper["l1"], max_iter=20000).fit(Tr, yr)
        b = m.coef_
        # Coeficientes de covariables del modelo conjunto (FWL): MCO de (y - T·b) sobre C
        cov_fit = LinearRegression().fit(Cs, y - Ts @ b)
        predict = lambda T2, C2: cov_fit.predict(sC.transform(C2)) + sT.transform(T2) @ b
        return predict, b, cov_fit.coef_, hyper
    # Logística: tests residualizados + covariables reescaladas por COV_SCALE [2.1]
    # (la penalización sobre el coeficiente reescalado es despreciable -> covariables prácticamente sin penalizar)
    X = np.column_stack([Tr, Cs * COV_SCALE])
    if hyper is None:
        m = fit_clf(X, y, seed)
        hyper = dict(C=float(m.C_[0]), l1=float(m.l1_ratio_[0]))
    else:
        m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=hyper["l1"], C=hyper["C"],
                               max_iter=CLF_MAXITER, tol=CLF_TOL).fit(X, y)
    coef = m.coef_.ravel()
    k = T.shape[1]

    def predict(T2, C2):
        C2s = sC.transform(C2)
        return m.predict_proba(np.column_stack([rx(C2s, sT.transform(T2)), C2s * COV_SCALE]))[:, 1]
    # coeficientes de covariables devueltos a la escala estandarizada (× COV_SCALE)
    return predict, coef[:k], coef[k:] * COV_SCALE, hyper


def baseline(C, y, kind):
    """Modelo solo con covariables, sin penalizar."""
    if kind == "reg":
        return LinearRegression().fit(C, y).predict
    m = LogisticRegression(penalty=None, max_iter=5000).fit(C, y)
    return lambda C2: m.predict_proba(C2)[:, 1]


def nested_score(T, C, y, kind):
    """CV anidada: 5 pliegues externos; residualización e hiperparámetros se ajustan dentro de cada pliegue.
    Devuelve (métrica del modelo completo, métrica solo covariables) sobre predicciones fuera de muestra."""
    pred, pbase = np.zeros(len(y)), np.zeros(len(y))
    outer = (StratifiedKFold if kind == "clf" else KFold)(5, shuffle=True, random_state=SEED + 1)
    for tr, te in outer.split(T, y if kind == "clf" else None):
        f, *_ = fit_model(T[tr], C[tr], y[tr], kind, SEED)
        pred[te] = f(T[te], C[te])
        pbase[te] = baseline(C[tr], y[tr], kind)(C[te])
    metric = roc_auc_score if kind == "clf" else r2_score
    return metric(y, pred), metric(y, pbase)


def run(name, s, cols, cv, ycol, kind):
    s = s.dropna(subset=[ycol])
    T, C = s[cols].values.astype(float), s[cv].values.astype(float)
    y = s[ycol].values.astype(float) if kind == "reg" else s[ycol].astype(int).values

    # [2.7] Se registran los avisos de convergencia en lugar de ocultarlos
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)

        # Ajuste final con todos los casos
        _, bt, bc, hyper = fit_model(T, C, y, kind, SEED)
        coef = np.r_[bt, bc]

        # Rendimiento CV anidada: tests + covariables vs solo covariables
        score, base = nested_score(T, C, y, kind)

        # Bootstrap con hiperparámetros fijos (estandarización y residualización reajustadas en cada remuestra).
        # No captura la incertidumbre en la elección de alpha / l1_ratio [2.7].
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(NBOOT):
            i = rng.integers(0, len(y), len(y))
            if kind == "clf" and len(np.unique(y[i])) < 2:
                continue
            _, b1, b2, _ = fit_model(T[i], C[i], y[i], kind, SEED, hyper)
            boot.append(np.r_[b1, b2])
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)

    boot = np.array(boot)
    freq = (np.abs(boot) > 1e-8).mean(axis=0)
    # [2.1/2.7] Covariables sin penalizar en los cuatro modelos -> la frecuencia de selección no aplica
    freq[len(cols):] = np.nan

    names = cols + cv
    R = pd.DataFrame({
        "modelo": name,
        "lectura": LECTURA.get(name, ""),                       # [2.5]
        "variable": [n[:-2] for n in names],                    # sin sufijo "_z"
        "tipo": ["test"] * len(cols) + ["covariable"] * len(cv),
        "coef_std": coef,
        # [2.3] Percentiles 2.5–97.5 del bootstrap penalizado: intervalos de ESTABILIDAD, no IC 95%
        # (sesgados hacia cero y con masa en cero exacto; no usar para inferencia)
        "estab_lo": np.percentile(boot, 2.5, axis=0),
        "estab_hi": np.percentile(boot, 97.5, axis=0),
        "freq_seleccion": freq})
    metric = "AUC_cv_anidada" if kind == "clf" else "R2_cv_anidada"
    hp = ", ".join(f"{k}={v:.3g}" for k, v in hyper.items())
    print(f"\n--- {name} [{LECTURA.get(name, '')}] | N={len(y)} | {hp}\n"
          f"    {metric}: tests+covariables={score:.3f} | solo covariables={base:.3f} | ganancia={score - base:+.3f}"
          f"\n    avisos de convergencia: {n_conv}")
    print(R[R.tipo == "test"].sort_values("freq_seleccion", ascending=False)
          [["variable", "coef_std", "estab_lo", "estab_hi", "freq_seleccion"]].round(3).to_string(index=False))
    R["N"], R["score_cv"], R["score_solo_covariables"], R["metrica"] = len(y), score, base, metric
    R["ganancia"], R["avisos_convergencia"] = score - base, n_conv
    return R


def reference_unpenalized(name, s, cols, cv, ycol, kind):
    """[2.3] Modelo de referencia SIN penalizar (MCO o logística), mismos tests y covariables (z).
    Da coeficientes con IC 95% y valores p reportables; con N ≈ 583 y 11 tests es perfectamente viable."""
    try:
        import statsmodels.api as sm
    except ImportError:
        print(f"  (statsmodels no instalado: se omite la referencia sin penalizar de {name})")
        return None
    s = s.dropna(subset=[ycol])
    X = sm.add_constant(s[cols + cv].astype(float))
    y = s[ycol].astype(float) if kind == "reg" else s[ycol].astype(int)
    f = (sm.OLS(y, X) if kind == "reg" else sm.Logit(y, X)).fit(**({} if kind == "reg" else {"disp": 0}))
    ci = f.conf_int()
    out = pd.DataFrame({"modelo": name, "variable": [v[:-2] if v.endswith("_z") else v for v in f.params.index],
                        "coef": f.params.values, "ic95_lo": ci[0].values, "ic95_hi": ci[1].values,
                        "p": f.pvalues.values,
                        "escala": "log-odds" if kind == "clf" else "DE de y por DE de x"})
    return out[out.variable != "const"]


# =====================================================================
# 4. MAIN
# =====================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    s, tests, cols, cv = prep()

    specs = [("M1_severidad_con_dolor", "pain_sev", "reg"),
             ("M2_CP1_si_no", "cp1", "clf"),
             ("M3_amenaza", "threat_z", "reg"),
             ("M4_privacion", "deprivation_z", "reg")]
    R = pd.concat([run(n, s, cols, cv, y, k) for n, y, k in specs])
    R.to_csv(os.path.join(OUT, "enet_coeficientes.csv"), index=False, encoding="utf-8-sig")

    # [2.2] Números de cabecera: ¿cuánto predicen los tests fuera de muestra más allá de las covariables?
    resumen = (R.groupby("modelo", sort=False)
                [["lectura", "N", "metrica", "score_cv", "score_solo_covariables", "ganancia", "avisos_convergencia"]]
                .first().reset_index())
    title("RESUMEN DE RESULTADOS (CV anidada: tests + covariables vs solo covariables)")
    print(resumen.round(4).to_string(index=False))
    resumen.to_csv(os.path.join(OUT, "resumen_modelos.csv"), index=False, encoding="utf-8-sig")

    # [2.3] Referencia sin penalizar con IC 95% y p (para reportar inferencia)
    ref = [reference_unpenalized(n, s, cols, cv, y, k) for n, y, k in specs]
    ref = [r for r in ref if r is not None]
    if ref:
        ref = pd.concat(ref)
        ref.to_csv(os.path.join(OUT, "referencia_sin_penalizar.csv"), index=False, encoding="utf-8-sig")
        title("REFERENCIA SIN PENALIZAR (solo tests; IC 95% y p)")
        tv = [c[:-2] for c in cols]
        print(ref[ref.variable.isin(tv)].round(3).to_string(index=False))

    # [3] Figura
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.6), sharey=True)
    for ax, (n, g) in zip(axes, R[R.tipo == "test"].groupby("modelo", sort=False)):
        y = np.arange(len(g))
        ax.barh(y, g["coef_std"], color=np.where(g["freq_seleccion"] >= SELECTION_THRESHOLD, "#1f5f8b", "#b8c9d6"))
        ax.errorbar(g["coef_std"], y, xerr=[g["coef_std"] - g["estab_lo"], g["estab_hi"] - g["coef_std"]],
                    fmt="none", ecolor="#444", lw=0.8)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(g["variable"])
        ax.invert_yaxis()
        ax.set_xlabel("Coeficiente estandarizado")
        delta = "ΔAUC" if g["metrica"].iloc[0].startswith("AUC") else "ΔR²"
        ax.set_title(f"{n} (N={g['N'].iloc[0]}) · {g['lectura'].iloc[0]}\n"
                     f"{g['metrica'].iloc[0]}={g['score_cv'].iloc[0]:.2f} (solo cov.={g['score_solo_covariables'].iloc[0]:.2f})"
                     f" · {delta}={g['ganancia'].iloc[0]:+.3f}", fontsize=9)
    # Misma escala en x para M3 y M4 (comparables)
    lo = min(axes[2].get_xlim()[0], axes[3].get_xlim()[0])
    hi = max(axes[2].get_xlim()[1], axes[3].get_xlim()[1])
    axes[2].set_xlim(lo, hi)
    axes[3].set_xlim(lo, hi)
    fig.suptitle(f"Elastic Net: coeficientes de los tests, ajustados por covariables sin penalizar"
                 f" (oscuro = seleccionado en ≥{SELECTION_THRESHOLD:.0%} de bootstraps)", fontsize=10)
    fig.text(0.5, 0.01, "Barras: ajuste con toda la muestra. Bigotes: percentiles 2.5–97.5 del bootstrap con hiperparámetros "
             "fijos (intervalos de estabilidad, no IC 95%).", ha="center", fontsize=8, color="#444")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(os.path.join(OUT, "enet_pesos_tests.png"), dpi=150)
    if "agg" not in matplotlib.get_backend().lower():       # mostrar en pantalla si hay backend interactivo
        plt.show()
    plt.close()
    print(f"\nArchivos en: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
