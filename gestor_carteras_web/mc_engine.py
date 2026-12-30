# ============================================================
# CELDA 5E · Motor de simulación Montecarlo (regímenes, distribuciones, validación)
# ============================================================
"""
mc_engine.py — Motor de simulación Montecarlo de «Mi Cartera» (sin interfaz).

Separación de responsabilidades
-------------------------------
1. Calibración            calibrate(): regímenes de Markov (HMM gaussiano) sobre una serie de referencia,
                          parámetros de los activos por régimen, grados de libertad de la t, longitud de
                          bloque del bootstrap. Valida todas las matrices de covarianzas.
2. Generación de escenarios generate(): rentabilidades LOGARÍTMICAS conjuntas de los activos por periodo.
3. Evolución de la cartera evolve(): comprar y mantener o rebalanceo periódico, costes, aportaciones y
                          retiradas, capitalización compuesta.
4. Métricas               simulate() → summarize(): patrimonio, rentabilidades (TWR y MWR), riesgo, error
                          Montecarlo, convergencia.
5. Controles              checks(): validaciones automáticas (NaN, precios negativos, momentos, correlaciones,
                          regímenes, flujos, rebalanceo, reproducibilidad, forma de la distribución).
6. Validación histórica   historical_validation(): fuera de muestra, ventanas, semillas, ν y bloques.
7. Estrés histórico       historical_stress(): episodios reales con datos reales o aproximación etiquetada.

Convenciones estadísticas (decisiones importantes)
-------------------------------------------------
* Se simulan rentabilidades logarítmicas y los precios se reconstruyen con exp(): el valor de un activo nunca
  es negativo y la rentabilidad simple nunca es inferior a −100 %, sin poner topes a la distribución.
* «Anclaje»: la media y la volatilidad INCONDICIONALES de cada activo se igualan a los parámetros de la
  aplicación (rentabilidad esperada simple anual μ y volatilidad σ, editables). Media logarítmica por periodo
  = (ln(1+μ) − σ²/2)/k, la misma convención que ya usaba la hoja. Los regímenes reparten esa media y esa
  varianza en el tiempo según los datos; no añaden rentabilidad. Así una racha histórica excepcional
  (p. ej. 8 años alcistas) no se extrapola a todo el horizonte.
* Matriz de dispersión de la t: Σ·(ν−2)/ν, de modo que la COVARIANZA sea Σ. Se exige ν > 2 (varianza finita);
  la curtosis solo es finita si ν > 4 (se avisa).
* Ninguna matriz no válida se corrige en silencio: cualquier ajuste (contracción o matriz semidefinida
  positiva más cercana) se registra en model["notes"] y se muestra.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

BATCH = 10_000            # simulaciones por lote (memoria acotada y reproducibilidad por lotes)
MAX_BAND_CELLS = 20_000_000
NU_GRID = np.array([3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 100, 1000.0])
MIN_T_NU = 60             # observaciones mínimas para estimar ν
SHRINK_N0_EXTRA = 10      # contracción de los parámetros por régimen: λ = n_s / (n_s + n_activos + 10)
REGIME_NAMES = {1: ["Único"], 2: ["Bajista / tensión", "Alcista / normal"], 3: ["Bajista / crisis", "Normal / lateral", "Alcista"],
                4: ["Crisis severa", "Bajista", "Normal / lateral", "Alcista"]}
REB_STEPS = {"Comprar y mantener": None, "Mensual": 1 / 12, "Trimestral": 1 / 4, "Semestral": 1 / 2, "Anual": 1.0}

# Episodios históricos: fechas de máximo y mínimo del S&P 500 (referencia común para todos los activos).
EPISODES = [
    ("Lunes negro 1987", "1987-08-25", "1987-12-04"),
    ("Burbuja puntocom 2000-2002", "2000-03-24", "2002-10-09"),
    ("Crisis financiera 2007-2009", "2007-10-09", "2009-03-09"),
    ("Crisis de deuda europea 2011", "2011-04-29", "2011-10-03"),
    ("China y petróleo 2015-2016", "2015-05-21", "2016-02-11"),
    ("Corrección del 4.º trimestre de 2018", "2018-09-20", "2018-12-24"),
    ("COVID-19 2020", "2020-02-19", "2020-03-23"),
    ("Mercado bajista 2022", "2022-01-03", "2022-10-12"),
]


# =============================================================================
# Utilidades de matrices
# =============================================================================
def validate_cov(S: np.ndarray, label: str, notes: list) -> np.ndarray:
    """Comprueba simetría y semidefinición positiva. Si falla, aplica la matriz SPD más cercana por
    recorte de autovalores y lo registra (con el cambio introducido). Nunca en silencio."""
    S = np.asarray(S, float)
    if not np.all(np.isfinite(S)):
        raise ValueError(f"{label}: la matriz contiene valores no finitos.")
    asym = float(np.abs(S - S.T).max())
    if asym > 1e-10 * max(1.0, float(np.abs(S).max())):
        notes.append(f"{label}: no era simétrica (diferencia máx. {asym:.2e}); se usa (S + Sᵀ)/2.")
    S = (S + S.T) / 2
    val, vec = np.linalg.eigh(S)
    if val.min() < -1e-12 * max(1.0, val.max()):
        floor = 1e-10 * max(val.max(), 1e-16)
        S2 = vec @ np.diag(np.clip(val, floor, None)) @ vec.T
        d0 = np.sqrt(np.clip(np.diag(S), 1e-300, None))
        d1 = np.sqrt(np.diag(S2))
        S2 = S2 * np.outer(d0 / d1, d0 / d1)          # conserva las varianzas
        notes.append(f"{label}: no era semidefinida positiva (autovalor mínimo {val.min():.2e}); se ha usado la "
                     f"matriz válida más cercana (cambio máx. en correlación {np.abs(_corr(S2) - _corr(S)).max():.3f}).")
        S = (S2 + S2.T) / 2
    return S


def _corr(S):
    d = np.sqrt(np.clip(np.diag(S), 1e-300, None))
    return S / np.outer(d, d)


def _chol(S):
    n = len(S)
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return np.linalg.cholesky(S + np.eye(n) * 1e-12 * max(np.trace(S) / n, 1e-16))


def stationary(P: np.ndarray) -> np.ndarray:
    K = len(P)
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    b = np.r_[np.zeros(K), 1.0]
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    return pi / pi.sum()


# =============================================================================
# Regímenes: modelo oculto de Markov gaussiano univariante (Hamilton / Baum-Welch)
# =============================================================================
def fit_hmm(x: np.ndarray, K: int, seed: int = 0, n_init: int = 12, max_iter: int = 300, tol: float = 1e-7) -> dict:
    """EM (Baum-Welch) para un HMM con emisiones normales, con varios arranques en paralelo (vectorizado).
    Estados ordenados por media ascendente. Suelo de varianza (5 % de la varianza total) para evitar soluciones
    degeneradas con pocos datos."""
    x = np.asarray(x, float)
    T = len(x)
    v0 = x.var()
    vfloor = 0.05 * v0
    rng = np.random.default_rng(seed)
    M = n_init
    qs = np.vstack([(np.arange(K) + 0.5) / K] + [np.sort(rng.uniform(0.05, 0.95, K)) for _ in range(M - 1)])
    mu = np.quantile(x, qs)                                        # (M, K)
    var = v0 * np.vstack([np.ones(K)] + [rng.uniform(0.5, 1.5, K) for _ in range(M - 1)])
    P = np.full((M, K, K), 0.1 / max(K - 1, 1))
    P[:, np.arange(K), np.arange(K)] = 0.9 if K > 1 else 1.0
    pi = np.full((M, K), 1 / K)
    ll_old = np.full(M, -np.inf)
    active = np.ones(M, bool)
    for _ in range(max_iter):
        B = np.exp(-0.5 * (x[None, :, None] - mu[:, None, :]) ** 2 / var[:, None, :]) \
            / np.sqrt(2 * np.pi * var[:, None, :]) + 1e-300           # (M, T, K)
        alpha = np.empty((M, T, K))
        c = np.empty((M, T))
        a = pi * B[:, 0]
        c[:, 0] = a.sum(1)
        alpha[:, 0] = a / c[:, :1]
        for t in range(1, T):
            a = np.einsum("mk,mkj->mj", alpha[:, t - 1], P) * B[:, t]
            c[:, t] = a.sum(1)
            alpha[:, t] = a / c[:, t:t + 1]
        ll = np.log(c).sum(1)
        beta = np.empty((M, T, K))
        beta[:, -1] = 1
        for t in range(T - 2, -1, -1):
            beta[:, t] = np.einsum("mkj,mj->mk", P, B[:, t + 1] * beta[:, t + 1]) / c[:, t + 1:t + 2]
        g = alpha * beta
        g /= g.sum(2, keepdims=True)
        xi = P * np.einsum("mtk,mtj->mkj", alpha[:, :-1], (B[:, 1:] * beta[:, 1:]) / c[:, 1:, None])
        upd = active[:, None]
        pi = np.where(upd, g[:, 0], pi)
        P = np.where(upd[:, :, None], xi / np.clip(xi.sum(2, keepdims=True), 1e-300, None), P)
        w = g.sum(1)
        mu_n = np.einsum("mtk,t->mk", g, x) / np.clip(w, 1e-300, None)
        var_n = np.maximum(np.einsum("mtk,mtk->mk", g, (x[None, :, None] - mu_n[:, None, :]) ** 2)
                           / np.clip(w, 1e-300, None), vfloor)
        mu, var = np.where(upd, mu_n, mu), np.where(upd, var_n, var)
        conv = (ll - ll_old) < tol * np.abs(ll)
        active &= ~conv
        ll_old = np.where(conv, ll_old, ll)
        if not active.any():
            break
    best = int(np.argmax(ll))
    o = np.argsort(mu[best])
    gam = g[best][:, o]
    npar = (K - 1) + K * (K - 1) + 2 * K
    return {"K": K, "P": P[best][np.ix_(o, o)], "mu": mu[best][o], "sd": np.sqrt(var[best][o]), "gamma": gam,
            "filtered_last": alpha[best, -1][o], "ll": float(ll[best]), "bic": -2 * float(ll[best]) + npar * np.log(T),
            "n_eff": gam.sum(0), "T": T}


_HMM_CACHE: dict = {}


def choose_regimes(x: np.ndarray, k: int, requested: str, seed: int) -> tuple[dict | None, pd.DataFrame, list]:
    key = (np.asarray(x, float).tobytes(), k, requested, seed)
    if key not in _HMM_CACHE:
        if len(_HMM_CACHE) > 20:
            _HMM_CACHE.clear()
        _HMM_CACHE[key] = _choose_regimes(x, k, requested, seed)
    f, tab, notes = _HMM_CACHE[key]
    return f, tab.copy(), list(notes)


def _choose_regimes(x: np.ndarray, k: int, requested: str, seed: int) -> tuple[dict | None, pd.DataFrame, list]:
    """Ajusta K = 1..4 y elige. Automático: entre los modelos admisibles (cada régimen con al menos min_obs
    observaciones efectivas: 12 meses o 26 semanas), el de menor BIC. Si el mejor es el de un solo régimen, no
    se usan regímenes. El usuario puede forzar K (se avisa si no es admisible)."""
    notes = []
    T = len(x)
    min_obs = 12 if k <= 12 else 26
    fits, rows = {}, []
    ll1 = float(stats.norm.logpdf(x, x.mean(), x.std()).sum())
    bic1 = -2 * ll1 + 2 * np.log(T)
    rows.append({"Regímenes": 1, "Log-verosimilitud": ll1, "BIC": bic1, "Obs. efectivas mínimas": T, "Admisible": True})
    for K in (2, 3, 4):
        if T < 8 * K * 3:
            rows.append({"Regímenes": K, "Log-verosimilitud": np.nan, "BIC": np.nan, "Obs. efectivas mínimas": np.nan,
                         "Admisible": False})
            continue
        f = fit_hmm(x, K, seed=seed)
        ok = bool(f["n_eff"].min() >= min_obs)
        fits[K] = f
        rows.append({"Regímenes": K, "Log-verosimilitud": f["ll"], "BIC": f["bic"],
                     "Obs. efectivas mínimas": float(f["n_eff"].min()), "Admisible": ok})
    tab = pd.DataFrame(rows)
    if requested == "Sin regímenes":
        return None, tab, notes
    if requested in ("2", "3", "4"):
        K = int(requested)
        if K not in fits:
            notes.append(f"No hay datos suficientes para ajustar {K} regímenes ({T} observaciones).")
            return None, tab, notes
        if not tab.loc[tab["Regímenes"] == K, "Admisible"].iat[0]:
            notes.append(f"Has elegido {K} regímenes aunque algún régimen tiene menos de {min_obs} observaciones "
                         "efectivas o el BIC no mejora al de un régimen: sus parámetros son poco fiables.")
        return fits[K], tab, notes
    adm = tab[(tab["Admisible"]) & tab["BIC"].notna()]
    if len(adm) and int(adm.loc[adm["BIC"].idxmin(), "Regímenes"]) > 1:
        K = int(adm.loc[adm["BIC"].idxmin(), "Regímenes"])
        if K < 4:
            notes.append(f"Con estos datos el criterio BIC elige {K} regímenes: más regímenes no mejoran el ajuste lo "
                         f"suficiente o tendrían menos de {min_obs} observaciones efectivas. Puedes forzar 3 o 4 en la "
                         "configuración avanzada (con aviso).")
        return fits[K], tab, notes
    notes.append(f"Los datos no justifican un modelo de regímenes: con {T} observaciones, ningún modelo admisible de 2 a 4 "
                 "regímenes mejora el BIC del modelo de un solo régimen. Se simula sin regímenes. Para estimarlos, usa "
                 "como serie de referencia un índice con un histórico largo (configuración avanzada).")
    return None, tab, notes


def run_lengths(states: np.ndarray, K: int) -> dict:
    """Duraciones (en periodos) de las rachas completas de cada régimen en una secuencia."""
    out = {s: [] for s in range(K)}
    if len(states) == 0:
        return out
    cur, n = states[0], 1
    for s in states[1:]:
        if s == cur:
            n += 1
        else:
            out[int(cur)].append(n)
            cur, n = s, 1
    out[int(cur)].append(n)
    return out


# =============================================================================
# Grados de libertad de la t multivariante
# =============================================================================
def fit_nu(U: np.ndarray) -> tuple[float | None, tuple, pd.DataFrame]:
    """Máxima verosimilitud perfilada de ν para residuos estandarizados U (covarianza identidad).
    La matriz de forma de una t con covarianza I es I·(ν−2)/ν. IC 95 % por razón de verosimilitudes."""
    U = np.asarray(U, float)
    T, n = U.shape
    if T < MIN_T_NU:
        return None, (np.nan, np.nan), pd.DataFrame()
    q = (U ** 2).sum(1)
    lls = []
    for nu in NU_GRID:
        c = (nu - 2) / nu
        ll = (gammaln((nu + n) / 2) - gammaln(nu / 2) - n / 2 * np.log(nu * np.pi) - n / 2 * np.log(c)
              - (nu + n) / 2 * np.log1p(q / (nu * c))).sum()
        lls.append(ll)
    lls = np.array(lls)
    i = int(np.argmax(lls))
    ok = NU_GRID[lls >= lls[i] - 1.92]
    return float(NU_GRID[i]), (float(ok.min()), float(ok.max())), pd.DataFrame({"ν": NU_GRID, "Log-verosimilitud": lls})


# =============================================================================
# Longitud de bloque: Politis y White (2004), con la corrección de Patton, Politis y White (2009)
# =============================================================================
def pw_block(x: np.ndarray) -> float:
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    if n < 20:
        return 1.0
    kn = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    mmax = int(np.ceil(np.sqrt(n))) + kn
    var = x @ x / n
    acf = np.array([x[: n - h] @ x[h:] / n for h in range(mmax + 1)]) / var
    thr = 2 * np.sqrt(np.log10(n) / n)
    m = mmax
    for j in range(1, mmax - kn + 1):
        if np.all(np.abs(acf[j: j + kn]) < thr):
            m = j - 1 if j > 1 else 1
            break
    M = min(2 * max(m, 1), mmax)
    ks = np.arange(-M, M + 1)
    lam = np.where(np.abs(ks / M) <= 0.5, 1.0, np.where(np.abs(ks / M) <= 1, 2 * (1 - np.abs(ks / M)), 0.0))
    R = acf[np.abs(ks)] * var
    G = (lam * np.abs(ks) * R).sum()
    g0 = (lam * R).sum()
    D = 2 * g0 ** 2
    if D <= 0 or G == 0:
        return 1.0
    return float(np.clip((2 * G ** 2 / D) ** (1 / 3) * n ** (1 / 3), 1, n / 3))


# =============================================================================
# 1. Calibración
# =============================================================================
def calibrate(R: np.ndarray, dates: pd.DatetimeIndex, k: int, mu_simple: np.ndarray, sigma: np.ndarray,
              corr_input: np.ndarray, weights: np.ndarray, proxy: pd.Series | None, cfg: dict) -> dict:
    """
    R: rentabilidades logarítmicas históricas por periodo (T × n), fechas sincronizadas (periodo común).
    mu_simple, sigma: parámetros anuales de la aplicación (anclaje). corr_input: matriz validada de la aplicación.
    proxy: serie logarítmica de referencia para los regímenes (puede tener un histórico más largo).
    cfg: method ('regime_t' | 'regime_normal' | 'regime_boot' | 'block' | 'iid' | 't' | 'normal'),
         n_regimes ('Automático' | 'Sin regímenes' | '2' | '3' | '4'), nu ('auto' | float),
         block ('auto' | float), anchor (bool), seed.
    """
    R = np.asarray(R, float)
    T, n = R.shape
    notes: list[str] = []
    method = cfg["method"]
    m_star = (np.log1p(mu_simple) - sigma ** 2 / 2) / k               # media logarítmica por periodo (anclaje)
    v_star = sigma ** 2 / k
    corr_in = validate_cov(np.asarray(corr_input, float), "Matriz de correlaciones de la aplicación", notes)
    S_star = validate_cov(np.outer(np.sqrt(v_star), np.sqrt(v_star)) * corr_in, "Covarianza de entrada", notes)
    m_hist, S_hist = R.mean(0), np.cov(R, rowvar=False, ddof=1).reshape(n, n)
    model = {"method": method, "k": k, "n": n, "T": T, "notes": notes, "m_star": m_star, "S_star": S_star,
             "anchor": cfg.get("anchor", True), "R": R, "dates": dates, "weights": np.asarray(weights, float),
             "regimes": None, "nu": None, "block": None}
    if not model["anchor"]:
        m_star, S_star = m_hist, validate_cov(S_hist, "Covarianza histórica", notes)
        model["m_star"], model["S_star"] = m_star, S_star
        notes.append("Sin anclaje: la media y la volatilidad incondicionales son las del histórico elegido. Con "
                     "históricos cortos o excepcionales esto puede extrapolar rachas a todo el horizonte.")

    # ---------------------------------------------------------------- regímenes
    if method.startswith("regime"):
        x = proxy.values if proxy is not None and len(proxy) else (R @ model["weights"])
        hmm, bic_tab, rn = choose_regimes(np.asarray(x, float), k, cfg.get("n_regimes", "Automático"), cfg.get("seed", 0))
        notes += rn
        model["bic"] = bic_tab
        if hmm is None:
            method = {"regime_t": "t", "regime_normal": "normal", "regime_boot": "iid"}[method]
            model["method"] = method
            notes.append("Se usa el mismo tipo de distribución sin regímenes.")
        else:
            K = hmm["K"]
            # Probabilidades de régimen en las fechas del periodo común (la referencia puede ser más larga).
            gam = pd.DataFrame(hmm["gamma"], index=proxy.index if proxy is not None and len(proxy) else dates)
            G = gam.reindex(dates)
            if G.isna().any().any():
                notes.append("La serie de referencia no cubre todas las fechas del periodo común: esas fechas usan las "
                             "probabilidades incondicionales del modelo.")
                G = G.fillna(pd.Series(stationary(hmm["P"]), index=G.columns))
            G = G.values
            n0 = n + SHRINK_N0_EXTRA
            sd_all, corr_all = np.sqrt(np.diag(S_hist)), _corr(S_hist)
            ms, Ss, ns, lam = [], [], [], []
            for s in range(K):
                w = G[:, s]
                nsum = w.sum()
                mu_s = w @ R / max(nsum, 1e-12)
                D = R - mu_s
                S_s = (D * w[:, None]).T @ D / max(nsum, 1e-12)
                l_ = nsum / (nsum + n0)
                sd_s = np.sqrt(np.clip(np.diag(S_s), 0, None))
                c_s = _corr(S_s + np.eye(n) * 1e-18) if nsum > 1 else corr_all
                # Contracción hacia los valores incondicionales, proporcional a los datos de cada régimen.
                mu_s = l_ * mu_s + (1 - l_) * m_hist
                sd_s = l_ * sd_s + (1 - l_) * sd_all
                c_s = l_ * c_s + (1 - l_) * corr_all
                np.fill_diagonal(c_s, 1.0)
                ms.append(mu_s)
                Ss.append(np.outer(sd_s, sd_s) * c_s)
                ns.append(nsum)
                lam.append(l_)
            P = hmm["P"]
            pi = stationary(P)
            # Anclaje: media y varianza incondicionales (mezcla estacionaria) = parámetros de la aplicación.
            ms = np.array(ms)
            mbar = pi @ ms
            ms = ms + (m_star - mbar)
            V = sum(pi[s] * (np.diag(Ss[s]) + (ms[s] - m_star) ** 2) for s in range(K))
            a = np.sqrt(np.diag(S_star) / V)
            ms = m_star + (ms - m_star) * a
            Ss = [validate_cov(np.outer(a, a) * Ss[s], f"Covarianza del régimen «{REGIME_NAMES[K][s]}»", notes)
                  for s in range(K)]
            mix = sum(pi[s] * (Ss[s] + np.outer(ms[s] - m_star, ms[s] - m_star)) for s in range(K))
            dc = float(np.abs(_corr(mix) - corr_in).max()) if n > 1 else 0.0
            if dc > 0.15:
                notes.append(f"La correlación incondicional del modelo de regímenes difiere hasta {dc:.2f} de la matriz "
                             "de la aplicación (las correlaciones por régimen se estiman con los datos; si editaste la "
                             "matriz, esa edición solo se aplica en los modelos sin regímenes).")
            hard = np.argmax(G, 1)
            # Diagnóstico: ¿describen los regímenes de la referencia el comportamiento de ESTA cartera?
            port = R @ model["weights"]
            px_common = proxy.reindex(dates) if proxy is not None and len(proxy) else None
            if px_common is not None and px_common.notna().sum() > 24:
                rho_p = float(np.corrcoef(port[px_common.notna().values], px_common.dropna().values)[0, 1])
                model["proxy_corr"] = rho_p
                if rho_p < 0.3:
                    notes.append(f"La serie de referencia apenas se mueve con la cartera en el periodo común (correlación "
                                 f"{rho_p:.2f}): sus regímenes describen mal esta cartera. Elige otra referencia.")
            pm = [float(G[:, s_] @ port / max(G[:, s_].sum(), 1e-12)) for s_ in range(K)]
            if K >= 2 and pm[0] > pm[-1]:
                notes.append("En el periodo común, la cartera no rinde peor en el régimen más bajista de la referencia que "
                             "en el más alcista: la clasificación de regímenes no se traslada bien a estos activos.")
            p0_opt = cfg.get("start_regime", "Actual")
            if p0_opt == "Actual":
                p0 = hmm["filtered_last"]
            elif p0_opt == "Estacionaria":
                p0 = pi
            else:
                # Régimen elegido por nombre (escala de 4); con menos regímenes se usa el equivalente por orden.
                pos = REGIME_NAMES[4].index(p0_opt) if p0_opt in REGIME_NAMES[4] else None
                p0 = pi
                if pos is not None:
                    idx_s = {4: pos, 3: [0, 0, 1, 2][pos], 2: [0, 0, 1, 1][pos]}[K]
                    p0 = np.zeros(K)
                    p0[idx_s] = 1.0
                    if REGIME_NAMES[K][idx_s] != p0_opt:
                        notes.append(f"Régimen inicial «{p0_opt}»: con {K} regímenes se usa «{REGIME_NAMES[K][idx_s]}».")
            model["regimes"] = {"K": K, "names": REGIME_NAMES[K], "P": P, "pi": pi, "p0": p0, "m": ms, "S": Ss,
                                "L": [_chol(S) for S in Ss], "n_eff": np.array(ns), "lam": np.array(lam),
                                "hard": hard, "proxy_mu": hmm["mu"], "proxy_sd": hmm["sd"], "a": a,
                                "proxy_states": np.argmax(hmm["gamma"], 1),
                                "proxy_index": proxy.index if proxy is not None and len(proxy) else dates,
                                "mix": mix, "durations_model": 1 / np.clip(1 - np.diag(P), 1e-12, None)}
            if method == "regime_boot":
                rows = {s: np.where(hard == s)[0] for s in range(K)}
                small = [REGIME_NAMES[K][s] for s in range(K) if len(rows[s]) < 6]
                if small:
                    notes.append("Bootstrap por régimen no disponible: " + ", ".join(small) + " tiene menos de 6 "
                                 "periodos históricos en el periodo común. Se usa la t de Student por régimen.")
                    method = model["method"] = "regime_t"
                else:
                    trans = {}
                    for s in range(K):
                        X = R[rows[s]]
                        mh, sh = X.mean(0), X.std(0, ddof=1)
                        sh[sh <= 0] = 1
                        trans[s] = ms[s] + (X - mh) * (np.sqrt(np.diag(Ss[s])) / sh)
                    model["regimes"]["boot_rows"] = trans

    # ---------------------------------------------------------------- ν de la t
    if method in ("regime_t", "t"):
        if model["regimes"] is not None:
            rg = model["regimes"]
            U = np.vstack([np.linalg.solve(rg["L"][s], (R[rg["hard"] == s] - rg["m"][s]).T).T for s in range(rg["K"])
                           if (rg["hard"] == s).sum() > 0])
            Uraw = U
        else:
            Lh = _chol(validate_cov(S_hist, "Covarianza histórica", notes))
            Uraw = np.linalg.solve(Lh, (R - m_hist).T).T
        nu_hat, nu_ci, nu_tab = fit_nu(Uraw)
        model["nu_tab"], model["nu_ci"], model["nu_hat"] = nu_tab, nu_ci, nu_hat
        if cfg.get("nu", "auto") == "auto":
            if nu_hat is None:
                notes.append(f"Menos de {MIN_T_NU} observaciones: no se puede estimar ν con fiabilidad; se usa la "
                             "distribución normal (la t sin calibrar sería un supuesto arbitrario).")
                method = model["method"] = "regime_normal" if model["regimes"] is not None else "normal"
            else:
                model["nu"] = nu_hat
                if nu_hat >= 50:
                    notes.append(f"ν estimado = {nu_hat:.0f}: los datos no muestran colas más gruesas que la normal "
                                 "una vez considerados los regímenes; la t es prácticamente normal.")
        else:
            model["nu"] = float(cfg["nu"])
            if nu_hat is not None:
                notes.append(f"ν fijado manualmente en {model['nu']:g} (estimación con los datos: {nu_hat:g}, "
                             f"IC 95 % {nu_ci[0]:g}–{nu_ci[1]:g}).")
        if model["nu"] is not None and model["nu"] <= 4:
            notes.append(f"Con ν = {model['nu']:g} ≤ 4 la curtosis teórica es infinita: los momentos de 4.º orden "
                         "simulados no convergen (la varianza sí existe porque ν > 2).")
    if model["nu"] is not None and model["nu"] <= 2:
        raise ValueError("ν debe ser mayor que 2 para que exista la varianza.")

    # ---------------------------------------------------------------- bootstrap sin regímenes
    if method in ("block", "iid"):
        sh = R.std(0, ddof=1)
        sh[sh <= 0] = 1
        model["boot_rows"] = m_star + (R - m_hist) * (np.sqrt(np.diag(S_star)) / sh) if model["anchor"] else R.copy()
        if method == "block":
            port = R @ model["weights"]
            auto = max(pw_block(port), pw_block(port ** 2))
            model["block_auto"] = auto
            model["block"] = auto if cfg.get("block", "auto") == "auto" else float(cfg["block"])
        else:
            model["block"] = 1.0
    if method in ("normal", "t"):
        model["L_single"] = _chol(S_star)
    return model


def model_moments(model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Media y covarianza incondicionales por periodo que el generador debe reproducir."""
    rg = model["regimes"]
    if rg is not None:
        if model["method"] == "regime_boot":
            ms = [rg["boot_rows"][s].mean(0) for s in range(rg["K"])]
            Ss = [np.cov(rg["boot_rows"][s], rowvar=False, ddof=0).reshape(model["n"], model["n"]) for s in range(rg["K"])]
        else:
            ms, Ss = rg["m"], rg["S"]
        return occupancy_moments(ms, Ss, rg["occ"] if "occ" in rg else rg["pi"])
    if model["method"] in ("block", "iid"):
        X = model["boot_rows"]
        return X.mean(0), np.cov(X, rowvar=False, ddof=0).reshape(model["n"], model["n"])
    return model["m_star"], model["S_star"]


def occupancy_moments(ms, Ss, occ):
    m = sum(occ[s] * ms[s] for s in range(len(occ)))
    S = sum(occ[s] * (Ss[s] + np.outer(ms[s] - m, ms[s] - m)) for s in range(len(occ)))
    return np.asarray(m), np.asarray(S)


def expected_occupancy(P, p0, T):
    """Fracción esperada de periodos en cada régimen en un horizonte de T periodos (no estacionaria si se parte
    de un régimen concreto)."""
    d = np.asarray(p0, float)
    acc = np.zeros_like(d)
    for _ in range(T):
        acc += d
        d = d @ P
    return acc / T


# =============================================================================
# 2. Generación de escenarios
# =============================================================================
def generate(model: dict, B: int, T: int, rng: np.random.Generator, param_draw: dict | None = None):
    """Rentabilidades logarítmicas (B × T × n) y regímenes (B × T) o None."""
    n = model["n"]
    meth = model["method"]
    rg = model["regimes"]
    shift = param_draw["shift"] if param_draw else np.zeros(n)
    scale = param_draw["scale"] if param_draw else np.ones(n)
    if rg is not None:
        K, P = rg["K"], rg["P"]
        cum = np.cumsum(P, 1)
        cum[:, -1] = 1.0
        S = np.empty((B, T), dtype=np.int8)
        S[:, 0] = rng.choice(K, size=B, p=rg["p0"])
        U = rng.random((B, T))
        for t in range(1, T):
            S[:, t] = (U[:, t, None] > cum[S[:, t - 1]]).sum(1)
        X = np.empty((B, T, n))
        if meth == "regime_boot":
            for s in range(K):
                mask = S == s
                cnt = int(mask.sum())
                if cnt:
                    rows = rg["boot_rows"][s]
                    X[mask] = rows[rng.integers(0, len(rows), cnt)]
        else:
            Z = rng.standard_normal((B, T, n))
            if meth == "regime_t":
                nu = model["nu"]
                Z *= np.sqrt((nu - 2) / rng.chisquare(nu, (B, T)))[..., None]   # mismo W para todos los activos
            for s in range(K):
                mask = S == s
                if mask.any():
                    X[mask] = rg["m"][s] + Z[mask] @ rg["L"][s].T
        X = model["m_star"] + shift + (X - model["m_star"]) * scale
        return X, S
    if meth in ("normal", "t"):
        Z = rng.standard_normal((B, T, n))
        if meth == "t":
            nu = model["nu"]
            Z *= np.sqrt((nu - 2) / rng.chisquare(nu, (B, T)))[..., None]
        X = model["m_star"] + Z @ model["L_single"].T
        return model["m_star"] + shift + (X - model["m_star"]) * scale, None
    rows = model["boot_rows"]
    Th = len(rows)
    L = max(float(model["block"]), 1.0)
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, Th, B)
    if L <= 1.0:
        idx[:, 1:] = rng.integers(0, Th, (B, T - 1))
    else:                                       # bootstrap estacionario (Politis y Romano, 1994), circular
        new = rng.random((B, T)) < 1 / L
        fresh = rng.integers(0, Th, (B, T))
        for t in range(1, T):
            idx[:, t] = np.where(new[:, t], fresh[:, t], (idx[:, t - 1] + 1) % Th)
    X = rows[idx]
    return model["m_star"] + shift + (X - model["m_star"]) * scale, None


def param_uncertainty_draw(model: dict, rng: np.random.Generator) -> dict:
    """Incertidumbre de los parámetros: la media incondicional se extrae de su distribución muestral
    (error estándar = Σ/T del histórico) y las volatilidades de un remuestreo por bloques del histórico.
    Se aplica por lote: todas las trayectorias de un lote comparten un mismo juego de parámetros."""
    R = model["R"]
    T, n = R.shape
    S_mean = model["S_star"] / T
    shift = _chol(S_mean) @ rng.standard_normal(n)
    L = 6
    starts = rng.integers(0, T - L + 1, int(np.ceil(T / L)))
    idx = (starts[:, None] + np.arange(L)).ravel()[:T]
    sd_b = R[idx].std(0, ddof=1)
    sd_h = R.std(0, ddof=1)
    sd_h[sd_h <= 0] = 1
    return {"shift": shift, "scale": sd_b / sd_h}


# =============================================================================
# 3. Evolución de la cartera
# =============================================================================
def evolve(X: np.ndarray, w: np.ndarray, v0: float, reb_every: int | None, cost: float,
           flow: float, flow_every: int | None, keep_assets: bool = False) -> dict:
    """
    Capitalización compuesta a partir de rentabilidades logarítmicas conjuntas.
    * Comprar y mantener: los pesos derivan con los precios (no hay reequilibrio).
    * Rebalanceo: al final de cada periodo múltiplo de reb_every se vuelve a los pesos objetivo; el coste es
      cost × importe negociado (compras + ventas).
    * Flujos: al final del periodo, después del rebalanceo. Aportación: se invierte con los pesos objetivo.
      Retirada: se detrae en proporción a las posiciones, sin superar el patrimonio (no hay patrimonio negativo).
    * TWR: índice de valor unitario que excluye los flujos (rentabilidad de la estrategia).
    """
    B, T, n = X.shape
    G = np.exp(X)
    A = np.tile(np.asarray(w, float) * v0, (B, 1))
    W = np.empty((B, T + 1))
    U = np.empty((B, T + 1))
    W[:, 0] = v0
    U[:, 0] = 1.0
    prev = np.full(B, float(v0))
    flows = np.zeros((B, T))
    costs = np.zeros(B)
    keep = np.empty((B, T + 1, n)) if keep_assets else None
    if keep_assets:
        keep[:, 0] = A
    for t in range(T):
        A *= G[:, t]
        V = A.sum(1)
        V_after = V
        if reb_every and (t + 1) % reb_every == 0:
            tgt = V[:, None] * w
            c = cost * np.abs(A - tgt).sum(1)
            V_after = V - c
            A = V_after[:, None] * w
            costs += c
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(prev > 0, V_after / prev, 1.0)
        U[:, t + 1] = U[:, t] * r
        if flow and flow_every and (t + 1) % flow_every == 0:
            if flow > 0:
                A = A + flow * np.asarray(w, float)
                flows[:, t] = flow
            else:
                avail = A.sum(1)
                take = np.minimum(-flow, avail)
                with np.errstate(divide="ignore", invalid="ignore"):
                    A = A * np.where(avail > 0, 1 - take / avail, 0.0)[:, None]
                flows[:, t] = -take
        W[:, t + 1] = A.sum(1)
        prev = W[:, t + 1]
        if keep_assets:
            keep[:, t + 1] = A
    return {"W": W, "U": U, "flows": flows, "costs": costs, "assets": keep, "G": G}


def reference_evolve(x: np.ndarray, w, v0, reb_every, cost, flow, flow_every):
    """Implementación lenta y explícita (bucle por periodo y activo) para validar evolve()."""
    T, n = x.shape
    a = [w[i] * v0 for i in range(n)]
    out = [v0]
    for t in range(T):
        a = [a[i] * math.exp(x[t, i]) for i in range(n)]
        v = sum(a)
        if reb_every and (t + 1) % reb_every == 0:
            c = cost * sum(abs(a[i] - v * w[i]) for i in range(n))
            a = [(v - c) * w[i] for i in range(n)]
        if flow and flow_every and (t + 1) % flow_every == 0:
            if flow > 0:
                a = [a[i] + flow * w[i] for i in range(n)]
            else:
                v = sum(a)
                take = min(-flow, v)
                a = [a[i] * (1 - take / v) if v > 0 else 0.0 for i in range(n)]
        out.append(sum(a))
    return np.array(out)


# =============================================================================
# 4. Simulación completa y métricas por trayectoria
# =============================================================================
def _path_metrics(ev: dict, k: int) -> dict:
    W, U = ev["W"], ev["U"]
    B, T1 = U.shape
    T = T1 - 1
    peak = np.maximum.accumulate(U, 1)
    dd = U / peak - 1
    mdd = dd.min(1)
    trough = dd.argmin(1)
    tt = np.arange(T1)[None, :]
    peak_idx = np.where(tt <= trough[:, None], U, -np.inf).argmax(1)
    peak_val = U[np.arange(B), peak_idx]
    rec_mask = (tt > trough[:, None]) & (U >= peak_val[:, None] * (1 - 1e-12))
    recovered = rec_mask.any(1) | (mdd > -1e-12)
    rec_idx = np.where(rec_mask.any(1), rec_mask.argmax(1), -1)
    rec_time = np.where(rec_idx >= 0, rec_idx - peak_idx, np.nan) / k            # años de máximo a recuperación
    under = np.zeros(B)
    run = np.zeros(B)
    for t in range(1, T1):
        run = np.where(dd[:, t] < -1e-12, run + 1, 0)
        under = np.maximum(under, run)
    lr = np.diff(np.log(np.clip(U, 1e-300, None)), axis=1)
    vol = lr.std(1, ddof=1) * np.sqrt(k) if T > 1 else np.zeros(B)
    years = T / k
    twr = U[:, -1] ** (1 / years) - 1
    return {"final": W[:, -1], "U_final": U[:, -1], "mdd": mdd, "recovered": recovered, "rec_time": rec_time,
            "underwater": under / k, "vol": vol, "twr_ann": twr, "ruin": W[:, -1] <= 1e-9,
            "net_flows": ev["flows"].sum(1), "W1": W[:, min(k, T)], "U1": U[:, min(k, T)],
            "flows1": ev["flows"][:, :min(k, T)].sum(1), "costs": ev["costs"], "lr_port": lr}


def _irr(v0: float, flows: np.ndarray, final: np.ndarray, k: int) -> np.ndarray:
    """TIR (rentabilidad ponderada por dinero) por trayectoria, anualizada. Flujos del inversor:
    −v0 al inicio, −aportación / +retirada en cada fecha, +valor final al terminar. Bisección vectorizada."""
    B, T = flows.shape
    cf = np.zeros((B, T + 1))
    cf[:, 0] = -v0
    cf[:, 1:] = -flows
    cf[:, -1] += final
    lo = np.full(B, -0.99)
    hi = np.full(B, 1.0)
    t = np.arange(T + 1)

    def npv(r):
        return (cf / (1 + r[:, None]) ** t).sum(1)
    f_lo = npv(lo)
    for _ in range(70):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        same = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(same, mid, lo)
        f_lo = np.where(same, f_mid, f_lo)
        hi = np.where(same, hi, mid)
    r = (lo + hi) / 2
    return (1 + r) ** k - 1


def simulate(model: dict, w: np.ndarray, v0: float, years: float, n_sims: int, reb: str, cost: float,
             flow: float, flow_freq: str, seed: int, param_unc: bool = False, progress=None) -> dict:
    k = model["k"]
    T = max(1, int(round(years * k)))
    reb_every = None if REB_STEPS[reb] is None else max(1, int(round(REB_STEPS[reb] * k)))
    flow_every = None if not flow else (1 if flow_freq == "Cada periodo" else max(1, int(round(k * (1 / 12 if flow_freq == "Mensual" else 1)))))
    band_n = int(min(n_sims, max(1000, MAX_BAND_CELLS // (T + 1))))
    nb = int(np.ceil(n_sims / BATCH))
    w = np.asarray(w, float)
    acc = {key: [] for key in ("final", "U_final", "mdd", "recovered", "rec_time", "underwater", "vol", "twr_ann",
                               "ruin", "net_flows", "W1", "U1", "flows1", "costs", "irr", "batch")}
    bands, sample_paths, sample_regimes = [], None, None
    n = model["n"]
    mom = {"sum": np.zeros(n), "cross": np.zeros((n, n)), "cnt": 0, "path_means": []}
    rg = model["regimes"]
    occ = np.zeros(rg["K"]) if rg is not None else None
    trans = np.zeros((rg["K"], rg["K"])) if rg is not None else None
    occ_path = []
    spells = {s: [] for s in range(rg["K"])} if rg is not None else None
    port_lr_sample = []
    done = 0
    for b in range(nb):
        B = min(BATCH, n_sims - done)
        rng = np.random.default_rng([int(seed), b])
        pdraw = param_uncertainty_draw(model, np.random.default_rng([int(seed), b, 7])) if param_unc else None
        X, S = generate(model, B, T, rng, pdraw)
        ev = evolve(X, w, v0, reb_every, cost, flow, flow_every)
        pm = _path_metrics(ev, k)
        pm["irr"] = _irr(v0, ev["flows"], pm["final"], k) if flow else np.full(B, np.nan)
        pm["batch"] = np.full(B, b)
        for key in acc:
            acc[key].append(pm[key])
        if done < band_n:
            take = min(B, band_n - done)
            bands.append(ev["W"][:take].astype(np.float32))
        if b == 0:
            sample_paths = ev["W"][:400].astype(np.float32)
            sample_regimes = S[:400] if S is not None else None
            port_lr_sample = pm["lr_port"][:2000].ravel()
            model["_check_batch"] = {"X": X[:25].copy(), "S": None if S is None else S[:25].copy(), "W": ev["W"][:25].copy(),
                                     "reb_every": reb_every, "flow_every": flow_every}
        Xf = X.reshape(-1, n)
        mom["sum"] += Xf.sum(0)
        mom["cross"] += Xf.T @ Xf
        mom["cnt"] += len(Xf)
        mom["path_means"].append(X.mean(1))
        if S is not None:
            K = rg["K"]
            occ += np.bincount(S.ravel(), minlength=K)
            occ_path.append(np.stack([(S == s).mean(1) for s in range(K)], 1))
            a_, b_ = S[:, :-1].ravel(), S[:, 1:].ravel()
            trans += np.bincount(a_ * K + b_, minlength=K * K).reshape(K, K)
            if b == 0:
                for i in range(min(B, 3000)):
                    for s, lst in run_lengths(S[i], K).items():
                        spells[s] += lst[:-1] if lst and S[i, -1] == s else lst     # rachas completas
        done += B
        if progress:
            progress(done / n_sims)
    out = {key: np.concatenate(v) for key, v in acc.items()}
    out.update({"T": T, "k": k, "years": T / k, "v0": float(v0), "n_sims": n_sims, "reb": reb, "reb_every": reb_every,
                "cost": cost, "flow": flow, "flow_every": flow_every, "bands_W": np.concatenate(bands),
                "sample_W": sample_paths, "sample_S": sample_regimes, "seed": int(seed), "param_unc": param_unc,
                "invested": float(v0) + np.concatenate(acc["net_flows"]), "port_lr_sample": port_lr_sample})
    m = mom["sum"] / mom["cnt"]
    C = mom["cross"] / mom["cnt"] - np.outer(m, m)
    out["sim_moments"] = {"mean": m, "cov": C, "path_means": np.concatenate(mom["path_means"])}
    if rg is not None:
        out["regime_sim"] = {"occ": occ / occ.sum(), "trans": trans / np.clip(trans.sum(1, keepdims=True), 1, None),
                             "trans_counts": trans, "occ_path": np.concatenate(occ_path), "spells": spells}
    return out


# =============================================================================
# 5. Resumen, error Montecarlo y convergencia
# =============================================================================
def _q_ci(x: np.ndarray, p: float) -> tuple[float, float, float]:
    """Percentil y su IC 95 % sin supuestos de distribución (estadísticos de orden, aproximación binomial)."""
    xs = np.sort(x)
    N = len(xs)
    j = 1.96 * np.sqrt(N * p * (1 - p))
    lo = int(np.clip(np.floor(N * p - j), 0, N - 1))
    hi = int(np.clip(np.ceil(N * p + j), 0, N - 1))
    return float(np.quantile(xs, p)), float(xs[lo]), float(xs[hi])


def _es(loss: np.ndarray, conf: float) -> tuple[float, float]:
    """VaR y Expected Shortfall (pérdida media en la cola del (1 − conf) % peor). Pérdida positiva."""
    var = float(np.quantile(loss, conf))
    tail = np.sort(loss)[int(np.floor(conf * len(loss))):]
    return var, float(tail.mean()) if len(tail) else var


def summarize(res: dict, target_wealth: float, dd_thresholds=(0.1, 0.2, 0.3, 0.5)) -> dict:
    fin = res["final"]
    inv = res["invested"]
    N = len(fin)
    v0 = res["v0"]
    out = {"N": N}
    pct = {}
    for p in (5, 10, 25, 50, 75, 90, 95):
        pct[p] = _q_ci(fin, p / 100)
    out["pct"] = pct
    out["mean"] = (float(fin.mean()), float(fin.std(ddof=1) / np.sqrt(N)))
    out["median"] = pct[50]
    out["worst"] = float(fin.min())
    out["best"] = float(fin.max())

    def prob(mask):
        p = float(np.mean(mask))
        return p, float(np.sqrt(p * (1 - p) / N))
    out["p_loss"] = prob(fin < inv)
    out["p_below_v0"] = prob(fin < v0)
    out["p_pos"] = prob(res["U_final"] > 1)
    out["p_target"] = prob(fin >= target_wealth)
    out["p_dd"] = {thr: prob(-res["mdd"] > thr) for thr in dd_thresholds}
    out["p_ruin"] = prob(res["ruin"])
    deep = -res["mdd"] > 0.2
    out["p_recover_20"] = prob(res["recovered"][deep]) if deep.any() else (np.nan, np.nan)
    out["n_deep"] = int(deep.sum())
    loss_h = (inv - fin) / inv                                  # % sobre el capital neto aportado
    loss_h_eur = inv - fin
    out["risk"] = []
    for label, L_pct, L_eur in (("Horizonte completo", loss_h, loss_h_eur),
                                ("1 año", (v0 + res["flows1"] - res["W1"]) / (v0 + res["flows1"]),
                                 v0 + res["flows1"] - res["W1"])):
        for conf in (0.95, 0.99):
            v, e = _es(L_pct, conf)
            ve, ee = _es(L_eur, conf)
            # Error Montecarlo del ES por medias de lotes (si hay suficientes lotes).
            bs = [(_es(L_pct[res["batch"] == b], conf)[1]) for b in np.unique(res["batch"])]
            se = float(np.std(bs, ddof=1) / np.sqrt(len(bs))) if len(bs) >= 5 else np.nan
            out["risk"].append({"Horizonte": label, "Confianza": conf, "VaR (%)": v, "ES (%)": e, "VaR (€)": ve,
                                "ES (€)": ee, "Error MC del ES (%)": se})
    cum = res["U_final"] - 1
    out["ret"] = {"cum_mean": float(cum.mean()), "cum_median": float(np.median(cum)),
                  "twr_median": float(np.median(res["twr_ann"])), "twr_mean": float(np.mean(res["twr_ann"])),
                  "cagr_median_wealth": float((np.median(fin) / v0) ** (1 / res["years"]) - 1) if not res["flow"] else np.nan,
                  "irr_median": float(np.nanmedian(res["irr"])) if res["flow"] else np.nan}
    out["vol_median"] = float(np.median(res["vol"]))
    out["mdd_median"] = float(np.median(res["mdd"]))
    out["mdd_p5"] = float(np.quantile(res["mdd"], 0.05))
    rt = res["rec_time"][deep]
    out["rec_median"] = float(np.nanmedian(rt)) if deep.any() and np.isfinite(rt).any() else np.nan
    out["underwater_median"] = float(np.median(res["underwater"]))
    conv = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        m_ = max(100, int(N * frac))
        f = fin[:m_]
        L = loss_h[:m_]
        conv.append({"Simulaciones": m_, "Mediana": float(np.median(f)), "P5": float(np.quantile(f, 0.05)),
                     "P95": float(np.quantile(f, 0.95)), "Media": float(f.mean()),
                     "P(pérdida)": float(np.mean(f < inv[:m_])), "ES 95 % (%)": _es(L, 0.95)[1]})
    out["convergence"] = pd.DataFrame(conv)
    return out


# =============================================================================
# 6. Controles automáticos
# =============================================================================
def checks(model: dict, res: dict, w: np.ndarray, v0: float, seed: int) -> list[dict]:
    """Devuelve [{nombre, estado ('ok'|'aviso'|'error'), detalle}]. Un 'error' invalida los resultados."""
    out = []

    def add(name, ok, detail, severity="error"):
        out.append({"Control": name, "Estado": "ok" if ok else severity, "Detalle": detail})
    n = model["n"]
    cb = model["_check_batch"]
    # 1-2. Medias y volatilidades simuladas frente al modelo (errores estándar por trayectoria).
    if res["param_unc"]:
        out.append({"Control": "Momentos simulados frente al modelo", "Estado": "ok",
                    "Detalle": "No aplicable con incertidumbre de parámetros (cada lote usa parámetros distintos)."})
    m_mod, S_mod = model_moments(model if model["regimes"] is None else _with_occ(model, res))
    m_sim, S_sim = res["sim_moments"]["mean"], res["sim_moments"]["cov"]
    pmeans = res["sim_moments"]["path_means"]
    se_m = pmeans.std(0, ddof=1) / np.sqrt(len(pmeans))
    z = np.abs(m_sim - m_mod) / np.clip(se_m, 1e-15, None)
    add("Medias por periodo coherentes con el modelo", bool((z < 5).all()) or res["param_unc"],
        f"desviación máxima {z.max():.1f} errores estándar (umbral 5)")
    sd_mod, sd_sim = np.sqrt(np.diag(S_mod)), np.sqrt(np.diag(S_sim))
    rel = np.abs(sd_sim / sd_mod - 1)
    tol = 0.02 + 6 / np.sqrt(res["n_sims"])
    if model["method"] in ("t", "regime_t") and model["nu"] is not None and model["nu"] <= 4:
        tol = max(tol, 0.06)
    add("Volatilidades simuladas coherentes con el modelo", bool((rel < tol).all()) or res["param_unc"],
        f"diferencia relativa máxima {rel.max():.2%} (tolerancia {tol:.1%})")
    # 3. Correlaciones.
    if n > 1:
        dc = float(np.abs(_corr(S_sim) - _corr(S_mod)).max())
        add("Correlaciones entre activos preservadas", dc < 0.03 + 6 / np.sqrt(res["n_sims"]) or res["param_unc"],
            f"diferencia máxima {dc:.3f}")
    # 4. Matrices.
    mats = [model["S_star"]] + (model["regimes"]["S"] if model["regimes"] is not None else [])
    mins = [float(np.linalg.eigvalsh(M).min()) for M in mats]
    sym = all(np.allclose(M, M.T) for M in mats)
    add("Matrices de covarianzas válidas (simétricas y semidefinidas positivas)", sym and min(mins) > -1e-12,
        f"autovalor mínimo {min(mins):.2e}" + ("; ajustes registrados en las notas" if any("semidefinida" in x for x in model["notes"]) else ""))
    # 5-7. Valores no finitos, precios negativos, rentabilidades simples < −100 %.
    finite = all(np.isfinite(res[key]).all() for key in ("final", "U_final", "mdd", "vol")) and np.isfinite(cb["X"]).all()
    add("Sin valores NaN ni infinitos", finite, "patrimonio, índices y rentabilidades")
    add("Sin precios ni patrimonio negativos", bool((res["final"] >= 0).all() and (res["bands_W"] >= 0).all()),
        f"mínimo {res['final'].min():,.2f} €".replace(",", "X").replace(".", ",").replace("X", "."))
    simple_min = float(np.expm1(cb["X"]).min())
    add("Rentabilidades simples > −100 %", simple_min > -1, f"mínima en la muestra {simple_min:.2%}")
    # 8-10. Evolución, flujos y rebalanceo: implementación de referencia sobre las mismas rentabilidades.
    errs = [np.abs(reference_evolve(cb["X"][i], w, v0, cb["reb_every"], res["cost"], res["flow"], cb["flow_every"])
                   - cb["W"][i]).max() / max(v0, 1) for i in range(len(cb["X"]))]
    add("Capitalización compuesta y flujos correctos", max(errs) < 1e-9,
        f"diferencia máxima con la implementación de referencia {max(errs):.1e} (25 trayectorias)")
    ev = evolve(cb["X"][:5], w, v0, cb["reb_every"], res["cost"], 0, None, keep_assets=True)
    wt = ev["assets"] / np.clip(ev["assets"].sum(2, keepdims=True), 1e-300, None)
    if cb["reb_every"]:
        dates = np.arange(cb["reb_every"], cb["X"].shape[1] + 1, cb["reb_every"])
        dev = float(np.abs(wt[:, dates] - w).max()) if len(dates) else 0.0
        add("Rebalanceo a los pesos objetivo en las fechas previstas", dev < 1e-10, f"desviación máxima {dev:.1e}")
    else:
        drift = float(np.abs(wt[:, -1] - w).max())
        diverge = float(np.abs(np.diff(cb["X"][:5], axis=2)).max()) > 1e-12 if n > 1 else False
        add("Comprar y mantener: los pesos derivan con los precios", drift > 1e-6 or not diverge,
            f"desviación final de los pesos {drift:.2%}")
    if res["flow"] > 0:
        exp_flow = res["flow"] * (res["T"] // cb["flow_every"])
        ok_f = np.allclose(res["net_flows"], exp_flow)
        add("Aportaciones contabilizadas", ok_f, f"aportado por trayectoria {exp_flow:,.0f} €".replace(",", "."))
    elif res["flow"] < 0:
        ok_f = bool((res["net_flows"] <= 1e-9).all() and (res["net_flows"] >= res["flow"] * (res["T"] // cb["flow_every"]) - 1e-6).all())
        add("Retiradas contabilizadas (sin superar el patrimonio)", ok_f, "retiradas ≤ patrimonio disponible")
    # 11. Reproducibilidad.
    rng = np.random.default_rng([int(seed), 0])
    pdraw = param_uncertainty_draw(model, np.random.default_rng([int(seed), 0, 7])) if res["param_unc"] else None
    X2, _ = generate(model, min(BATCH, res["n_sims"]), res["T"], rng, pdraw)
    add("Resultados reproducibles con la misma semilla", bool(np.array_equal(X2[:25], cb["X"])), "regeneración del primer lote")
    # Regímenes: ocupación y transiciones simuladas frente al modelo.
    rg = model["regimes"]
    if rg is not None:
        occ_exp = expected_occupancy(rg["P"], rg["p0"], res["T"])
        op = res["regime_sim"]["occ_path"]
        se = op.std(0, ddof=1) / np.sqrt(len(op))
        zz = np.abs(res["regime_sim"]["occ"] - occ_exp) / np.clip(se, 1e-12, None)
        add("Frecuencia de regímenes coherente con la matriz de transición", bool((zz < 5).all()),
            f"desviación máxima {zz.max():.1f} errores estándar")
        tc = res["regime_sim"]["trans_counts"]
        Pm = res["regime_sim"]["trans"]
        se_p = np.sqrt(rg["P"] * (1 - rg["P"]) / np.clip(tc.sum(1, keepdims=True), 1, None))
        zp = np.abs(Pm - rg["P"]) / np.clip(se_p, 1e-6, None)
        add("Probabilidades de transición simuladas = estimadas", bool((zp[tc.sum(1) > 100] < 5).all()),
            f"desviación máxima {zp[tc.sum(1) > 100].max() if (tc.sum(1) > 100).any() else 0:.1f} errores estándar")
    # 12. Forma de la distribución frente al histórico (sin la media ni la escala: compara colas y asimetría).
    hist = model["R"] @ w
    sim = res["port_lr_sample"]
    if len(hist) >= 30 and len(sim) > 100:
        hz = (hist - hist.mean()) / hist.std(ddof=1)
        sz = (sim - sim.mean()) / sim.std(ddof=1)
        ks = stats.ks_2samp(hz, sz)
        add("Forma de la distribución simulada compatible con la histórica", ks.pvalue > 0.01,
            f"Kolmogorov-Smirnov sobre rentabilidades estandarizadas de la cartera: D = {ks.statistic:.3f}, "
            f"p = {ks.pvalue:.3f}", severity="aviso")
    return out


def _with_occ(model, res):
    m = dict(model)
    rg = dict(model["regimes"])
    rg["occ"] = expected_occupancy(rg["P"], rg["p0"], res["T"])
    m["regimes"] = rg
    return m


# =============================================================================
# 7. Validación histórica y robustez (bajo demanda)
# =============================================================================
def _hist_stats(Ur: np.ndarray, X: np.ndarray, port_lr: np.ndarray, k: int) -> dict:
    """Estadísticos de una trayectoria (histórica o simulada) para compararlas."""
    peak = np.maximum.accumulate(Ur)
    dd = Ur / peak - 1
    run, under = 0, 0
    for v in dd[1:]:
        run = run + 1 if v < -1e-12 else 0
        under = max(under, run)
    roll = pd.Series(port_lr).rolling(6).std().values
    hv = np.nan_to_num(roll > np.nanquantile(roll, 0.8))
    rl = [len(x) for x in "".join("1" if v else "0" for v in hv).split("0") if x]
    worst = np.argsort(port_lr)[: max(3, len(port_lr) // 10)]
    if X.shape[1] > 1:
        c = np.corrcoef(X[worst], rowvar=False)
        tail_c = float(c[np.triu_indices_from(c, 1)].mean())
    else:
        tail_c = np.nan
    return {"Meses/periodos negativos (%)": float((port_lr < 0).mean()), "Volatilidad anual": float(port_lr.std(ddof=1) * np.sqrt(k)),
            "Caída máxima": float(dd.min()), "Mayor periodo bajo el máximo (años)": under / k,
            "Duración media de alta volatilidad (periodos)": float(np.mean(rl)) if rl else 0.0,
            "Correlación media en el 10 % peor": tail_c}


def compare_with_history(model: dict, w: np.ndarray, reb: str, n_paths: int, seed: int,
                         R_hist: np.ndarray | None = None) -> pd.DataFrame:
    """Simula trayectorias de la misma longitud que el histórico (sin flujos) y sitúa cada estadístico histórico
    dentro de la distribución simulada (percentil). Fuera de [2,5 %, 97,5 %] → aviso."""
    k = model["k"]
    R = model["R"] if R_hist is None else R_hist
    T = len(R)
    reb_every = None if REB_STEPS[reb] is None else max(1, int(round(REB_STEPS[reb] * k)))
    evh = evolve(R[None], w, 1.0, reb_every, 0.0, 0, None)
    lr_h = np.diff(np.log(evh["U"][0]))
    hs = _hist_stats(evh["U"][0], R, lr_h, k)
    rng = np.random.default_rng([int(seed), 999])
    X, _ = generate(model, n_paths, T, rng)
    ev = evolve(X, w, 1.0, reb_every, 0.0, 0, None)
    rows = []
    sims = [_hist_stats(ev["U"][i], X[i], np.diff(np.log(ev["U"][i])), k) for i in range(n_paths)]
    for key, hv in hs.items():
        sv = np.array([s[key] for s in sims], float)
        sv = sv[np.isfinite(sv)]
        if not np.isfinite(hv) or len(sv) == 0:
            continue
        pctl = float((sv < hv).mean() + 0.5 * (sv == hv).mean())
        rows.append({"Estadístico": key, "Histórico": hv, "Simulado P5": float(np.quantile(sv, 0.05)),
                     "Simulado mediana": float(np.median(sv)), "Simulado P95": float(np.quantile(sv, 0.95)),
                     "Percentil del histórico": pctl, "Compatible": 0.025 <= pctl <= 0.975})
    return pd.DataFrame(rows)


def out_of_sample(R: np.ndarray, dates, k, proxy, w, reb, cfg, split: float = 0.7, n_paths: int = 3000) -> dict:
    """Calibra con el primer 70 % del periodo (anclado a las medias y volatilidades de ESE tramo, no a las de la
    aplicación, que usan todo el histórico) y comprueba dónde cae el tramo final real dentro de lo simulado.
    Una sola ventana de prueba: evidencia débil, se indica."""
    T = len(R)
    ntr = int(T * split)
    if ntr < 48 or T - ntr < 12:
        return {"ok": False, "msg": f"Datos insuficientes para una validación fuera de muestra (hacen falta ≥ 48 "
                                    f"periodos de calibración y ≥ 12 de prueba; hay {ntr} y {T - ntr})."}
    Rtr, Rte = R[:ntr], R[ntr:]
    lm, ls = Rtr.mean(0), Rtr.std(0, ddof=1)
    mu_s = np.exp(lm * k + ls ** 2 * k / 2) - 1
    pr = proxy[proxy.index <= dates[ntr - 1]] if proxy is not None and len(proxy) else None
    m = calibrate(Rtr, dates[:ntr], k, mu_s, ls * np.sqrt(k), np.corrcoef(Rtr, rowvar=False).reshape(R.shape[1], -1),
                  w, pr, dict(cfg, n_regimes=cfg.get("n_regimes", "Automático")))
    tab = compare_with_history(m, w, reb, n_paths, cfg.get("seed", 0) + 1, R_hist=Rte)
    reb_every = None if REB_STEPS[reb] is None else max(1, int(round(REB_STEPS[reb] * k)))
    rng = np.random.default_rng([cfg.get("seed", 0), 4242])
    X, _ = generate(m, n_paths, len(Rte), rng)
    ev = evolve(X, w, 1.0, reb_every, 0.0, 0, None)
    real = evolve(Rte[None], w, 1.0, reb_every, 0.0, 0, None)["U"][0, -1] - 1
    sim = ev["U"][:, -1] - 1
    return {"ok": True, "tab": tab, "real_cum": float(real), "pctl_cum": float((sim < real).mean()),
            "sim_p5": float(np.quantile(sim, 0.05)), "sim_p50": float(np.median(sim)), "sim_p95": float(np.quantile(sim, 0.95)),
            "train": (dates[0], dates[ntr - 1]), "test": (dates[ntr], dates[-1])}


def sensitivity(base_cfg: dict, R, dates, k, mu, sig, corr, w, proxy, v0, years, reb, cost, flow, flow_freq,
                n_paths: int = 20_000) -> pd.DataFrame:
    """Sensibilidad a ν, a la longitud del bloque, a la ventana histórica y a la semilla (mismo resto de supuestos)."""
    rows = []

    def run(label, cfg_over, R_=R, dates_=dates, proxy_=proxy, mu_=mu, sig_=sig, corr_=corr, seed=None):
        c = dict(base_cfg, **cfg_over)
        try:
            m = calibrate(R_, dates_, k, mu_, sig_, corr_, w, proxy_, c)
            r = simulate(m, w, v0, years, n_paths, reb, cost, flow, flow_freq, seed if seed is not None else c["seed"])
            s = summarize(r, v0)
            rows.append({"Variante": label, "Modelo usado": m["method"], "P5": s["pct"][5][0], "Mediana": s["pct"][50][0],
                         "P95": s["pct"][95][0], "P(pérdida)": s["p_loss"][0],
                         "ES 95 % horizonte": s["risk"][0]["ES (%)"], "Caída máx. mediana": s["mdd_median"]})
        except Exception as exc:                              # se informa, no se oculta
            rows.append({"Variante": label, "Modelo usado": f"error: {exc}"})
    dist = "regime" if base_cfg["method"].startswith("regime") else ""
    for nu in (3, 5, 8, 15):
        run(f"t con ν = {nu}", {"method": "regime_t" if dist else "t", "nu": nu})
    run("Normal (ν = ∞)", {"method": "regime_normal" if dist else "normal"})
    for L in (1, 3, 6, 12):
        run(f"Bootstrap por bloques L = {L}", {"method": "block" if L > 1 else "iid", "block": L})
    T = len(R)
    if T >= 96:
        h = T // 2
        for lab, sl in (("1.ª mitad del histórico", slice(0, h)), ("2.ª mitad del histórico", slice(h, T))):
            Rw = R[sl]
            lm, ls = Rw.mean(0), Rw.std(0, ddof=1)
            run(lab + " (parámetros de esa ventana)", {}, R_=Rw, dates_=dates[sl],
                proxy_=proxy[(proxy.index >= dates[sl][0]) & (proxy.index <= dates[sl][-1])] if proxy is not None else None,
                mu_=np.exp(lm * k + ls ** 2 * k / 2) - 1, sig_=ls * np.sqrt(k),
                corr_=np.corrcoef(Rw, rowvar=False).reshape(R.shape[1], -1))
    for sd in (1, 2, 3):
        run(f"Semilla {base_cfg['seed'] + sd}", {}, seed=base_cfg["seed"] + sd)
    return pd.DataFrame(rows)


# =============================================================================
# 8. Estrés histórico (no probabilístico)
# =============================================================================
def historical_stress(series: dict, names: dict, w: dict, regime_model: dict | None = None) -> list[dict]:
    """
    series: {sid: serie de precios en EUR con su histórico completo}. w: {sid: peso objetivo}.
    Para cada episodio:
      * Si todos los activos tienen datos → «Histórico (datos reales)»: comprar y mantener desde el máximo de
        referencia, valores diarios (o la frecuencia disponible, arrastrando el último precio como máximo 5 días).
      * Si faltan activos pero alguno tiene datos → «Aproximación»: cada activo sin datos se sustituye por
        β × (activo con datos más correlacionado), estimando β con rentabilidades semanales del periodo en que
        coinciden ambos. Se indica β y R²; la aproximación no incluye el riesgo específico (subestima la dispersión).
      * Si ningún activo tiene datos → sin reproducción histórica. Si hay modelo de regímenes con régimen de
        crisis, se ofrece un escenario SINTÉTICO: la duración del episodio con las rentabilidades del régimen de
        crisis estimado (etiquetado como tal).
    """
    out = []
    sids = list(w)
    weekly = {s: np.log(series[s].resample("W-FRI").last().dropna()).diff().dropna() for s in sids if len(series[s])}
    for name, d0, d1 in EPISODES:
        d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1)
        cal = pd.bdate_range(d0, d1)
        cov, miss = {}, []
        for s in sids:
            px = series[s]
            if len(px) and px.index.min() <= d0 + pd.Timedelta(days=7) and px.index.max() >= d1 - pd.Timedelta(days=7):
                v = px[px.index <= d1 + pd.Timedelta(days=7)].reindex(px.index.union(cal)).ffill(limit=7).reindex(cal)
                if v.notna().all():
                    cov[s] = v / v.iloc[0]
                    continue
            miss.append(s)
        row = {"Episodio": name, "Desde": d0, "Hasta": d1, "Tipo": "", "Nota": ""}
        if not cov:
            row["Tipo"] = "Sin datos"
            row["Nota"] = "Ningún activo de la cartera tiene datos en este periodo: no se reproduce."
            if regime_model is not None and regime_model.get("regimes") is not None:
                rg = regime_model["regimes"]
                if rg["K"] >= 2:
                    k = regime_model["k"]
                    Tn = max(1, int(round((d1 - d0).days / 365.25 * k)))
                    rng = np.random.default_rng(2024)
                    Z = rng.standard_normal((5000, Tn, regime_model["n"]))
                    X = rg["m"][0] + Z @ rg["L"][0].T
                    cum = np.exp(X.sum(1)) @ np.array([w[s] for s in sids]) - 1      # comprar y mantener
                    if float(np.median(cum)) >= 0:
                        row["Nota"] += (" No se construye un escenario sintético: el régimen más bajista del modelo no "
                                        "implica pérdidas para esta cartera, así que no representaría el episodio.")
                        out.append(row)
                        continue
                    row.update({"Tipo": "Sintético (régimen de crisis del modelo)",
                                "Nota": f"No es una reproducción histórica: {Tn} periodos con la distribución del régimen "
                                        f"«{rg['names'][0]}» estimado (normal multivariante, comprar y mantener).",
                                "Rentabilidad": float(np.median(cum)), "P5 sintético": float(np.quantile(cum, 0.05)),
                                "P95 sintético": float(np.quantile(cum, 0.95))})
            out.append(row)
            continue
        approx = []
        for s in miss:
            best = None
            for c in cov:
                if s not in weekly or c not in weekly:
                    continue
                j = pd.concat([weekly[s], weekly[c]], axis=1, join="inner").dropna()
                if len(j) < 52:
                    continue
                rho = j.corr().iat[0, 1]
                if best is None or abs(rho) > abs(best[1]):
                    beta = j.cov().iat[0, 1] / j.iloc[:, 1].var()
                    best = (c, rho, beta)
            if best is None:
                approx = None
                break
            c, rho, beta = best
            lr = np.log(cov[c]).diff().fillna(0)
            cov[s] = np.exp((beta * lr).cumsum())
            approx.append(f"{names[s]} ≈ {beta:.2f} × {names[c]} (R² = {rho ** 2:.2f})")
        if approx is None:
            row["Tipo"] = "Sin datos suficientes"
            row["Nota"] = "Faltan activos sin un sustituto con al menos un año de datos comunes."
            out.append(row)
            continue
        V = sum(w[s] * cov[s] for s in sids)
        dd = V / V.cummax() - 1
        row.update({"Tipo": "Histórico (datos reales)" if not approx else "Aproximación (activos sustituidos)",
                    "Nota": "; ".join(approx), "Rentabilidad": float(V.iloc[-1] - 1), "Caída máxima": float(dd.min()),
                    "path": V, "assets": {names[s]: float(cov[s].iloc[-1] - 1) for s in sids}})
        # Recuperación posterior con datos reales (si existen).
        if not approx:
            after = []
            for s in sids:
                px = series[s]
                a = px[px.index >= d1]
                after.append(a / a.iloc[0] * cov[s].iloc[-1] if len(a) else None)
            if all(a is not None for a in after):
                idx = after[0].index
                for a in after[1:]:
                    idx = idx.union(a.index)
                post = sum(w[s] * a.reindex(idx).ffill() for s, a in zip(sids, after)).dropna()
                rec = post[post >= 1.0]
                row["Recuperación"] = ((rec.index[0] - d1).days / 365.25) if len(rec) else np.nan
                row["Recuperado"] = bool(len(rec))
        out.append(row)
    return out