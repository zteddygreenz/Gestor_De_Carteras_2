# ============================================================
# CELDA 5B · Carteras guardadas, Sharpe/alfa/beta, comparativa y Montecarlo
# ============================================================
"""
extras.py — Ampliaciones de «Mi Cartera»:

* Carteras guardadas (hasta 5) en SQLite, para cargarlas o compararlas.
* Tipo sin riesgo del euro (BCE): EONIA hasta el 30/09/2019 y €STR desde el
  01/10/2019, o un tipo fijo introducido por el usuario.
* Ratio de Sharpe, beta y alfa de Jensen.
* Tabla comparativa de cartera(s) y benchmarks en un periodo común.
* Simulación de Montecarlo (10.000 trayectorias).

Convenciones de las métricas de riesgo
--------------------------------------
* Rentabilidades simples por periodo (diarias en días hábiles o semanales al
  cierre del viernes). Exceso = rentabilidad − tipo sin riesgo del mismo periodo.
* Tipo sin riesgo por periodo = tipo anual (%) × días naturales / 360 (convención
  ACT/360 del mercado monetario), aplicando el tipo vigente al inicio del periodo.
* Sharpe = media(exceso) / desviación típica(exceso) × √k   (k = 252 o 52).
* Beta = cov(exceso cartera, exceso benchmark) / var(exceso benchmark).
* Alfa de Jensen anualizada = [media(exceso cartera) − beta × media(exceso
  benchmark)] × k  (término independiente de la regresión del CAPM).
* Con datos diarios, mercados con horarios distintos (p. ej. EE. UU. y Europa)
  infraestiman la beta; la frecuencia semanal reduce ese sesgo.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import analytics as an
import benchmarks as bm
import config as cfg
import data_sources as ds

MAX_SAVED_PORTFOLIOS = 5
MC_SIMULATIONS = 10_000
PERIODS_PER_YEAR = {"D": 252, "W": 52}
MIN_OBS_RISK = {"D": 60, "W": 26}

RF_ESTR_SID = "RF:ESTR"
RF_EONIA_SID = "RF:EONIA"
ESTR_START = pd.Timestamp("2019-10-01")


# ---------------------------------------------------------------------------
# Carteras guardadas
# ---------------------------------------------------------------------------
def init_extras() -> None:
    with cfg.connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS saved_portfolios (
                           name        TEXT PRIMARY KEY,
                           created_utc TEXT,
                           assets_json TEXT NOT NULL)""")


def list_saved() -> pd.DataFrame:
    with cfg.connect() as con:
        df = pd.read_sql_query("SELECT name, created_utc, assets_json FROM saved_portfolios "
                               "ORDER BY created_utc", con)
    if df.empty:
        return pd.DataFrame(columns=["name", "created_utc", "n_assets", "composition"])
    df["n_assets"] = df["assets_json"].map(lambda j: len(json.loads(j)))
    df["composition"] = df["assets_json"].map(
        lambda j: ", ".join(f"{a['ticker']} {a['weight']:.1f}%" for a in json.loads(j)))
    return df.drop(columns="assets_json")


def get_saved(name: str) -> pd.DataFrame:
    with cfg.connect() as con:
        row = con.execute("SELECT assets_json FROM saved_portfolios WHERE name=?", (name,)).fetchone()
    if row is None:
        return pd.DataFrame(columns=cfg.PORTFOLIO_COLUMNS)
    return pd.DataFrame(json.loads(row[0]))


def save_portfolio(name: str, portfolio: pd.DataFrame) -> tuple[bool, str]:
    name = (name or "").strip()
    if not name:
        return False, "Escribe un nombre para la cartera."
    if portfolio.empty:
        return False, "La cartera actual está vacía."
    errs = an.validate_weights(pd.Series(portfolio["weight"].astype(float).values))
    if errs:
        return False, "No se guarda: " + " ".join(errs)
    saved = list_saved()
    exists = name in saved["name"].tolist()
    if not exists and len(saved) >= MAX_SAVED_PORTFOLIOS:
        return False, (f"Ya tienes {MAX_SAVED_PORTFOLIOS} carteras guardadas. Elimina una o "
                       "sobrescribe una existente usando el mismo nombre.")
    cols = ["series_id", "ticker", "name", "asset_type", "exchange", "currency", "weight", "source"]
    records = portfolio[cols].to_dict("records")
    for r in records:
        r["weight"] = float(r["weight"])
    with cfg.connect() as con:
        con.execute("INSERT OR REPLACE INTO saved_portfolios(name, created_utc, assets_json) VALUES (?,?,?)",
                    (name, cfg.utc_now_iso(), json.dumps(records, ensure_ascii=False)))
    cfg.persist_to_storage()
    return True, f"Cartera «{name}» {'actualizada' if exists else 'guardada'}."


def delete_saved(name: str) -> None:
    with cfg.connect() as con:
        con.execute("DELETE FROM saved_portfolios WHERE name=?", (name,))
    cfg.persist_to_storage()


def load_saved_into_current(name: str) -> tuple[bool, str]:
    assets = get_saved(name)
    if assets.empty:
        return False, f"No existe la cartera «{name}»."
    with cfg.connect() as con:
        con.execute("DELETE FROM portfolio_assets")
        for pos, r in enumerate(assets.to_dict("records")):
            con.execute("INSERT INTO portfolio_assets VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (r["series_id"], r["ticker"], r["name"], r["asset_type"], r["exchange"],
                         r["currency"], float(r["weight"]), r["source"], pos, cfg.utc_now_iso()))
    cfg.persist_to_storage()
    return True, f"Cartera «{name}» cargada como cartera actual."


# ---------------------------------------------------------------------------
# Tipo sin riesgo (BCE)
# ---------------------------------------------------------------------------
def _store_ecb_rate(sid: str, flow: str, key: str, name: str, incremental: bool) -> dict:
    now = cfg.utc_now_iso()
    stored = cfg.read_frame(sid)
    start = None
    if incremental and not stored.empty:
        start = (stored.index.max() - pd.Timedelta(days=cfg.OVERLAP_DAYS)).strftime("%Y-%m-%d")
    try:
        df = ds._ecb_get(flow, key, start)
        s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                      index=pd.to_datetime(df["TIME_PERIOD"])).dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if s.empty:
            raise ds.DataError("respuesta sin observaciones")
        if s.abs().max() > 25:       # control: es un tipo en %, no un índice
            raise ds.DataError("valores fuera de rango para un tipo de interés en %")
        frame = pd.DataFrame({"close": s, "adj_close": np.nan})
        frame.index.name = "date"
        prev_last = stored.index.max() if not stored.empty else None
        if start is None:
            cfg.replace_series(sid, frame)
        else:
            cfg.upsert_observations(sid, frame)
        fresh = int((s.index > prev_last).sum()) if prev_last is not None else len(s)
        first, last, _ = cfg.series_date_range(sid)
        msg = f"{fresh} observaciones nuevas. Última: {last}." if fresh else f"Sin novedades (última: {last})."
        cfg.upsert_meta(sid, kind="rf", source="BCE", ticker=f"{flow}.{key}", name=name, currency="EUR",
                        first_date=first, last_date=last, last_success_utc=now, last_attempt_utc=now,
                        status="ok" if fresh else "sin_novedades", message=msg)
        return {"series_id": sid, "ok": True, "status": "ok", "message": msg, "new_rows": fresh}
    except Exception as exc:
        if start is not None and "no existe o no tiene datos" in str(exc):
            cfg.upsert_meta(sid, last_attempt_utc=now, last_success_utc=now, status="sin_novedades",
                            message="Sin observaciones nuevas del BCE.")
            return {"series_id": sid, "ok": True, "status": "sin_novedades", "message": "Sin novedades.",
                    "new_rows": 0}
        msg = f"{name}: {exc}"
        cfg.upsert_meta(sid, kind="rf", source="BCE", ticker=f"{flow}.{key}", name=name,
                        last_attempt_utc=now, status="error", message=msg)
        return {"series_id": sid, "ok": False, "status": "error", "message": msg, "new_rows": 0}


def update_risk_free(force: bool = False) -> list[dict]:
    """€STR (diario, desde 01/10/2019) y EONIA (histórico, publicada hasta el 03/01/2022)."""
    results = []
    if force or not ds._recently_checked(RF_ESTR_SID):
        results.append(_store_ecb_rate(RF_ESTR_SID, "EST", "B.EU000A2X2A25.WT",
                                       "€STR (tipo a corto plazo del euro, BCE)", incremental=True))
    eonia = cfg.read_frame(RF_EONIA_SID)
    if eonia.empty or (force and (cfg.get_meta(RF_EONIA_SID) or {}).get("status") == "error"):
        # La EONIA dejó de publicarse: basta con descargarla una vez.
        results.append(_store_ecb_rate(RF_EONIA_SID, "EON", "D.EONIA_TO.RATE",
                                       "EONIA (histórico, BCE)", incremental=False))
    cfg.persist_to_storage()
    return results


def risk_free_rate_series() -> pd.Series:
    """Tipo anual en % por fecha: EONIA antes del 01/10/2019 y €STR desde entonces."""
    estr = cfg.read_frame(RF_ESTR_SID)["close"].dropna()
    eonia = cfg.read_frame(RF_EONIA_SID)["close"].dropna()
    parts = [eonia[eonia.index < ESTR_START], estr[estr.index >= ESTR_START]]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)


def rf_period_returns(index: pd.DatetimeIndex, mode: str, manual_rate_pct: float) -> tuple[pd.Series, str, list[str]]:
    """Rentabilidad sin riesgo de cada periodo (t-1, t] para las fechas de «index».
    mode: 'ecb' (EONIA/€STR) o 'manual' (tipo anual fijo)."""
    warnings: list[str] = []
    idx = pd.DatetimeIndex(index)
    days = pd.Series(idx, index=idx).diff().dt.days.fillna(0).values
    if mode == "manual":
        r = (1 + manual_rate_pct / 100) ** (days / 365.25) - 1
        return pd.Series(r, index=idx), f"Tipo fijo del {manual_rate_pct:.2f} % anual", warnings
    rates = risk_free_rate_series()
    if rates.empty:
        warnings.append("No hay datos del tipo sin riesgo del BCE: se usa el tipo fijo indicado "
                        f"({manual_rate_pct:.2f} %). Pulsa «Actualizar datos».")
        return rf_period_returns(idx, "manual", manual_rate_pct)[0], f"Tipo fijo del {manual_rate_pct:.2f} % (sin datos BCE)", warnings
    left = pd.DataFrame({"date": idx})
    right = rates.rename("rate").reset_index()
    right.columns = ["date", "rate"]
    merged = pd.merge_asof(left, right.sort_values("date"), on="date", direction="backward",
                           tolerance=pd.Timedelta(days=10))
    rate_prev = merged["rate"].shift(1)                 # tipo vigente al inicio del periodo
    missing = rate_prev.iloc[1:].isna().sum()
    if missing:
        warnings.append(f"{int(missing)} periodos sin tipo del BCE (la serie empieza el "
                        f"{rates.index.min():%d/%m/%Y}); en ellos se usa el tipo fijo de {manual_rate_pct:.2f} %.")
        rate_prev = rate_prev.fillna(manual_rate_pct)
    r = rate_prev.values / 100 * days / 360
    r[0] = 0.0
    return pd.Series(r, index=idx), "EONIA hasta 09/2019 y €STR desde 10/2019 (BCE, ACT/360)", warnings


# ---------------------------------------------------------------------------
# Métricas de riesgo
# ---------------------------------------------------------------------------
def _to_freq(values: pd.Series, freq: str) -> pd.Series:
    v = values.dropna()
    return v if freq == "D" else v.resample("W-FRI").last().dropna()


def risk_metrics(values: pd.Series, bench_values: pd.Series | None, rf_mode: str,
                 manual_rate_pct: float, freq: str = "D") -> dict:
    """Sharpe, beta y alfa de Jensen (anualizados). bench_values puede ser None."""
    out = {"sharpe": None, "beta": None, "alpha": None, "r2": None, "rf_annual": None,
           "rf_label": "—", "warnings": [], "n": 0}
    k = PERIODS_PER_YEAR[freq]
    v = _to_freq(values, freq)
    if len(v) < MIN_OBS_RISK[freq] + 1:
        out["warnings"].append(f"Menos de {MIN_OBS_RISK[freq]} observaciones "
                               f"{'diarias' if freq == 'D' else 'semanales'}: no se calculan Sharpe, beta ni alfa.")
        return out
    rf, label, w = rf_period_returns(v.index, rf_mode, manual_rate_pct)
    out["warnings"] += w
    out["rf_label"] = label
    rp = v.pct_change()
    ex_p = (rp - rf).iloc[1:]
    out["n"] = len(ex_p)
    years = (v.index[-1] - v.index[0]).days / 365.25
    out["rf_annual"] = float((1 + rf.iloc[1:]).prod() ** (1 / years) - 1) if years > 0 else None
    sd = ex_p.std(ddof=1)
    if sd and np.isfinite(sd) and sd > 0:
        out["sharpe"] = float(ex_p.mean() / sd * np.sqrt(k))
    if bench_values is not None and not bench_values.dropna().empty:
        b = _to_freq(bench_values, freq).reindex(v.index)
        ex_b = (b.pct_change() - rf).iloc[1:]
        both = pd.concat([ex_p, ex_b], axis=1).dropna()
        if len(both) >= MIN_OBS_RISK[freq]:
            var_b = both.iloc[:, 1].var(ddof=1)
            if var_b > 0:
                beta = both.iloc[:, 0].cov(both.iloc[:, 1]) / var_b
                out["beta"] = float(beta)
                out["alpha"] = float((both.iloc[:, 0].mean() - beta * both.iloc[:, 1].mean()) * k)
                corr = both.iloc[:, 0].corr(both.iloc[:, 1])
                out["r2"] = float(corr ** 2) if np.isfinite(corr) else None
        else:
            out["warnings"].append("Periodo común insuficiente con el benchmark para beta y alfa.")
    return out


# ---------------------------------------------------------------------------
# Comparativa
# ---------------------------------------------------------------------------
def common_window(series: dict[str, pd.Series]) -> tuple[pd.Timestamp | None, pd.Timestamp | None, str | None, str | None]:
    """Periodo común: el inicio más tardío y el final más temprano de todas las series."""
    starts = {k: s.dropna().index.min() for k, s in series.items() if not s.dropna().empty}
    ends = {k: s.dropna().index.max() for k, s in series.items() if not s.dropna().empty}
    if not starts:
        return None, None, None, None
    k_start = max(starts, key=starts.get)
    k_end = min(ends, key=ends.get)
    return starts[k_start], ends[k_end], k_start, k_end


def comparison_table(series: dict[str, pd.Series], kinds: dict[str, str], ref_name: str | None,
                     rf_mode: str, manual_rate_pct: float, freq: str, inflation: float | None) -> pd.DataFrame:
    """Una fila por serie (ya alineadas en el mismo periodo). Valores en fracción (0,05 = 5 %)."""
    rows = []
    ref = series.get(ref_name) if ref_name else None
    for name, s in series.items():
        m = an.compute_metrics(s)
        r = risk_metrics(s, ref if (ref is not None and name != ref_name) else (s if name == ref_name else None),
                         rf_mode, manual_rate_pct, freq)
        rows.append({
            "Serie": name, "Tipo": kinds.get(name, ""),
            "Rent. acumulada": m["cum_return"], "Rent. anualizada": m["cagr"],
            "Volatilidad": m["volatility"], "Máx. caída": m["max_drawdown"],
            "Rent. real": bm.real_return(m["cum_return"], inflation),
            "Sharpe": r["sharpe"], "Beta": r["beta"], "Alfa Jensen (anual)": r["alpha"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Montecarlo
# ---------------------------------------------------------------------------
def monte_carlo(values: pd.Series, years: int, initial: float, monthly_contribution: float,
                method: str = "bootstrap", n_sims: int = MC_SIMULATIONS, seed: int | None = 42) -> dict:
    """Simula el valor de la cartera mes a mes.
    * 'bootstrap': cada mes suma 21 rentabilidades logarítmicas diarias extraídas al azar
      (con reemplazo) del histórico del periodo analizado.
    * 'normal': rentabilidad logarítmica mensual ~ Normal(21·μ, √21·σ) con μ y σ diarias
      del histórico (movimiento browniano geométrico).
    La aportación se suma al final de cada mes. Supone que el comportamiento pasado de la
    cartera (con su deriva de pesos) se repite: no es una previsión."""
    v = values.dropna()
    logret = np.log(v / v.shift(1)).dropna().values
    if len(logret) < 60:
        raise ValueError("Se necesitan al menos 60 rentabilidades diarias para simular.")
    rng = np.random.default_rng(seed)
    months = int(years * 12)
    mu_d, sd_d = float(logret.mean()), float(logret.std(ddof=1))
    paths_pct = np.empty((months + 1, 5))
    mean_path = np.empty(months + 1)
    contributed = np.empty(months + 1)
    val = np.full(n_sims, float(initial))
    pcts = [5, 25, 50, 75, 95]
    paths_pct[0] = initial
    mean_path[0] = initial
    contributed[0] = initial
    min_val = val.copy()
    for m in range(1, months + 1):
        if method == "bootstrap":
            idx = rng.integers(0, len(logret), size=(n_sims, 21))
            step = logret[idx].sum(axis=1)
        else:
            step = rng.normal(21 * mu_d, np.sqrt(21) * sd_d, size=n_sims)
        val = val * np.exp(step) + monthly_contribution
        min_val = np.minimum(min_val, val)
        paths_pct[m] = np.percentile(val, pcts)
        mean_path[m] = val.mean()
        contributed[m] = contributed[m - 1] + monthly_contribution
    return {"months": np.arange(months + 1), "percentiles": paths_pct, "mean": mean_path,
            "contributed": contributed, "final": val, "min_val": min_val,
            "mu_annual": mu_d * 252, "sigma_annual": sd_d * np.sqrt(252), "n_hist": len(logret),
            "hist_start": v.index[0], "hist_end": v.index[-1]}