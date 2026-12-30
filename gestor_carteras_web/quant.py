# ============================================================
# CELDA 5C · Motor cuantitativo: CAPM, Markowitz, VaR y Montecarlo
# ============================================================
"""
quant.py — Motor cuantitativo de «Mi Cartera» (sin interfaz).

Contenido
---------
* Series de precios por activo, con prioridad opcional a los CSV adjuntados.
* Matriz de rendimientos multiactivo (diaria, semanal o mensual) en EUR.
* Tipos a 10 años: Treasury de EE. UU. (FRED DGS10; respaldo Yahoo ^TNX) y Bund
  alemán (BCE, IRS.M.DE.L.L40.CI.0000.EUR.N.Z: tipo a largo plazo de Alemania).
* CAPM: E(ri) = rf + β·[E(rm) − rf].
* Correlaciones históricas y editables (con corrección a matriz semidefinida positiva).
* Optimización de Markowitz con pesos mínimos/máximos y restricciones de grupo.
* VaR paramétrico: VaR = V · Z · σ · √t.
* Montecarlo multivariante (bootstrap por bloques, normal o t de Student) con
  correlaciones entre activos, comprar y mantener o reequilibrio periódico.

Convenciones
------------
* Rendimientos simples r = P_t/P_{t-1} − 1; logarítmicos l = ln(1 + r).
* Anualización: k = 252 (diaria), 52 (semanal), 12 (mensual).
* Volatilidades y correlaciones para Markowitz: rendimientos simples en EUR
  (incluyen el riesgo de divisa, porque la cartera se mide en euros).
* Beta: β = Cov(x, y) / Var(y), con Cov(x, y) = ρ·σx·σy y σ poblacional; rendimientos simples en la
  divisa local del activo (x) y del benchmark elegido (y), para todos los tipos de activo.
* E(rm) con prima: rf del activo + prima, de modo que E(rm) − rf es siempre la prima de mercado.
* E(ri) por CAPM se expresa en la divisa del mercado; no se modeliza una variación
  esperada del tipo de cambio (supuesto: deriva cero de la divisa).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

import analytics as an
import config as cfg
import data_sources as ds

PERIODS = {"D": 252, "W": 52, "M": 12}
FREQ_LABELS = {"D": "Diaria", "W": "Semanal", "M": "Mensual"}
OVERRIDE_PREFIX = "CSVH:"

UST_SID, BUND_SID = "Y:UST10Y", "Y:BUND10Y"
YIELD_NAMES = {UST_SID: "US 10Y Treasury", BUND_SID: "Bund alemán 10 años"}

Z_SCORES = {0.99: 2.326, 0.95: 1.645, 0.90: 1.282}


def init() -> None:
    """Nada que crear: las series se guardan en las tablas existentes."""
    return None


# ---------------------------------------------------------------------------
# CSV adjuntados por el usuario (sustituyen al histórico de un activo)
# ---------------------------------------------------------------------------
def override_sid(series_id: str) -> str:
    return OVERRIDE_PREFIX + series_id


def has_override(series_id: str) -> bool:
    return cfg.series_date_range(override_sid(series_id))[2] > 1


def store_override(series_id: str, frame: pd.DataFrame, currency: str, is_total_return: bool,
                   filename: str, asset_name: str) -> str:
    ccy, divisor = ds.normalize_currency(currency)
    sid = override_sid(series_id)
    cfg.replace_series(sid, frame)
    first, last, n = cfg.series_date_range(sid)
    now = cfg.utc_now_iso()
    cfg.upsert_meta(sid, kind="override", source="CSV", ticker=filename, name=f"{asset_name} (CSV)",
                    currency=ccy, raw_currency=currency, price_divisor=divisor,
                    is_total_return=int(bool(is_total_return)), first_date=first, last_date=last,
                    last_success_utc=now, last_attempt_utc=now, status="ok",
                    message=f"CSV «{filename}» para {series_id}: {n} observaciones ({first} a {last}).")
    cfg.persist_to_storage()
    return sid


def list_overrides() -> pd.DataFrame:
    m = cfg.all_meta(["override"])
    return m[["series_id", "name", "ticker", "currency", "first_date", "last_date", "is_total_return"]] \
        if not m.empty else pd.DataFrame(columns=["series_id", "name", "ticker", "currency", "first_date",
                                                  "last_date", "is_total_return"])


def delete_override(sid: str) -> None:
    cfg.delete_series(sid)
    cfg.persist_to_storage()


def guess_asset_for_file(filename: str, assets: pd.DataFrame) -> int:
    """Índice del activo cuyo ticker o nombre aparece en el nombre del archivo (o 0)."""
    f = filename.lower()
    for i, r in enumerate(assets.itertuples()):
        tk = str(r.ticker).lower().replace("^", "")
        if tk and tk in f:
            return i
    for i, r in enumerate(assets.itertuples()):
        words = [w for w in str(r.name).lower().split() if len(w) > 3]
        if any(w in f for w in words):
            return i
    return 0


# ---------------------------------------------------------------------------
# Series de precios
# ---------------------------------------------------------------------------
def price_eur(series_id: str, fx_pref: str, use_override: bool) -> tuple[pd.Series, str, list[str]]:
    """Precio (rentabilidad total si es posible) en EUR. Devuelve (serie, fuente, avisos)."""
    if use_override and has_override(series_id):
        s, info, w = an.get_series_in_eur(override_sid(series_id), fx_pref)
        return s, "CSV adjuntado", w
    s, info, w = an.get_series_in_eur(series_id, fx_pref)
    return s, (cfg.get_meta(series_id) or {}).get("source") or "—", w


def price_local(series_id: str, use_override: bool) -> pd.Series:
    """Precio en la divisa original (ajustado si existe), para calcular betas."""
    sid = override_sid(series_id) if (use_override and has_override(series_id)) else series_id
    fr = cfg.read_frame(sid)
    if fr.empty:
        return pd.Series(dtype=float)
    meta = cfg.get_meta(sid) or {}
    adj_ok = fr["adj_close"].notna().sum() >= 0.95 * len(fr)
    s = (fr["adj_close"].fillna(fr["close"]) if adj_ok else fr["close"]).dropna()
    return s / float(meta.get("price_divisor") or 1.0)


def _resample(prices: pd.DataFrame, freq: str) -> pd.DataFrame:
    if freq == "D":
        return prices
    rule = "W-FRI" if freq == "W" else "ME"
    return prices.resample(rule).last()


@dataclass
class ReturnsData:
    ok: bool
    simple: pd.DataFrame = field(default_factory=pd.DataFrame)
    log: pd.DataFrame = field(default_factory=pd.DataFrame)
    prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    names: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    freq: str = "W"
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def returns_matrix(assets: pd.DataFrame, start, end, fx_pref: str, freq: str,
                   use_override: bool = True) -> ReturnsData:
    """assets: columnas series_id y name. Periodo común a todos los activos (sin inventar precios)."""
    out = ReturnsData(ok=False, freq=freq)
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    cols = {}
    for r in assets.itertuples():
        s, src, w = price_eur(r.series_id, fx_pref, use_override)
        out.warnings += w
        out.names[r.series_id] = r.name
        out.sources[r.series_id] = src
        if s.empty:
            out.errors.append(f"{r.name}: sin datos en euros. Actualiza los datos o adjunta un CSV.")
            continue
        cal = an.to_business_calendar(s, s0, e0)
        if cal.dropna().empty:
            out.errors.append(f"{r.name}: sin datos entre {s0:%d/%m/%Y} y {e0:%d/%m/%Y}.")
            continue
        cols[r.series_id] = cal
    if out.errors:
        return out
    prices = pd.DataFrame(cols).dropna()
    if prices.empty:
        out.errors.append("Los activos no tienen fechas comunes en el periodo elegido.")
        return out
    prices = _resample(prices, freq).dropna()
    simple = prices.pct_change().dropna()
    min_obs = {"D": 120, "W": 52, "M": 24}[freq]
    if len(simple) < min_obs:
        out.errors.append(f"Solo hay {len(simple)} rendimientos {FREQ_LABELS[freq].lower()}es comunes; "
                          f"se necesitan al menos {min_obs}. Amplía el periodo o cambia la frecuencia.")
        return out
    flat = [out.names[c] for c in simple.columns if simple[c].std(ddof=1) <= 1e-12]
    if flat:
        out.errors.append("Precio sin variaciones en el periodo (no se puede estimar riesgo ni correlación): "
                          + ", ".join(flat) + ".")
        return out
    out.ok = True
    out.prices, out.simple, out.log = prices, simple, np.log1p(simple)
    out.start, out.end = prices.index[0], prices.index[-1]
    return out


# ---------------------------------------------------------------------------
# Tipos sin riesgo a 10 años
# ---------------------------------------------------------------------------
def _store_yield(sid: str, s: pd.Series, source: str, ticker: str) -> None:
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    cfg.replace_series(sid, pd.DataFrame({"close": s, "adj_close": np.nan}))
    first, last, _ = cfg.series_date_range(sid)
    now = cfg.utc_now_iso()
    cfg.upsert_meta(sid, kind="yield", source=source, ticker=ticker, name=YIELD_NAMES[sid], currency="",
                    first_date=first, last_date=last, last_success_utc=now, last_attempt_utc=now,
                    status="ok", message=f"Último dato: {s.iloc[-1]:.2f} % ({last}).")


def _fetch_fred_dgs10() -> pd.Series:
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "DGS10"},
                     timeout=40, headers=ds.HTTP_HEADERS)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna()


def update_yields(force: bool = False) -> list[dict]:
    results = []
    now = cfg.utc_now_iso()
    if force or not ds._recently_checked(UST_SID):
        try:
            _store_yield(UST_SID, _fetch_fred_dgs10(), "FRED (Reserva Federal de St. Louis)", "DGS10")
            results.append({"series_id": UST_SID, "ok": True, "status": "ok", "message": "FRED DGS10", "new_rows": 0})
        except Exception as exc_fred:
            try:
                frame, _ = ds._yahoo_download("^TNX", None)
                frame, _ = ds._clean_price_frame(frame)
                s = frame["close"].dropna()
                if s.tail(250).median() > 20:      # escala antigua (×10)
                    s = s / 10
                _store_yield(UST_SID, s, "Yahoo Finance", "^TNX")
                results.append({"series_id": UST_SID, "ok": True, "status": "ok", "message": "Yahoo ^TNX",
                                "new_rows": 0})
            except Exception as exc_y:
                msg = f"Treasury 10 años: FRED ({exc_fred}) y Yahoo ({exc_y}) no disponibles."
                cfg.upsert_meta(UST_SID, kind="yield", name=YIELD_NAMES[UST_SID], last_attempt_utc=now,
                                status="error", message=msg)
                results.append({"series_id": UST_SID, "ok": False, "status": "error", "message": msg,
                                "new_rows": 0})
    if force or not ds._recently_checked(BUND_SID):
        try:
            df = ds._ecb_get("IRS", "M.DE.L.L40.CI.0000.EUR.N.Z")
            s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                          index=[ds._parse_period(p) for p in df["TIME_PERIOD"]])
            _store_yield(BUND_SID, s, "BCE (tipo a largo plazo de Alemania, mensual)", "IRS.M.DE.L.L40.CI.0000.EUR.N.Z")
            results.append({"series_id": BUND_SID, "ok": True, "status": "ok", "message": "BCE IRS DE",
                            "new_rows": 0})
        except Exception as exc:
            msg = f"Bund 10 años (BCE): {exc}"
            cfg.upsert_meta(BUND_SID, kind="yield", name=YIELD_NAMES[BUND_SID], last_attempt_utc=now,
                            status="error", message=msg)
            results.append({"series_id": BUND_SID, "ok": False, "status": "error", "message": msg, "new_rows": 0})
    cfg.persist_to_storage()
    return results


def latest_yield(sid: str) -> tuple[float | None, str]:
    s = cfg.read_frame(sid)["close"].dropna()
    if s.empty:
        return None, "sin datos"
    meta = cfg.get_meta(sid) or {}
    return float(s.iloc[-1]), f"{meta.get('source', '—')} · {s.index[-1]:%m/%Y}"


# ---------------------------------------------------------------------------
# CAPM
# ---------------------------------------------------------------------------
# Benchmark (mercado de referencia) para las betas: cualquiera de las series de Yahoo Finance
# definidas en benchmarks.py, o «Otros»: una serie propia aportada en CSV (precios o rendimientos).
OTHER_BENCH_ID = "__otros__"
OTHER_BENCH_LABEL = "Otros"
CUSTOM_BENCH_PREFIX = "CSVB:"
RETURN_UNITS = {"pct": "Rendimientos en %", "frac": "Rendimientos en tanto por uno"}
RETURN_CANDIDATES = ["rendimiento", "rendimientos", "rentabilidad", "return", "returns", "retorno",
                     "variacion", "variación", "var", "%", "cambio"]


def beta_benchmark_options() -> list[dict]:
    """Series con ticker de Yahoo Finance de los benchmarks de la aplicación + «Otros» al final."""
    import benchmarks as bm
    out = []
    for key, b in bm.BENCHMARKS.items():
        if key == bm.IPC_KEY:
            continue
        for v in b["variants"]:
            if v.get("ticker"):
                out.append({"id": v["ticker"], "label": f"{b['name']} · {v['label']}",
                            "series_id": f"YF:{v['ticker']}", "ticker": v["ticker"]})
    out.append({"id": OTHER_BENCH_ID, "label": OTHER_BENCH_LABEL, "series_id": None, "ticker": None})
    return out


def custom_bench_sid(name: str) -> str:
    return CUSTOM_BENCH_PREFIX + ds.slugify(name)


def custom_bench_status(name: str) -> dict:
    sid = custom_bench_sid(name)
    first, last, n = cfg.series_date_range(sid)
    meta = cfg.get_meta(sid) or {}
    return {"series_id": sid, "available": n > 1, "first": first, "last": last, "n": n,
            "message": meta.get("message")}


def parse_returns_csv(content: bytes, unit: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Lee un CSV de fechas y rendimientos periódicos y lo convierte en un índice (base 100).
    unit: 'pct' (1,25 = 1,25 %) o 'frac' (0,0125 = 1,25 %). Devuelve (frame, avisos, errores)."""
    warnings, errors = [], []
    text = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None or not text.strip():
        return pd.DataFrame(), warnings, ["El archivo está vacío o no es texto."]
    try:
        raw = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    except Exception as exc:
        return pd.DataFrame(), warnings, [f"No se pudo leer el CSV: {exc}"]
    cols = {c: str(c).strip().lower() for c in raw.columns}
    date_col = next((c for c, l in cols.items() if l in ds.DATE_CANDIDATES), None)
    ret_col = next((c for c, l in cols.items() if any(k in l for k in RETURN_CANDIDATES) and c != date_col), None)
    if date_col is None and len(raw.columns) == 2:
        date_col = raw.columns[0]
        warnings.append(f"Se interpreta la columna «{date_col}» como fecha.")
    if ret_col is None and len(raw.columns) == 2:
        ret_col = raw.columns[1]
        warnings.append(f"Se interpreta la columna «{ret_col}» como rendimiento.")
    if date_col is None or ret_col is None:
        return pd.DataFrame(), warnings, [
            "No se identifican las columnas. Usa encabezados como «fecha» y «rendimiento» "
            f"(columnas encontradas: {', '.join(map(str, raw.columns))})."]
    dates_txt = raw[date_col].astype(str).str.strip()
    iso = dates_txt.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.8
    dates = pd.to_datetime(dates_txt, errors="coerce", format="%Y-%m-%d" if iso else None, dayfirst=not iso)
    if not iso:
        warnings.append("Fechas interpretadas en formato día/mes/año.")
    r = ds._parse_number(raw[ret_col].astype(str).str.replace("%", "", regex=False))
    if unit == "pct":
        r = r / 100
    s = pd.Series(r.values, index=dates)
    bad = int(s.index.isna().sum() + s.isna().sum())
    s = s[s.index.notna()].dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    new_idx, note = ds.align_period_dates(s.index)
    if note:
        s.index = new_idx
        s = s[~s.index.duplicated(keep="last")]
        warnings.append(note)
    if bad:
        warnings.append(f"{bad} filas con fecha o rendimiento no válidos descartadas.")
    if (s <= -1).any():
        return pd.DataFrame(), warnings, ["Hay rendimientos iguales o inferiores a −100 %: revisa si el archivo "
                                          "está en % o en tanto por uno."]
    if len(s) < 2:
        return pd.DataFrame(), warnings, ["El archivo debe contener al menos dos rendimientos válidos."]
    if s.abs().median() > 0.2:
        warnings.append("Los rendimientos parecen muy grandes: comprueba si el archivo está en % o en tanto por uno.")
    # Índice: base 100 una fecha antes del primer rendimiento (separación típica entre fechas).
    step = pd.Series(s.index).diff().median()
    base_date = s.index[0] - (step if pd.notna(step) else pd.Timedelta(days=1))
    level = pd.concat([pd.Series([100.0], index=[base_date]), 100 * (1 + s).cumprod()])
    warnings.append(f"{len(s)} rendimientos convertidos en un índice base 100.")
    return pd.DataFrame({"close": level.values, "adj_close": np.nan}, index=pd.DatetimeIndex(level.index)), warnings, errors


def store_custom_benchmark(name: str, frame: pd.DataFrame, currency: str, filename: str) -> str:
    """Guarda la serie del benchmark «Otros» en la base de datos (queda para la próxima vez)."""
    ccy, divisor = ds.normalize_currency(currency or "EUR")
    sid = custom_bench_sid(name)
    cfg.replace_series(sid, frame)
    first, last, n = cfg.series_date_range(sid)
    now = cfg.utc_now_iso()
    cfg.upsert_meta(sid, kind="benchmark", source="CSV (betas)", ticker=filename, name=name.strip(),
                    currency=ccy, raw_currency=currency, price_divisor=divisor, is_total_return=1,
                    first_date=first, last_date=last, last_success_utc=now, last_attempt_utc=now, status="ok",
                    message=f"CSV «{filename}» para el benchmark de las betas «{name.strip()}»: "
                            f"{n} observaciones ({first} a {last}).")
    cfg.persist_to_storage()
    return sid


def ensure_market_series(index_ticker: str) -> tuple[bool, str]:
    sid = f"YF:{index_ticker}"
    if cfg.series_date_range(sid)[2] > 1:
        return True, ""
    res = ds.update_yahoo_series(index_ticker, kind="benchmark")
    return res["ok"], res["message"]


def default_rf_sid(currency: str) -> str:
    return UST_SID if currency == "USD" else BUND_SID


def _aligned_returns(asset_local: pd.Series, market_local: pd.Series, start, end, freq: str) -> pd.DataFrame:
    """Rendimientos simples del activo (x) y del benchmark (y) en las mismas fechas y frecuencia.
    Cada serie se lleva a la frecuencia elegida con su último dato del periodo; solo se usan los periodos
    con dato en ambas, de modo que cada rendimiento cubre exactamente el mismo intervalo en las dos series."""
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    a = asset_local[(asset_local.index >= s0) & (asset_local.index <= e0)].dropna()
    m = market_local[(market_local.index >= s0) & (market_local.index <= e0)].dropna()
    if freq != "D":
        rule = "W-FRI" if freq == "W" else "ME"
        a, m = a.resample(rule).last(), m.resample(rule).last()
    df = pd.concat([a.rename("x"), m.rename("y")], axis=1).dropna()
    return df.pct_change().dropna()


def estimate_beta(asset_local: pd.Series, market_local: pd.Series, start, end, freq: str) -> dict:
    """β = Cov(x, y) / Var(y), con Cov(x, y) = ρxy · σx · σy.
    σ: desviación típica poblacional, σ² = Σ(xi − μ)² / N. ρxy: coeficiente de correlación.
    x: rendimientos del activo; y: rendimientos del benchmark."""
    r = _aligned_returns(asset_local, market_local, start, end, freq)
    n = len(r)
    out = {"beta": None, "rho": None, "sx": None, "sy": None, "cov": None, "n": n, "ppy": PERIODS[freq]}
    if n > 1:   # periodos por año reales (p. ej. un benchmark mensual con frecuencia semanal → 12)
        gap = pd.Series(r.index).diff().dt.days.median()
        out["ppy"] = PERIODS[freq] if not gap or gap <= {"D": 4, "W": 9, "M": 40}[freq] else 365.25 / gap
    if n < {"D": 120, "W": 52, "M": 24}[freq]:
        return out
    x, y = r["x"].values, r["y"].values
    sx = float(np.sqrt(np.sum((x - x.mean()) ** 2) / n))       # σx (poblacional)
    sy = float(np.sqrt(np.sum((y - y.mean()) ** 2) / n))       # σy (poblacional)
    if sx <= 0 or sy <= 0:
        return out
    rho = float(np.sum((x - x.mean()) * (y - y.mean())) / n / (sx * sy))   # ρxy
    cov = rho * sx * sy                                          # Cov(x, y) = ρxy · σx · σy
    var_y = sy ** 2                                              # Var(y) = σy²
    out.update(beta=cov / var_y, rho=rho, sx=sx, sy=sy, cov=cov)
    return out


def market_hist_return(series_id: str, start, end) -> float | None:
    s = price_local(series_id, use_override=False)
    s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
    if len(s) < 2:
        return None
    years = (s.index[-1] - s.index[0]).days / 365.25
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1) if years >= 1 else None


def capm_table(assets: pd.DataFrame, rd: ReturnsData, start, end, freq: str, use_override: bool,
               erm_mode: str, erp: float, bench: dict) -> tuple[pd.DataFrame, list[str]]:
    """Tabla por activo con rf, β, E(rm), E(ri) y volatilidad. Valores en fracción anual.
    bench: {'label', 'series_id', 'ticker'} del benchmark elegido para todas las betas.
    E(rm) con prima: rf del propio activo + prima, de modo que E(rm) − rf = prima de riesgo de mercado."""
    warnings = []
    k = PERIODS[freq]
    bench_ok, bench_sid = False, bench.get("series_id")
    if bench.get("ticker"):
        bench_ok, msg_b = ensure_market_series(bench["ticker"])
        if not bench_ok:
            warnings.append(f"Benchmark «{bench['label']}» no disponible ({msg_b}).")
    elif bench_sid:
        bench_ok = cfg.series_date_range(bench_sid)[2] > 1
        if not bench_ok:
            warnings.append(f"El benchmark «{bench['label']}» no tiene datos: adjunta su CSV en el bloque 8.")
    else:
        warnings.append("Escribe el nombre del benchmark «Otros» y adjunta su CSV en el bloque 8.")
    market = price_local(bench_sid, False) if bench_ok else pd.Series(dtype=float)
    erm_hist = market_hist_return(bench_sid, start, end) if (bench_ok and erm_mode == "historica") else None
    if erm_mode == "historica" and erm_hist is None:
        warnings.append(f"«{bench['label']}»: sin rentabilidad histórica de al menos un año; se usa rf + prima.")
    rows = []
    for r in assets.itertuples():
        meta = cfg.get_meta(r.series_id) or {}
        ccy = meta.get("currency") or r.currency or "EUR"
        asset_type = r.asset_type or meta.get("asset_type") or ""
        rf_sid = default_rf_sid(ccy)
        rf, _ = latest_yield(rf_sid)
        rf = rf / 100 if rf is not None else None
        b = estimate_beta(price_local(r.series_id, use_override), market, start, end, freq) if bench_ok \
            else {"beta": None, "rho": None, "sx": None, "sy": None, "n": 0}
        beta = b["beta"]
        if beta is None:
            if bench_ok:
                warnings.append(f"{r.name}: beta no estimable ({b['n']} rendimientos comunes con el benchmark); "
                                "se usa 1,0. Puedes escribirla en la tabla.")
            beta = 1.0
        erm = erm_hist if erm_hist is not None else (None if rf is None else rf + erp)
        vol = float(rd.simple[r.series_id].std(ddof=1) * np.sqrt(k)) if rd.ok and r.series_id in rd.simple else None
        ann = np.sqrt(b.get("ppy") or k)
        rows.append({"series_id": r.series_id, "Activo": r.name, "Ticker": r.ticker, "Tipo": asset_type,
                     "Divisa": ccy, "Benchmark (β)": bench["label"], "Tipo sin riesgo": YIELD_NAMES[rf_sid],
                     "rf (%)": None if rf is None else rf * 100,
                     "ρ con benchmark": b["rho"],
                     "σ activo (%)": None if b["sx"] is None else b["sx"] * ann * 100,
                     "σ benchmark (%)": None if b["sy"] is None else b["sy"] * ann * 100,
                     "Beta": beta,
                     "E(rm) (%)": None if erm is None else erm * 100,
                     "Volatilidad (%)": None if vol is None else vol * 100})
    df = pd.DataFrame(rows)
    if df["rf (%)"].isna().any():
        warnings.append("Falta algún tipo a 10 años: pulsa «Actualizar datos» o escríbelo en la tabla.")
    return df, warnings


def capm_expected(df: pd.DataFrame) -> pd.Series:
    rf = df["rf (%)"].astype(float) / 100
    return rf + df["Beta"].astype(float) * (df["E(rm) (%)"].astype(float) / 100 - rf)


# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
def nearest_psd_corr(c: np.ndarray) -> tuple[np.ndarray, bool]:
    """Matriz de correlación válida más cercana (recorte de autovalores). Devuelve (matriz, corregida)."""
    c = (c + c.T) / 2
    vals, vecs = np.linalg.eigh(c)
    if vals.min() >= -1e-10:
        return c, False
    vals = np.clip(vals, 1e-8, None)
    m = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(m))
    m = m / np.outer(d, d)
    np.fill_diagonal(m, 1.0)
    return m, True


def validate_corr(df: pd.DataFrame) -> tuple[np.ndarray | None, list[str]]:
    msgs = []
    try:
        c = df.astype(float).values
    except Exception:
        return None, ["La matriz contiene valores no numéricos."]
    if np.isnan(c).any():
        return None, ["La matriz tiene celdas vacías."]
    if (np.abs(c) > 1 + 1e-9).any():
        return None, ["Las correlaciones deben estar entre −1 y 1."]
    if not np.allclose(np.diag(c), 1.0):
        msgs.append("La diagonal se ha fijado en 1.")
        np.fill_diagonal(c, 1.0)
    if not np.allclose(c, c.T):
        msgs.append("La matriz no era simétrica: se usa la media de cada par (i, j) y (j, i).")
        c = (c + c.T) / 2
    c, fixed = nearest_psd_corr(c)
    if fixed:
        msgs.append("La matriz no era coherente (no semidefinida positiva): se ha ajustado a la más cercana válida.")
    return c, msgs


def cov_from(vols: np.ndarray, corr: np.ndarray) -> np.ndarray:
    return np.outer(vols, vols) * corr


# ---------------------------------------------------------------------------
# Markowitz
# ---------------------------------------------------------------------------
def _constraints(n, groups):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for g in groups:
        idx = list(g["idx"])
        lim = float(g["limit"])
        if g["op"] == "≤":
            cons.append({"type": "ineq", "fun": lambda w, idx=idx, lim=lim: lim - np.sum(w[idx])})
        else:
            cons.append({"type": "ineq", "fun": lambda w, idx=idx, lim=lim: np.sum(w[idx]) - lim})
    return cons


def feasibility(bounds, groups) -> list[str]:
    errs = []
    lo = sum(b[0] for b in bounds)
    hi = sum(b[1] for b in bounds)
    if lo > 1 + 1e-9:
        errs.append(f"Los pesos mínimos suman {lo:.0%}: no pueden superar el 100 %.")
    if hi < 1 - 1e-9:
        errs.append(f"Los pesos máximos suman {hi:.0%}: deben permitir llegar al 100 %.")
    for b in bounds:
        if b[0] > b[1] + 1e-12:
            errs.append("Algún peso mínimo es mayor que su máximo.")
            break
    for g in groups:
        g_lo = sum(bounds[i][0] for i in g["idx"])
        g_hi = sum(bounds[i][1] for i in g["idx"])
        if g["op"] == "≤" and g_lo > g["limit"] + 1e-9:
            errs.append(f"Restricción «{g['label']}»: los mínimos del grupo ({g_lo:.0%}) superan el límite.")
        if g["op"] == "≥" and g_hi < g["limit"] - 1e-9:
            errs.append(f"Restricción «{g['label']}»: los máximos del grupo ({g_hi:.0%}) no alcanzan el límite.")
    return errs


def _start_points(n, bounds, rng, k=12):
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    pts = [np.clip(np.full(n, 1 / n), lo, hi)]
    for _ in range(k):
        pts.append(np.clip(rng.dirichlet(np.ones(n)), lo, hi))
    return pts


def _check(w, bounds, groups, tol=1e-6):
    if abs(w.sum() - 1) > 1e-5:
        return False
    for i, b in enumerate(bounds):
        if w[i] < b[0] - tol or w[i] > b[1] + tol:
            return False
    for g in groups:
        s = w[list(g["idx"])].sum()
        if g["op"] == "≤" and s > g["limit"] + tol:
            return False
        if g["op"] == "≥" and s < g["limit"] - tol:
            return False
    return True


def optimize(mu: np.ndarray, cov: np.ndarray, objective: str, bounds, groups, rf: float,
             target_return: float | None = None, seed: int = 7) -> dict:
    """objective: 'minvol' | 'maxret' | 'maxsharpe'. Devuelve pesos y métricas."""
    from scipy.optimize import linprog, minimize
    n = len(mu)
    errs = feasibility(bounds, groups)
    if errs:
        return {"ok": False, "message": " ".join(errs)}
    rng = np.random.default_rng(seed)
    cov = np.asarray(cov, dtype=float) + np.eye(n) * 1e-10     # estabilidad numérica
    if objective == "maxret" and target_return is None:
        a_ub, b_ub = [], []
        for g in groups:
            row = np.zeros(n)
            row[list(g["idx"])] = 1
            if g["op"] == "≤":
                a_ub.append(row); b_ub.append(g["limit"])
            else:
                a_ub.append(-row); b_ub.append(-g["limit"])
        res = linprog(-mu, A_ub=np.array(a_ub) if a_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                      A_eq=np.ones((1, n)), b_eq=[1.0], bounds=bounds, method="highs")
        if not res.success:
            return {"ok": False, "message": f"Sin solución factible: {res.message}"}
        w = np.clip(res.x, 0, 1)
        w = w / w.sum()
    else:
        cons = _constraints(n, groups)
        if target_return is not None:
            cons.append({"type": "eq", "fun": lambda w: w @ mu - target_return})
        if objective == "maxsharpe":
            def f(w):
                v = np.sqrt(max(w @ cov @ w, 1e-16))
                return -(w @ mu - rf) / v
        else:
            def f(w):
                return w @ cov @ w
        best = None
        for x0 in _start_points(n, bounds, rng):
            r = minimize(f, x0, method="SLSQP", bounds=bounds, constraints=cons,
                         options={"maxiter": 500, "ftol": 1e-12})
            # Se acepta cualquier punto que cumpla las restricciones (SLSQP a veces informa de
            # precisión insuficiente en soluciones válidas) y se queda el mejor objetivo.
            if np.all(np.isfinite(r.x)) and _check(r.x, bounds, groups) and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            return {"ok": False, "message": "El optimizador no encontró una solución que cumpla todas las restricciones."}
        w = np.clip(best.x, 0, 1)
        w = w / w.sum()
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return {"ok": True, "weights": w, "ret": ret, "vol": vol,
            "sharpe": (ret - rf) / vol if vol > 0 else None, "message": "Optimización completada."}


def efficient_frontier(mu, cov, bounds, groups, rf, points: int = 30) -> pd.DataFrame:
    """Frontera eficiente con restricciones: de la cartera de mínima volatilidad a la de máxima
    rentabilidad. Columnas: ret, vol, sharpe y w (pesos de cada punto)."""
    lo = optimize(mu, cov, "minvol", bounds, groups, rf)
    hi = optimize(mu, cov, "maxret", bounds, groups, rf)
    if not (lo["ok"] and hi["ok"]):
        return pd.DataFrame(columns=["ret", "vol", "sharpe", "w"])
    found = [lo]
    for t in np.linspace(lo["ret"], hi["ret"], points)[1:-1]:
        r = optimize(mu, cov, "minvol", bounds, groups, rf, target_return=float(t))
        if r["ok"]:
            found.append(r)
    found.append(hi)
    df = pd.DataFrame([{"ret": r["ret"], "vol": r["vol"], "sharpe": r["sharpe"], "w": r["weights"]} for r in found])
    df = df.sort_values("vol").reset_index(drop=True)
    # Solo la parte eficiente: la rentabilidad no puede bajar al aumentar la volatilidad.
    return df[df["ret"] >= df["ret"].cummax() - 1e-9].reset_index(drop=True)


def feasible_cloud(mu, cov, bounds, groups, rf, n: int = 3000, seed: int = 11) -> pd.DataFrame:
    """Carteras aleatorias que cumplen TODAS las restricciones (pesos y grupos, también «=»).
    Se obtienen vértices del conjunto factible con programas lineales de objetivo aleatorio y se
    combinan de forma convexa: cualquier combinación convexa de carteras factibles es factible."""
    from scipy.optimize import linprog
    k = len(mu)
    rng = np.random.default_rng(seed)
    a_ub, b_ub = [], []
    for g in groups:
        row = np.zeros(k)
        row[list(g["idx"])] = 1
        if g["op"] == "≤":
            a_ub.append(row); b_ub.append(g["limit"])
        else:
            a_ub.append(-row); b_ub.append(-g["limit"])
    verts = []
    for c in rng.normal(size=(12 * k + 20, k)):
        r = linprog(c, A_ub=np.array(a_ub) if a_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                    A_eq=np.ones((1, k)), b_eq=[1.0], bounds=bounds, method="highs")
        if r.success:
            verts.append(np.clip(r.x, 0, 1))
    if not verts:
        return pd.DataFrame(columns=["ret", "vol", "sharpe"])
    V = np.unique(np.round(np.array(verts), 10), axis=0)
    m = len(V)
    sub = min(m, 4)
    W = np.empty((n, k))
    for i in range(n):
        pick = rng.choice(m, size=sub, replace=False)
        W[i] = rng.dirichlet(np.full(sub, 0.7)) @ V[pick]
    cov = np.asarray(cov, dtype=float)
    ret = W @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    return pd.DataFrame({"ret": ret, "vol": vol, "sharpe": (ret - rf) / np.where(vol > 0, vol, np.nan)})


def round_weights(w: np.ndarray, decimals: int = 2) -> np.ndarray:
    """Pesos en % redondeados que suman exactamente 100 (el residuo va al mayor)."""
    p = np.round(np.asarray(w) * 100, decimals)
    p[np.argmax(p)] += round(100 - p.sum(), decimals)
    return p


# ---------------------------------------------------------------------------
# VaR paramétrico
# ---------------------------------------------------------------------------
def parametric_var(value: float, sigma_annual: float, days: float, trading_days: int = 252) -> pd.DataFrame:
    """VaR = V · Z · σ · √t, con σ anual y t = días / 252 (media cero)."""
    t = days / trading_days
    rows = []
    for conf, z in Z_SCORES.items():
        var = value * z * sigma_annual * np.sqrt(t)
        rows.append({"Nivel de confianza": conf, "Z": z, "VaR (€)": var, "VaR (%)": var / value if value else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Montecarlo multivariante
# ---------------------------------------------------------------------------
def hist_params(rd: ReturnsData) -> pd.DataFrame:
    """Parámetros anuales estimados: rentabilidad esperada simple y volatilidad logarítmica."""
    k = PERIODS[rd.freq]
    lg = rd.log
    sig = lg.std(ddof=1) * np.sqrt(k)
    mu_log = lg.mean() * k
    mu_simple = np.exp(mu_log + sig ** 2 / 2) - 1
    return pd.DataFrame({"series_id": lg.columns, "Activo": [rd.names[c] for c in lg.columns],
                         "Rentabilidad esperada anual (%)": (mu_simple * 100).values,
                         "Volatilidad anual (%)": (sig * 100).values})


def simulate(weights: np.ndarray, rd: ReturnsData, years: float, n_sims: int, method: str,
             mu_simple: np.ndarray, sigma: np.ndarray, corr: np.ndarray, v0: float,
             rebalance: bool = False, block: int = 1, df_t: float = 5.0, rescale_bootstrap: bool = False,
             seed: int | None = 42, max_cells: int = 40_000_000) -> dict:
    """Trayectorias del valor de la cartera. method: 'bootstrap' | 'normal' | 't'.
    * bootstrap: remuestreo por bloques de vectores históricos de rendimientos (conserva
      correlaciones, colas y, con bloques > 1, parte de la autocorrelación).
    * normal: rendimientos logarítmicos normales multivariantes (μ, σ, ρ editables).
    * t: t de Student multivariante con varianza unitaria (colas gruesas, grados de libertad editables).
    μ es la rentabilidad simple esperada anual: la media logarítmica es ln(1+μ) − σ²/2."""
    k = PERIODS[rd.freq]
    steps = max(1, int(round(years * k)))
    if n_sims * (steps + 1) > max_cells:
        raise ValueError(f"{n_sims:,} simulaciones × {steps:,} periodos".replace(",", ".")
                         + " superan el límite de memoria. Reduce simulaciones u horizonte, o usa una "
                           "frecuencia menor (semanal o mensual).")
    rng = np.random.default_rng(seed)
    n = len(weights)
    w = np.asarray(weights, dtype=float)
    m_step = (np.log1p(mu_simple) - sigma ** 2 / 2) / k
    s_step = sigma / np.sqrt(k)
    hist = rd.log.values
    if method == "bootstrap":
        if rescale_bootstrap:
            hm, hs = hist.mean(0), hist.std(0, ddof=1)
            hs[hs == 0] = 1
            hist = m_step + (hist - hm) * (s_step / hs)
        T = len(hist)
        block = int(max(1, min(block, T)))
        n_blocks = int(np.ceil(steps / block))
        starts = rng.integers(0, T - block + 1, size=(n_sims, n_blocks), dtype=np.int64)
        idx = (starts[:, :, None] + np.arange(block)).reshape(n_sims, -1)[:, :steps].astype(np.int32)
    else:
        corr_psd, _ = nearest_psd_corr(np.asarray(corr, dtype=float))
        L = np.linalg.cholesky(corr_psd + 1e-12 * np.eye(n))
    paths = np.empty((n_sims, steps + 1), dtype=np.float32)
    paths[:, 0] = v0
    assets_val = np.tile(w * v0, (n_sims, 1))
    port_val = np.full(n_sims, float(v0))
    for t in range(steps):
        if method == "bootstrap":
            lr = hist[idx[:, t]]
        else:
            z = rng.standard_normal((n_sims, n)) @ L.T
            if method == "t":
                z = z * np.sqrt((df_t - 2) / rng.chisquare(df_t, size=n_sims))[:, None]
            lr = m_step + s_step * z
        if rebalance:
            port_val = port_val * (np.exp(lr) @ w)
        else:
            assets_val *= np.exp(lr)
            port_val = assets_val.sum(axis=1)
        paths[:, t + 1] = port_val
    peak = np.maximum.accumulate(paths, axis=1)
    mdd = (paths / peak - 1).min(axis=1)
    step_lr = np.log(paths[:, 1:] / paths[:, :-1])
    sim_vol = float(np.nanstd(step_lr) * np.sqrt(k))
    return {"paths": paths, "years": np.arange(steps + 1) / k, "final": paths[:, -1].astype(float),
            "mdd": mdd.astype(float), "sim_vol": sim_vol, "steps": steps, "k": k, "v0": float(v0)}


def mc_summary(res: dict, target_return: float, dd_threshold: float, risk_step: int | None = None) -> dict:
    """Resumen de la simulación. risk_step: periodo en el que se miden VaR/CVaR (por defecto, el final)."""
    v0, fin = res["v0"], res["final"]
    risk_step = res["steps"] if risk_step is None else int(min(max(risk_step, 1), res["steps"]))
    at_risk = res["paths"][:, risk_step].astype(float)
    ret = fin / v0 - 1
    loss = v0 - at_risk                       # pérdida positiva; negativa = ganancia
    out = {"Capital inicial": v0, "Valor final medio": fin.mean(), "Valor final mediano": np.median(fin),
           "Valor final mínimo": fin.min(), "Valor final máximo": fin.max(),
           "Rentabilidad acumulada media": ret.mean(), "Rentabilidad acumulada mediana": np.median(ret),
           "Volatilidad anual estimada": res["sim_vol"],
           "P(pérdidas)": float((fin < v0).mean()), "P(rentabilidad positiva)": float((fin > v0).mean()),
           "P(rentabilidad > objetivo)": float((ret > target_return).mean()),
           "P(caída máxima > umbral)": float((-res["mdd"] > dd_threshold).mean()),
           "Caída máxima mediana": float(np.median(res["mdd"]))}
    for p in (5, 25, 75, 95):
        out[f"P{p}"] = float(np.percentile(fin, p))
    risk = []
    for conf in (0.90, 0.95, 0.99):
        q = np.percentile(loss, conf * 100)
        tail = loss[loss >= q]
        risk.append({"Nivel de confianza": conf, "VaR (€)": q, "VaR (%)": q / v0,
                     "CVaR (€)": float(tail.mean()) if len(tail) else q,
                     "CVaR (%)": (float(tail.mean()) if len(tail) else q) / v0})
    out["risk"] = pd.DataFrame(risk)
    out["risk_years"] = risk_step / res["k"]
    return out