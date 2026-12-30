# ============================================================
# CELDA 4 · Cartera, conversión de divisas y métricas
# ============================================================
"""
analytics.py — Conversión a euros, construcción de la cartera y métricas.

Separación de datos (para evitar errores de cálculo)
---------------------------------------------------
1. Original    : cierre publicado por el proveedor (observations.close).
2. Ajustado    : cierre ajustado por dividendos y splits (observations.adj_close).
3. En euros    : se calcula aquí al vuelo; nunca se guarda ni sobrescribe 1 o 2.

Rentabilidad total
------------------
* Se usa el cierre ajustado de Yahoo cuando existe: incorpora splits y reinvierte
  los dividendos en el propio activo. Por eso NO se suman dividendos aparte
  (se contarían dos veces).
* Fondos de acumulación: su precio/VL ya incluye los rendimientos (ajustado = cierre).
* Fondos o ETF de distribución: el ajustado incorpora los repartos.
* Si un activo no tiene cierre ajustado (p. ej. CSV o algunos índices), se usa el
  cierre y se advierte de que es rentabilidad de PRECIO.

Calendario
----------
* Se usa un calendario de días hábiles (lunes a viernes). Un precio solo se
  arrastra durante FFILL_LIMIT_BDAYS días hábiles (festivos y horarios distintos);
  huecos más largos NO se rellenan: esas fechas quedan fuera del cálculo y se avisa.
* Las criptomonedas cotizan en fin de semana; esas observaciones se conservan en la
  caché pero la cartera se valora en días hábiles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as cfg


# ---------------------------------------------------------------------------
# Tipos de cambio
# ---------------------------------------------------------------------------
def get_fx_series(ccy: str, preference: str, needed_from: pd.Timestamp) -> tuple[pd.Series, str, list[str]]:
    """Unidades de <ccy> por 1 EUR. preference: 'auto' | 'yahoo' | 'ecb'.
    'auto' usa Yahoo si cubre el inicio necesario y, si no, el BCE."""
    warnings = []
    yf_s = cfg.read_frame(f"FX:YF:{ccy}")["close"].dropna()
    ecb_s = cfg.read_frame(f"FX:ECB:{ccy}")["close"].dropna()
    tol = pd.Timedelta(days=cfg.FX_MAX_STALENESS_DAYS)

    def covers(s: pd.Series) -> bool:
        return not s.empty and s.index.min() <= needed_from + tol

    if preference == "yahoo":
        chosen, label = yf_s, "Yahoo Finance"
    elif preference == "ecb":
        chosen, label = ecb_s, "BCE (tipo de referencia)"
    else:
        if covers(yf_s):
            chosen, label = yf_s, "Yahoo Finance"
        elif covers(ecb_s):
            chosen, label = ecb_s, "BCE (tipo de referencia)"
            if not yf_s.empty:
                warnings.append(f"EUR/{ccy}: Yahoo solo cubre desde {yf_s.index.min():%d/%m/%Y}; "
                                "se usa la serie del BCE.")
        else:
            chosen, label = (yf_s, "Yahoo Finance") if len(yf_s) >= len(ecb_s) else (ecb_s, "BCE (tipo de referencia)")
    if chosen.empty:
        warnings.append(f"No hay tipo de cambio EUR/{ccy} disponible ({label}). "
                        "Pulsa «Actualizar datos» o cambia la fuente de divisas.")
    return chosen, label, warnings


def convert_to_eur(prices: pd.Series, ccy: str, fx_preference: str) -> tuple[pd.Series, dict, list[str]]:
    """Precio EUR = precio en divisa / (divisa por EUR), con el tipo de la MISMA fecha
    o, si ese día no hubo fijación (festivo), el último anterior con un máximo de
    FX_MAX_STALENESS_DAYS días. Nunca se usa un tipo posterior (sin mirar al futuro)
    ni el tipo actual para todo el histórico."""
    info = {"fx_source": "No necesaria (EUR)", "fx_missing_days": 0}
    if ccy == cfg.BASE_CURRENCY:
        return prices, info, []                           # sin doble conversión
    if prices.empty:
        return prices, info, []
    fx, label, warnings = get_fx_series(ccy, fx_preference, prices.index.min())
    info["fx_source"] = f"EUR/{ccy} · {label}"
    if fx.empty:
        return pd.Series(dtype=float), info, warnings
    left = prices.rename("price").reset_index().rename(columns={prices.index.name or "index": "date"})
    left.columns = ["date", "price"]
    right = fx.rename("fx").reset_index()
    right.columns = ["date", "fx"]
    merged = pd.merge_asof(left.sort_values("date"), right.sort_values("date"), on="date",
                           direction="backward", tolerance=pd.Timedelta(days=cfg.FX_MAX_STALENESS_DAYS))
    missing = int(merged["fx"].isna().sum())
    info["fx_missing_days"] = missing
    if missing:
        first_fx = fx.index.min()
        warnings.append(f"EUR/{ccy}: {missing} fechas sin tipo de cambio válido se excluyen "
                        f"(serie de divisas disponible desde {first_fx:%d/%m/%Y}).")
    eur = pd.Series((merged["price"] / merged["fx"]).values, index=pd.DatetimeIndex(merged["date"]))
    return eur.dropna(), info, warnings


def get_series_in_eur(series_id: str, fx_preference: str = "auto",
                      prefer_adjusted: bool = True) -> tuple[pd.Series, dict, list[str]]:
    """Serie lista para cálculo (en EUR) + información de cómo se ha construido."""
    meta = cfg.get_meta(series_id) or {}
    frame = cfg.read_frame(series_id)
    warnings: list[str] = []
    info = {"series_id": series_id, "name": meta.get("name") or series_id,
            "currency": meta.get("currency"), "source": meta.get("source"),
            "return_type": "—", "fx_source": "—"}
    if frame.empty:
        warnings.append(f"{info['name']}: no hay datos guardados. Pulsa «Actualizar datos».")
        return pd.Series(dtype=float), info, warnings
    if not meta.get("currency"):
        warnings.append(f"{info['name']}: divisa desconocida; no se puede convertir a euros.")
        return pd.Series(dtype=float), info, warnings
    has_adj = frame["adj_close"].notna().sum() >= max(2, int(0.95 * len(frame)))
    if prefer_adjusted and has_adj:
        prices = frame["adj_close"].fillna(frame["close"])
        info["return_type"] = "Rentabilidad total (precio ajustado por dividendos y splits)"
    else:
        prices = frame["close"]
        if meta.get("source") == "CSV" and meta.get("is_total_return"):
            info["return_type"] = "Rentabilidad total (según el CSV importado)"
        else:
            info["return_type"] = "Rentabilidad de precio (sin dividendos)"
            if prefer_adjusted and meta.get("source") != "CSV":
                warnings.append(f"{info['name']}: el proveedor no publica precio ajustado; "
                                "se usa el cierre (rentabilidad de precio).")
    prices = prices.dropna() / float(meta.get("price_divisor") or 1.0)
    prices.index.name = "date"
    eur, fx_info, fx_warn = convert_to_eur(prices, meta["currency"], fx_preference)
    info.update(fx_info)
    warnings += [f"{info['name']}: {w}" for w in fx_warn]
    return eur, info, warnings


# ---------------------------------------------------------------------------
# Calendario
# ---------------------------------------------------------------------------
def to_business_calendar(s: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Lleva la serie a días hábiles arrastrando como máximo FFILL_LIMIT_BDAYS."""
    cal = pd.bdate_range(start, end)
    if s.empty or len(cal) == 0:
        return pd.Series(index=cal, dtype=float)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # Se incluye la última observación anterior al inicio para poder arrastrarla.
    prior = s[s.index < cal[0]].tail(1)
    window = pd.concat([prior, s[(s.index >= cal[0]) & (s.index <= cal[-1])]])
    out = window.reindex(window.index.union(cal)).ffill(limit=cfg.FFILL_LIMIT_BDAYS)
    out = out.reindex(cal)
    # Un valor arrastrado desde antes del inicio solo vale si es reciente.
    if not prior.empty and (cal[0] - prior.index[0]).days > cfg.FFILL_LIMIT_BDAYS + 2:
        first_real = s[s.index >= cal[0]].index.min() if (s.index >= cal[0]).any() else None
        if first_real is not None:
            out[out.index < first_real] = np.nan
        else:
            out[:] = np.nan
    # No se extiende más allá de la última observación real + límite.
    last_real = s.index.max()
    out[out.index > last_real + pd.offsets.BDay(cfg.FFILL_LIMIT_BDAYS)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Cartera comprar y mantener
# ---------------------------------------------------------------------------
@dataclass
class PortfolioResult:
    ok: bool
    values: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    asset_values: pd.DataFrame = field(default_factory=pd.DataFrame)
    prices_eur: pd.DataFrame = field(default_factory=pd.DataFrame)
    units: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    initial_weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    current_weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    asset_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    asset_info: dict = field(default_factory=dict)
    eff_start: pd.Timestamp | None = None
    eff_end: pd.Timestamp | None = None
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)


def validate_weights(weights: pd.Series) -> list[str]:
    errors = []
    if weights.empty:
        return ["La cartera no tiene activos."]
    if weights.isna().any():
        errors.append("Hay pesos vacíos.")
    if (weights < 0).any():
        errors.append("Hay pesos negativos: no se admiten posiciones cortas.")
    if (weights == 0).any():
        errors.append("Hay activos con peso 0 %: elimínalos o asígnales un peso.")
    total = float(weights.sum())
    if abs(total - 100.0) > 0.01:
        errors.append(f"Los pesos iniciales suman {total:.2f} % y deben sumar exactamente 100 %.")
    return errors


def build_portfolio(assets: pd.DataFrame, start, end, fx_preference: str = "auto",
                    initial_value: float = 100.0) -> PortfolioResult:
    """assets: columnas series_id, name, weight (en %).
    Compra y mantiene: unidades_i = V0 * w_i / P_i(t0) y V(t) = Σ unidades_i · P_i(t).
    Los pesos derivan con los precios; no hay reequilibrio."""
    res = PortfolioResult(ok=False)
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start >= end:
        res.errors.append("La fecha inicial debe ser anterior a la fecha final.")
        return res
    weights = pd.Series(assets["weight"].astype(float).values, index=assets["series_id"].values)
    res.errors += validate_weights(weights)
    if res.errors:
        return res

    cal_prices, last_obs = {}, {}
    for _, row in assets.iterrows():
        sid = row["series_id"]
        eur, info, warns = get_series_in_eur(sid, fx_preference)
        res.asset_info[sid] = info
        res.warnings += warns
        if eur.empty:
            res.errors.append(f"{row['name']}: sin datos en euros utilizables.")
            continue
        if eur.index.max() < start or eur.index.min() > end:
            res.errors.append(f"{row['name']}: sin datos en el periodo elegido "
                              f"(disponible del {eur.index.min():%d/%m/%Y} al {eur.index.max():%d/%m/%Y}).")
            continue
        cal_prices[sid] = to_business_calendar(eur, start, end)
        last_obs[sid] = eur.index.max()
        first_avail = eur.index.min()
        if first_avail > start + pd.Timedelta(days=7):
            res.warnings.append(f"{row['name']}: su histórico (en euros) empieza el "
                                f"{first_avail:%d/%m/%Y}, después de la fecha inicial elegida.")
    if res.errors:
        return res

    prices = pd.DataFrame(cal_prices)
    # No se valoran fechas posteriores a la última observación REAL publicada por
    # cualquiera de los activos (evita fechar la cartera "hoy" con precios de ayer).
    last_real = min(end, max(last_obs.values()))
    prices = prices.loc[:last_real]
    complete = prices.notna().all(axis=1)
    if not complete.any():
        res.errors.append("No hay ninguna fecha con precio para todos los activos a la vez.")
        return res
    eff_start = complete[complete].index.min()
    eff_end = complete[complete].index.max()
    window = prices.loc[eff_start:eff_end]
    gaps = ~window.notna().all(axis=1)
    if gaps.any():
        missing_by = window.isna().sum()
        detail = ", ".join(f"{res.asset_info[s]['name']} ({int(n)} días)" for s, n in missing_by.items() if n)
        res.warnings.append(f"{int(gaps.sum())} días hábiles del periodo no se valoran porque algún "
                            f"activo no tiene precio en más de {cfg.FFILL_LIMIT_BDAYS} días seguidos: {detail}. "
                            "No se inventan precios.")
    window = window[~gaps]
    if len(window) < 2:
        res.errors.append("Datos insuficientes: menos de dos fechas valorables en el periodo.")
        return res

    if eff_start > start + pd.Timedelta(days=7):
        late = [res.asset_info[s]["name"] for s in prices.columns
                if prices[s].first_valid_index() is not None and prices[s].first_valid_index() >= eff_start]
        res.warnings.append(f"El periodo efectivo empieza el {eff_start:%d/%m/%Y} (no el {start:%d/%m/%Y}) "
                            f"porque {', '.join(late) or 'algún activo'} no tiene datos antes. "
                            "Las métricas corresponden solo al periodo efectivo.")
    if eff_end < end - pd.Timedelta(days=7) and end < pd.Timestamp.today().normalize():
        res.warnings.append(f"El periodo efectivo termina el {eff_end:%d/%m/%Y}: no hay datos comunes posteriores.")

    w = weights / 100.0
    p0 = window.iloc[0]
    units = initial_value * w / p0
    asset_values = window.mul(units, axis=1)
    values = asset_values.sum(axis=1)

    res.ok = True
    res.values = values
    res.asset_values = asset_values
    res.prices_eur = window
    res.units = units
    res.initial_weights = w
    res.current_weights = asset_values.iloc[-1] / values.iloc[-1]
    res.asset_returns = window.iloc[-1] / window.iloc[0] - 1
    res.eff_start, res.eff_end = window.index[0], window.index[-1]
    return res


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def compute_metrics(values: pd.Series) -> dict:
    """Convenciones:
    * Rentabilidad acumulada: V_final / V_inicial - 1.
    * Anualizada (TAE compuesta): (1 + acumulada)^(365,25 / días naturales) - 1.
      Solo si el periodo es >= 1 año; en periodos más cortos anualizar extrapola y
      se muestra «n/d».
    * Volatilidad: desviación típica muestral de las rentabilidades simples diarias
      (días hábiles) × √252. Requiere al menos MIN_OBS_FOR_VOL rentabilidades.
      Los festivos con precio arrastrado aportan rentabilidad 0 y pueden infraestimarla
      ligeramente.
    * Máximo drawdown: mínimo de V_t / max(V_s, s<=t) - 1, con valores de cierre diarios.
    """
    v = values.dropna()
    out = {"cum_return": None, "cagr": None, "volatility": None, "max_drawdown": None,
           "dd_peak": None, "dd_trough": None, "dd_recovery": None, "days": 0, "years": 0.0,
           "n_obs": len(v), "notes": []}
    if len(v) < 2:
        out["notes"].append("Datos insuficientes para calcular métricas.")
        return out
    days = (v.index[-1] - v.index[0]).days
    years = days / 365.25
    cum = float(v.iloc[-1] / v.iloc[0] - 1)
    out.update(cum_return=cum, days=days, years=years)
    if years >= cfg.MIN_YEARS_FOR_CAGR:
        out["cagr"] = float((1 + cum) ** (1 / years) - 1)
    else:
        out["notes"].append("Periodo inferior a un año: no se anualiza la rentabilidad.")
    rets = v.pct_change().dropna()
    if len(rets) >= cfg.MIN_OBS_FOR_VOL:
        out["volatility"] = float(rets.std(ddof=1) * np.sqrt(cfg.TRADING_DAYS_PER_YEAR))
    else:
        out["notes"].append(f"Menos de {cfg.MIN_OBS_FOR_VOL} observaciones: no se calcula la volatilidad.")
    running_max = v.cummax()
    dd = v / running_max - 1
    trough = dd.idxmin()
    out["max_drawdown"] = float(dd.min())
    if out["max_drawdown"] < 0:
        peak = v.loc[:trough].idxmax()
        rec = v.loc[trough:][v.loc[trough:] >= v.loc[peak]]
        out.update(dd_peak=peak, dd_trough=trough,
                   dd_recovery=rec.index[0] if len(rec) else None)
    return out


def drawdown_series(values: pd.Series) -> pd.Series:
    v = values.dropna()
    return v / v.cummax() - 1


def rebase(series: pd.Series, base: float = 100.0) -> pd.Series:
    s = series.dropna()
    return s / s.iloc[0] * base if len(s) else s