# ============================================================
# CELDA 3 · Descarga, validación y actualización de datos
# ============================================================
"""
data_sources.py — Descarga, validación y actualización incremental de datos.

Fuentes
-------
* Yahoo Finance (yfinance): precios de activos, benchmarks y tipos de cambio EUR<CCY>=X.
* BCE (Data Portal API, gratuita y sin clave): tipos de cambio de referencia
  EXR.D.<CCY>.EUR.SP00.A (unidades de <CCY> por 1 EUR) e IPCA de la zona euro.
* Eurostat (API de difusión, gratuita y sin clave): IPCA, solo si el BCE falla.

Actualización incremental de precios (Yahoo)
--------------------------------------------
1. Si no hay histórico: se descarga el máximo disponible (period="max").
2. Si lo hay: se descarga desde (última fecha - OVERLAP_DAYS).
3. Se compara el solape. Yahoo recalcula hacia atrás el cierre ajustado cuando
   hay un dividendo o un split. Si el solape difiere, mezclar series daría una
   rentabilidad errónea, así que se vuelve a descargar el histórico completo.
4. Si no hay diferencias, se insertan/sustituyen las fechas nuevas (sin duplicados).
5. Si la descarga falla, NO se toca el histórico guardado; solo se registra el error.
"""
from __future__ import annotations

import io
import json
import logging
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
import requests

import config as cfg

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

try:
    import yfinance as yf
except ImportError:  # se informa en la interfaz
    yf = None

ECB_API = "https://data-api.ecb.europa.eu/service/data"
EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
HTTP_HEADERS = {"User-Agent": "MiCartera/1.0 (uso personal; Python requests)"}


class DataError(Exception):
    """Error de datos con un mensaje comprensible para el usuario."""


# ---------------------------------------------------------------------------
# Divisas
# ---------------------------------------------------------------------------
# Subunidades que publica Yahoo: precios en peniques, céntimos, etc.
CURRENCY_SUBUNITS = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0),
                     "ZAc": ("ZAR", 100.0), "ZAC": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}
KNOWN_CURRENCIES = {
    "EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK", "PLN",
    "CZK", "HUF", "RON", "BGN", "ISK", "TRY", "CNY", "HKD", "SGD", "KRW", "INR", "IDR",
    "MYR", "PHP", "THB", "TWD", "BRL", "MXN", "CLP", "COP", "PEN", "ARS", "ZAR", "ILS",
    "SAR", "AED", "QAR", "KWD", "EGP", "RUB",
}


def normalize_currency(raw: str | None) -> tuple[str, float]:
    """Devuelve (divisa ISO, divisor). Lanza DataError si la divisa es desconocida."""
    if raw is None or str(raw).strip() == "":
        raise DataError("El proveedor no informa de la divisa de cotización.")
    raw = str(raw).strip()
    if raw in CURRENCY_SUBUNITS:
        return CURRENCY_SUBUNITS[raw]
    ccy = raw.upper()
    if ccy not in KNOWN_CURRENCIES:
        raise DataError(f"Divisa desconocida o no soportada: «{raw}».")
    return ccy, 1.0


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _retry(fn, what: str, attempts: int = 3, base_delay: float = 2.0):
    """Reintentos prudentes con espera exponencial; más espera si hay límite de peticiones."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except DataError:
            raise                      # errores definitivos (p. ej. ticker inexistente)
        except Exception as exc:       # conexión, límites, respuestas incompletas
            last = exc
            text = f"{type(exc).__name__} {exc}"
            rate_limited = "RateLimit" in text or "429" in text or "Too Many" in text
            if i < attempts - 1:
                time.sleep(base_delay * (2 ** i) * (4 if rate_limited else 1))
    text = f"{type(last).__name__}: {last}"
    if "RateLimit" in text or "429" in text or "Too Many" in text:
        raise DataError(f"{what}: el proveedor ha limitado las peticiones. Inténtalo más tarde.")
    raise DataError(f"{what}: error de conexión o respuesta incompleta ({text[:200]}).")


def _clean_price_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Normaliza el índice a fechas, elimina duplicados y precios no válidos.
    Devuelve (frame, avisos). No rellena huecos."""
    notes = []
    if df.empty:
        return df, notes
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)        # conserva la fecha local del mercado
    df = df.copy()
    df.index = idx.normalize()
    df.index.name = "date"
    df = df.sort_index()
    dup = int(df.index.duplicated(keep="last").sum())
    if dup:
        notes.append(f"{dup} fechas duplicadas: se conserva la última observación de cada día.")
        df = df[~df.index.duplicated(keep="last")]
    for col in ("close", "adj_close"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid = df["close"].isna() | (df["close"] <= 0)
    if "adj_close" in df:
        invalid |= df["adj_close"].notna() & (df["adj_close"] <= 0)
    n_invalid = int(invalid.sum())
    if n_invalid:
        notes.append(f"{n_invalid} observaciones con precio nulo, cero o negativo descartadas.")
        df = df[~invalid]
    if len(df) > 2:
        ref = df["adj_close"].fillna(df["close"]) if "adj_close" in df else df["close"]
        jumps = ref.pct_change().abs()
        big = jumps[jumps > cfg.SUSPICIOUS_DAILY_MOVE]
        if len(big):
            fechas = ", ".join(d.strftime("%d/%m/%Y") for d in big.index[:5])
            notes.append(f"Variaciones diarias superiores al {cfg.SUSPICIOUS_DAILY_MOVE:.0%} "
                         f"en {len(big)} fechas ({fechas}…). Se conservan; revisa la serie.")
    return df, notes


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------
TYPE_MAP = {"EQUITY": "Acción", "ETF": "ETF", "MUTUALFUND": "Fondo de inversión",
            "CRYPTOCURRENCY": "Criptomoneda", "INDEX": "Índice", "FUTURE": "Materia prima / futuro",
            "CURRENCY": "Divisa", "MONEYMARKET": "Fondo monetario"}


def _yahoo_download(ticker: str, start: str | None) -> tuple[pd.DataFrame, dict]:
    if yf is None:
        raise DataError("La librería yfinance no está instalada (ejecuta la Celda 1).")

    no_data_words = ("delisted", "no data found", "not found", "no price data", "symbol may be", "404")

    def call():
        tk = yf.Ticker(ticker)
        kwargs = dict(interval="1d", auto_adjust=False, actions=True, raise_errors=True)
        # Para el histórico completo se prueban varias formas de petición: con algunos
        # índices (p. ej. ^STOXX50E) Yahoo rechaza period="max" pero sí responde a un
        # rango explícito de fechas.
        attempts = [dict(period="max"), dict(start="1970-01-01")] if start is None else [dict(start=start)]
        hist, last_exc = None, None
        for extra in attempts:
            try:
                hist = tk.history(**extra, **kwargs)
                if hist is not None and not hist.empty:
                    break
            except Exception as exc:
                last_exc = exc
                if not any(k in str(exc).lower() for k in no_data_words):
                    raise                         # conexión / límites: lo gestiona _retry
        if (hist is None or hist.empty) and start is None:
            # Último recurso: interfaz yf.download (otra ruta de la API de Yahoo).
            try:
                dl = yf.download(ticker, start="1970-01-01", interval="1d", auto_adjust=False,
                                 actions=False, progress=False, threads=False, multi_level_index=False)
                if dl is not None and not dl.empty:
                    hist = dl
            except Exception as exc:
                last_exc = exc
        if hist is None or hist.empty:
            if start is not None:
                return pd.DataFrame(), {}         # sin observaciones nuevas en el rango
            detalle = f" Detalle: {last_exc}" if last_exc else ""
            raise DataError(f"Yahoo Finance no devuelve histórico para «{ticker}» "
                            f"(ticker inexistente, deslistado o sin histórico).{detalle}")
        meta = {}
        try:
            meta = dict(tk.history_metadata or {})
        except Exception:
            meta = {}
        if not meta.get("currency"):
            try:                                  # segunda fuente de la divisa
                meta["currency"] = tk.fast_info.get("currency")
            except Exception:
                pass
        return hist, meta

    hist, meta = _retry(call, f"Yahoo Finance ({ticker})")
    if hist is None or hist.empty:
        if start is None:
            raise DataError(f"Yahoo Finance no devuelve histórico para «{ticker}».")
        return pd.DataFrame(columns=["close", "adj_close"]), meta
    if "Close" not in hist.columns:
        raise DataError(f"Respuesta incompleta de Yahoo Finance para «{ticker}» (sin cierre).")
    frame = pd.DataFrame({"close": hist["Close"]})
    frame["adj_close"] = hist["Adj Close"] if "Adj Close" in hist.columns else np.nan
    return frame, meta


# Divisa conocida de los índices de referencia, solo para cuando Yahoo no la informa.
KNOWN_TICKER_CURRENCY = {"^STOXX50E": "EUR", "^GSPC": "USD", "^SP500TR": "USD", "^IBEX": "EUR"}


def _meta_from_yahoo(ticker: str, ymeta: dict) -> dict:
    raw_ccy = ymeta.get("currency") or KNOWN_TICKER_CURRENCY.get(ticker)
    ccy, divisor = normalize_currency(raw_ccy)
    instr = str(ymeta.get("instrumentType") or "").upper()
    return {
        "ticker": ticker,
        "name": ymeta.get("longName") or ymeta.get("shortName") or ticker,
        "currency": ccy, "raw_currency": raw_ccy, "price_divisor": divisor,
        "asset_type": TYPE_MAP.get(instr, instr.title() or "Otro"),
        "exchange": ymeta.get("fullExchangeName") or ymeta.get("exchangeName") or "",
    }


def update_yahoo_series(ticker: str, kind: str = "asset", series_id: str | None = None,
                        force_full: bool = False) -> dict:
    """Descarga o actualiza una serie de Yahoo Finance. Devuelve un dict de estado."""
    sid = series_id or f"YF:{ticker}"
    now = cfg.utc_now_iso()
    meta = cfg.get_meta(sid) or {}
    stored = cfg.read_frame(sid)
    notes: list[str] = []
    try:
        full = force_full or stored.empty
        if not full:
            last = stored.index.max()
            start = (last - timedelta(days=cfg.OVERLAP_DAYS)).strftime("%Y-%m-%d")
            new, ymeta = _yahoo_download(ticker, start)
            new, n = _clean_price_frame(new)
            notes += n
            overlap = stored.index.intersection(new.index)
            check = overlap[:-1] if len(overlap) > 1 else overlap   # la última puede ser provisional
            if len(new) and len(check) == 0:
                full = True
                notes.append("Sin solape con el histórico guardado: se descarga el histórico completo.")
            elif len(check):
                a = stored.loc[check, "adj_close"].fillna(stored.loc[check, "close"])
                b = new.loc[check, "adj_close"].fillna(new.loc[check, "close"])
                c_old, c_new = stored.loc[check, "close"], new.loc[check, "close"]
                diff = max(float((b / a - 1).abs().max()), float((c_new / c_old - 1).abs().max()))
                if diff > cfg.ADJ_TOLERANCE:
                    full = True
                    notes.append("Yahoo ha recalculado el histórico ajustado (dividendo, split u "
                                 "otra corrección): se vuelve a descargar completo.")
            if not full:
                prev_last = stored.index.max()
                added = new[new.index >= (check.min() if len(check) else new.index.min())] \
                    if len(new) else new
                cfg.upsert_observations(sid, added)
                fresh = int((new.index > prev_last).sum()) if len(new) else 0
        if full:
            new, ymeta = _yahoo_download(ticker, None)
            new, n = _clean_price_frame(new)
            notes += n
            if new.empty:
                raise DataError(f"El histórico de «{ticker}» no contiene precios válidos.")
            prev_last = stored.index.max() if not stored.empty else None
            cfg.replace_series(sid, new)
            fresh = int((new.index > prev_last).sum()) if prev_last is not None else len(new)

        ymeta = ymeta or {}
        if ymeta.get("currency") or (not meta.get("currency") and ticker in KNOWN_TICKER_CURRENCY):
            info = _meta_from_yahoo(ticker, ymeta)
            if not ymeta.get("longName") and not ymeta.get("shortName") and meta.get("name"):
                info["name"] = meta["name"]          # no se pierde el nombre ya guardado
        else:
            info = {}
        first, last, count = cfg.series_date_range(sid)
        has_adj = bool(cfg.read_frame(sid)["adj_close"].notna().any())
        status = "ok" if fresh else "sin_novedades"
        if fresh:
            msg = f"{fresh} observaciones nuevas. Última observación: {last}."
        else:
            msg = (f"Sin observaciones nuevas. Última observación disponible: {last}. "
                   "Puede deberse a mercado cerrado, festivo o a que el proveedor aún no ha publicado.")
        if notes:
            msg += " " + " ".join(notes)
        extra = meta.get("extra", {}) if isinstance(meta.get("extra"), dict) else {}
        extra.update({"has_adjusted": has_adj, "observations": count})
        cfg.upsert_meta(sid, kind=meta.get("kind") or kind, source="Yahoo Finance",
                        is_total_return=None, first_date=first, last_date=last,
                        last_success_utc=now, last_attempt_utc=now, status=status,
                        message=msg, extra=extra, **info)
        if not meta.get("currency") and not info.get("currency"):
            raise DataError(f"No se conoce la divisa de «{ticker}».")
        return {"series_id": sid, "ok": True, "status": status, "message": msg, "new_rows": fresh}
    except DataError as exc:
        cfg.upsert_meta(sid, kind=meta.get("kind") or kind, source="Yahoo Finance", ticker=ticker,
                        last_attempt_utc=now, status="error", message=str(exc))
        return {"series_id": sid, "ok": False, "status": "error", "message": str(exc), "new_rows": 0}
    except Exception as exc:  # nunca se borra el histórico existente
        msg = f"Error inesperado actualizando «{ticker}»: {type(exc).__name__}: {exc}"
        cfg.upsert_meta(sid, kind=meta.get("kind") or kind, source="Yahoo Finance", ticker=ticker,
                        last_attempt_utc=now, status="error", message=msg)
        return {"series_id": sid, "ok": False, "status": "error", "message": msg, "new_rows": 0}


def probe_yahoo_ticker(ticker: str, kind: str = "asset") -> dict:
    """Comprueba que un ticker existe descargando su histórico real (y lo guarda en caché)."""
    ticker = ticker.strip().upper() if not ticker.strip().startswith("^") else ticker.strip()
    res = update_yahoo_series(ticker, kind=kind)
    meta = cfg.get_meta(f"YF:{ticker}") or {}
    res["meta"] = meta
    if res["ok"] and not meta.get("currency"):
        res["ok"] = False
        res["message"] = f"No se ha podido determinar la divisa de «{ticker}»."
    return res


# ---------------------------------------------------------------------------
# BCE
# ---------------------------------------------------------------------------
def _ecb_get(flow: str, key: str, start: str | None = None) -> pd.DataFrame:
    params = {"format": "csvdata"}
    if start:
        params["startPeriod"] = start

    def call():
        r = requests.get(f"{ECB_API}/{flow}/{key}", params=params, timeout=40,
                         headers={**HTTP_HEADERS, "Accept": "text/csv"})
        if r.status_code == 404:
            raise DataError(f"BCE: la serie {flow}.{key} no existe o no tiene datos en el rango.")
        r.raise_for_status()
        if not r.text.strip():
            raise ValueError("respuesta vacía")
        return pd.read_csv(io.StringIO(r.text))

    df = _retry(call, f"BCE ({flow}.{key})")
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        raise DataError(f"BCE: respuesta sin columnas TIME_PERIOD/OBS_VALUE para {flow}.{key}.")
    return df


def _parse_period(code: str) -> pd.Timestamp:
    code = str(code).strip()
    m = re.fullmatch(r"(\d{4})[-M](\d{2})", code)
    if m:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)
    return pd.Timestamp(code)


def update_fx_ecb(ccy: str, force_full: bool = False) -> dict:
    """Tipo de cambio de referencia del BCE: unidades de <ccy> por 1 EUR."""
    sid = f"FX:ECB:{ccy}"
    now = cfg.utc_now_iso()
    stored = cfg.read_frame(sid)
    try:
        start = None
        if not stored.empty and not force_full:
            start = (stored.index.max() - timedelta(days=cfg.OVERLAP_DAYS)).strftime("%Y-%m-%d")
        df = _ecb_get("EXR", f"D.{ccy}.EUR.SP00.A", start)
        frame = pd.DataFrame({"close": pd.to_numeric(df["OBS_VALUE"], errors="coerce").values},
                             index=pd.to_datetime(df["TIME_PERIOD"]))
        frame["adj_close"] = np.nan
        frame, notes = _clean_price_frame(frame)
        prev_last = stored.index.max() if not stored.empty else None
        if start is None:
            cfg.replace_series(sid, frame)
        else:
            cfg.upsert_observations(sid, frame)
        fresh = int((frame.index > prev_last).sum()) if prev_last is not None else len(frame)
        first, last, _ = cfg.series_date_range(sid)
        msg = (f"{fresh} observaciones nuevas. Última: {last}." if fresh
               else f"Sin observaciones nuevas (última: {last}). El BCE publica en días hábiles TARGET.")
        cfg.upsert_meta(sid, kind="fx", source="BCE", ticker=f"EXR.D.{ccy}.EUR.SP00.A",
                        name=f"{ccy} por EUR (referencia BCE)", currency=ccy, first_date=first,
                        last_date=last, last_success_utc=now, last_attempt_utc=now,
                        status="ok" if fresh else "sin_novedades",
                        message=msg + (" " + " ".join(notes) if notes else ""))
        return {"series_id": sid, "ok": True, "status": "ok", "message": msg, "new_rows": fresh}
    except DataError as exc:
        if start is not None and "no existe o no tiene datos" in str(exc):
            # Sin datos nuevos en el rango solicitado: no es un error.
            cfg.upsert_meta(sid, last_attempt_utc=now, last_success_utc=now, status="sin_novedades",
                            message="Sin observaciones nuevas del BCE.")
            return {"series_id": sid, "ok": True, "status": "sin_novedades",
                    "message": "Sin observaciones nuevas.", "new_rows": 0}
        cfg.upsert_meta(sid, kind="fx", source="BCE", currency=ccy, last_attempt_utc=now,
                        status="error", message=str(exc))
        return {"series_id": sid, "ok": False, "status": "error", "message": str(exc), "new_rows": 0}
    except Exception as exc:
        msg = f"BCE ({ccy}): {type(exc).__name__}: {exc}"
        cfg.upsert_meta(sid, kind="fx", source="BCE", currency=ccy, last_attempt_utc=now,
                        status="error", message=msg)
        return {"series_id": sid, "ok": False, "status": "error", "message": msg, "new_rows": 0}


def update_fx_yahoo(ccy: str, force_full: bool = False) -> dict:
    """Tipo de cambio de Yahoo: el ticker EUR<CCY>=X cotiza unidades de <CCY> por 1 EUR."""
    res = update_yahoo_series(f"EUR{ccy}=X", kind="fx", series_id=f"FX:YF:{ccy}",
                              force_full=force_full)
    sid = f"FX:YF:{ccy}"
    # Se fuerza la divisa al código pedido (Yahoo informa la divisa de cotización del cruce).
    cfg.upsert_meta(sid, kind="fx", name=f"{ccy} por EUR (Yahoo Finance)", currency=ccy)
    return res


# ---------------------------------------------------------------------------
# IPCA (HICP) de la zona euro
# ---------------------------------------------------------------------------
# Candidatos del BCE, por orden. En 2026 el BCE migró del conjunto heredado «ICP»
# al nuevo conjunto «HICP» (base 2025 = 100). Ambos claves terminan en «INX»,
# que en la nomenclatura del BCE es el NIVEL del índice (las tasas son «ANR»/«MOR»).
# U2 = zona euro con composición cambiante; N = sin desestacionalizar.
ECB_HICP_CANDIDATES = [
    ("HICP", "M.U2.N.000000.4D0.INX", "BCE · HICP.M.U2.N.000000.4D0.INX (zona euro, índice general, sin desestacionalizar)"),
    ("ICP", "M.U2.N.000000.4.INX", "BCE · ICP.M.U2.N.000000.4.INX (conjunto heredado, índice general)"),
]
# Eurostat: prc_hicp_minr (ECOICOP v2, desde 2026) y prc_hicp_midx (archivado).
EUROSTAT_HICP_CANDIDATES = [
    ("prc_hicp_minr", "I25", "coicop18", "TOTAL"),
    ("prc_hicp_minr", "I25", "coicop", "CP00"),
    ("prc_hicp_minr", "I25", "coicop18", "CP00"),
    ("prc_hicp_minr", "I15", "coicop18", "TOTAL"),
    ("prc_hicp_midx", "I15", "coicop", "CP00"),
]


def validate_index_level(s: pd.Series) -> tuple[bool, str]:
    """Comprueba que la serie es un NIVEL de índice y no una tasa de variación.
    Una tasa interanual oscila alrededor de 0–10, puede ser negativa y varía mucho
    de un mes a otro; un nivel de índice es positivo, ~20–200 y casi continuo."""
    s = s.dropna()
    if len(s) < 24:
        return False, "menos de 24 observaciones mensuales"
    if (s <= 0).any():
        return False, "contiene valores no positivos (parece una tasa, no un nivel)"
    if s.median() < 20:
        return False, f"mediana {s.median():.2f}: demasiado baja para un nivel de índice"
    mom = s.pct_change().abs().dropna()
    if (mom > 0.05).any():
        return False, "variaciones mensuales > 5 %: no es coherente con un nivel de IPCA"
    if s.iloc[-1] <= s.iloc[0]:
        return False, "el nivel final no supera al inicial en décadas: serie sospechosa"
    return True, "nivel de índice verificado"


def _fetch_hicp_ecb() -> tuple[pd.Series, str]:
    errors = []
    for flow, key, desc in ECB_HICP_CANDIDATES:
        try:
            if not key.endswith(".INX"):
                raise DataError("la clave no corresponde a un nivel de índice")
            df = _ecb_get(flow, key)
            s = pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
                          index=[_parse_period(p) for p in df["TIME_PERIOD"]]).sort_index()
            s = s[~s.index.duplicated(keep="last")].dropna()
            ok, why = validate_index_level(s)
            if not ok:
                errors.append(f"{flow}.{key}: {why}")
                continue
            unit = ""
            for col in ("UNIT", "UNIT_INDEX_BASE", "UNIT_MEASURE"):
                if col in df.columns and df[col].notna().any():
                    unit = str(df[col].dropna().iloc[-1])
                    break
            return s, f"{desc}{' · base ' + unit if unit else ''}"
        except Exception as exc:
            errors.append(f"{flow}.{key}: {exc}")
    raise DataError("BCE: no se obtuvo una serie válida del nivel del IPCA. " + " | ".join(errors))


def _parse_jsonstat(js: dict) -> pd.Series:
    ids, sizes = js["id"], js["size"]
    for dim, size in zip(ids, sizes):
        if dim != "time" and size != 1:
            raise DataError(f"Eurostat: la dimensión {dim} tiene {size} categorías (se esperaba 1).")
    t_index = js["dimension"]["time"]["category"]["index"]
    values = js.get("value", {})
    out = {}
    for code, pos in t_index.items():
        v = values.get(str(pos)) if isinstance(values, dict) else values[pos]
        if v is not None:
            out[_parse_period(code)] = float(v)
    return pd.Series(out).sort_index()


def _fetch_hicp_eurostat() -> tuple[pd.Series, str]:
    errors = []
    for dataset, unit, cdim, ccode in EUROSTAT_HICP_CANDIDATES:
        params = {"format": "JSON", "lang": "EN", "geo": "EA", "unit": unit, "freq": "M", cdim: ccode}
        try:
            r = requests.get(f"{EUROSTAT_API}/{dataset}", params=params, timeout=60, headers=HTTP_HEADERS)
            if r.status_code != 200:
                errors.append(f"{dataset}/{unit}/{cdim}={ccode}: HTTP {r.status_code}")
                continue
            s = _parse_jsonstat(r.json())
            ok, why = validate_index_level(s)
            if not ok:
                errors.append(f"{dataset}: {why}")
                continue
            archived = " (conjunto archivado: puede no incluir los últimos meses)" if dataset == "prc_hicp_midx" else ""
            base = {"I25": "2025=100", "I15": "2015=100"}.get(unit, unit)
            return s, f"Eurostat · {dataset} · zona euro (EA) · índice general · base {base}{archived}"
        except Exception as exc:
            errors.append(f"{dataset}: {type(exc).__name__}: {exc}")
    raise DataError("Eurostat: no se obtuvo el nivel del IPCA. " + " | ".join(errors))


def update_hicp() -> dict:
    """Descarga el IPCA completo (serie mensual pequeña) y la sustituye solo si es válida."""
    sid = "HICP:EA"
    now = cfg.utc_now_iso()
    prev = cfg.read_frame(sid)
    prev_last = prev.index.max() if not prev.empty else None
    problems = []
    for fetch in (_fetch_hicp_ecb, _fetch_hicp_eurostat):
        try:
            s, desc = fetch()
            frame = pd.DataFrame({"close": s, "adj_close": np.nan})
            frame.index.name = "date"
            cfg.replace_series(sid, frame)
            first, last, _ = cfg.series_date_range(sid)
            fresh = int((s.index > prev_last).sum()) if prev_last is not None else len(s)
            note = " ".join(problems)
            msg = (f"Serie: {desc}. Último mes publicado: {pd.Timestamp(last):%m/%Y}. "
                   f"{'Meses nuevos: ' + str(fresh) + '.' if fresh else 'Sin meses nuevos.'}"
                   + (f" Aviso: {note}" if note else ""))
            cfg.upsert_meta(sid, kind="hicp", source=desc.split(" · ")[0], ticker=desc,
                            name="IPCA zona euro (nivel del índice)", currency="EUR",
                            first_date=first, last_date=last, last_success_utc=now,
                            last_attempt_utc=now, status="ok" if fresh else "sin_novedades",
                            message=msg)
            return {"series_id": sid, "ok": True, "status": "ok", "message": msg, "new_rows": fresh}
        except Exception as exc:
            problems.append(str(exc))
    msg = "No se pudo actualizar el IPCA. " + " | ".join(problems)
    cfg.upsert_meta(sid, kind="hicp", last_attempt_utc=now, status="error", message=msg)
    return {"series_id": sid, "ok": False, "status": "error", "message": msg, "new_rows": 0}


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def _recently_checked(sid: str) -> bool:
    meta = cfg.get_meta(sid)
    if not meta or not meta.get("last_attempt_utc"):
        return False
    last = pd.Timestamp(meta["last_attempt_utc"])
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    age = pd.Timestamp.now(tz="UTC") - last
    return age < pd.Timedelta(minutes=cfg.AUTO_CHECK_MIN_INTERVAL_MIN) and meta.get("status") != "error"


def update_all(asset_sids: list[str], benchmark_tickers: list[str], force: bool = False,
               progress=None) -> list[dict]:
    """Comprueba y descarga datos nuevos de activos, benchmarks, divisas e IPCA.
    Sin «force», no se vuelve a consultar una serie revisada hace menos de N minutos."""
    results: list[dict] = []
    tasks: list[tuple[str, callable]] = []
    for sid in asset_sids:
        if sid.startswith("YF:"):
            tasks.append((sid, lambda s=sid: update_yahoo_series(s[3:], kind="asset")))
    for tk in benchmark_tickers:
        sid = f"YF:{tk}"
        tasks.append((sid, lambda t=tk: update_yahoo_series(t, kind="benchmark")))
    tasks.append(("HICP:EA", update_hicp))

    total = max(len(tasks), 1)
    for i, (sid, fn) in enumerate(tasks):
        if progress:
            progress((i + 0.5) / (total + 2), f"Comprobando {sid}…")
        if not force and _recently_checked(sid):
            results.append({"series_id": sid, "ok": True, "status": "omitida",
                            "message": "Revisada recientemente.", "new_rows": 0})
            continue
        results.append(fn())

    # Divisas necesarias: se calculan DESPUÉS de conocer la divisa de cada serie.
    currencies = set()
    for sid in asset_sids + [f"YF:{t}" for t in benchmark_tickers]:
        meta = cfg.get_meta(sid) or {}
        if meta.get("currency") and meta["currency"] != cfg.BASE_CURRENCY:
            currencies.add(meta["currency"])
    for j, ccy in enumerate(sorted(currencies)):
        if progress:
            progress((total + j / max(len(currencies), 1)) / (total + 2), f"Tipo de cambio {ccy}…")
        for sid, fn in ((f"FX:YF:{ccy}", update_fx_yahoo), (f"FX:ECB:{ccy}", update_fx_ecb)):
            if not force and _recently_checked(sid):
                continue
            results.append(fn(ccy))

    ok, msg = cfg.persist_to_storage()
    cfg.set_setting("last_update_run_utc", cfg.utc_now_iso(), persist=False)
    if any(r["ok"] and r["status"] in ("ok", "sin_novedades") for r in results):
        cfg.set_setting("last_successful_update_utc", cfg.utc_now_iso(), persist=False)
    cfg.persist_to_storage()
    if not ok:
        results.append({"series_id": "almacenamiento", "ok": False, "status": "error",
                        "message": msg, "new_rows": 0})
    if progress:
        progress(1.0, "Actualización terminada")
    return results


# ---------------------------------------------------------------------------
# Buscador de activos
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).strip()


def search_local_catalog(query: str, limit: int = 15) -> list[dict]:
    q = _norm(query)
    if not q:
        return []
    cat = cfg.load_catalog()
    scored = []
    for _, r in cat.iterrows():
        tick = _norm(r["ticker"].replace("^", ""))
        name = _norm(r["name"])
        words = name.split()
        score = 0.0
        if tick == q:
            score = 100
        elif tick.startswith(q):
            score = 90
        elif any(w.startswith(q) for w in words):
            score = 80
        elif q in name or q in tick:
            score = 60
        else:
            ratio = max(SequenceMatcher(None, q, name).ratio(), SequenceMatcher(None, q, tick).ratio())
            if ratio >= 0.6:
                score = 40 * ratio
        if score:
            scored.append((score, {"ticker": r["ticker"], "name": r["name"],
                                   "asset_type": r["asset_type"], "exchange": r["exchange"],
                                   "currency": r["currency"], "origin": "Catálogo local"}))
    scored.sort(key=lambda x: -x[0])
    return [d for _, d in scored[:limit]]


def search_yahoo(query: str, limit: int = 12) -> tuple[list[dict], str | None]:
    """Busca en Yahoo Finance. Devuelve (resultados, aviso)."""
    if yf is None or len(query.strip()) < 2:
        return [], None
    try:
        s = yf.Search(query.strip(), max_results=limit, news_count=0, lists_count=0,
                      include_nav_links=False, enable_fuzzy_query=True, raise_errors=True)
        quotes = s.quotes or []
    except Exception as exc:
        return [], f"La búsqueda en Yahoo Finance no está disponible ahora ({type(exc).__name__})."
    out = []
    for q in quotes:
        sym = q.get("symbol")
        if not sym:
            continue
        out.append({"ticker": sym,
                    "name": q.get("longname") or q.get("shortname") or sym,
                    "asset_type": TYPE_MAP.get(str(q.get("quoteType", "")).upper(),
                                               q.get("typeDisp") or "Otro"),
                    "exchange": q.get("exchDisp") or q.get("exchange") or "",
                    "currency": "", "origin": "Yahoo Finance"})
    return out, None


def search_assets(query: str, limit: int = 20) -> tuple[list[dict], list[str]]:
    """Combina catálogo local y búsqueda de Yahoo; sin duplicados. Preferencia BTC-EUR para Bitcoin."""
    warnings = []
    local = search_local_catalog(query, limit)
    remote, warn = search_yahoo(query, limit)
    if warn:
        warnings.append(warn)
    merged, seen = [], set()
    for item in local + remote:
        key = item["ticker"].upper()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    # Si hay pares de cripto en euros, se muestran primero.
    merged.sort(key=lambda d: 0 if d["ticker"].upper().endswith("-EUR") else 1)
    return merged[:limit], warnings


# ---------------------------------------------------------------------------
# Importación CSV
# ---------------------------------------------------------------------------
DATE_CANDIDATES = ["date", "fecha", "fecha valor", "dia", "día", "time", "datetime", "period"]
PRICE_CANDIDATES = ["adj close", "adj_close", "close", "cierre", "precio", "price", "valor",
                    "valor liquidativo", "vl", "nav", "value", "last", "ultimo", "último"]


def _parse_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def conv(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        t = str(x).strip().replace(" ", "").replace(" ", "").replace("€", "").replace("$", "")
        if t == "":
            return np.nan
        if "," in t and "." in t:
            t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
        elif "," in t:
            t = t.replace(",", ".")
        try:
            return float(t)
        except ValueError:
            return np.nan
    return series.map(conv)


def align_period_dates(index: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, str | None]:
    """Datos semanales o mensuales fechados al INICIO del periodo (convención de Investing.com:
    la fila del domingo 17/06 contiene el cierre del viernes 22/06; la del 01/06, el cierre de junio).
    Se re-fechan al último día hábil del periodo, que es cuando se produjo ese precio. Así el tipo
    de cambio que se aplica es el de la misma fecha que el precio y no el de una semana antes."""
    idx = pd.DatetimeIndex(index)
    if len(idx) < 8:
        return idx, None
    step = pd.Series(idx.sort_values()).diff().dt.days.median()
    today = pd.Timestamp.today().normalize()
    if 6 <= step <= 8:
        wd = idx.dayofweek
        if (wd == 6).mean() >= 0.8:                     # domingo → viernes siguiente
            new = idx + pd.Timedelta(days=5)
        elif (wd == 0).mean() >= 0.8:                   # lunes → viernes de la misma semana
            new = idx + pd.Timedelta(days=4)
        else:
            return idx, None
        label = "semanales fechados al inicio de la semana (domingo/lunes)"
    elif 27 <= step <= 32 and (idx.day == 1).mean() >= 0.8:
        new = idx + pd.offsets.BMonthEnd(0)
        label = "mensuales fechados el día 1"
    else:
        return idx, None
    new = pd.DatetimeIndex(np.minimum(new.values, today.to_datetime64()))
    return new, (f"Datos {label}: cada precio se fecha en el último día hábil de su periodo (cuando se "
                 "produjo el cierre), para que el tipo de cambio aplicado sea el de esa misma fecha.")


def parse_price_csv(content: bytes) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Lee un CSV con fechas y precios. Devuelve (frame, avisos, errores)."""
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
    cols = {c: c.strip().lower() for c in raw.columns}
    date_col = next((c for c, l in cols.items() if l in DATE_CANDIDATES), None)
    price_col = None
    for cand in PRICE_CANDIDATES:
        price_col = next((c for c, l in cols.items() if l == cand), None)
        if price_col:
            break
    if date_col is None and len(raw.columns) == 2:
        date_col = raw.columns[0]
        warnings.append(f"Se interpreta la columna «{date_col}» como fecha.")
    if price_col is None and len(raw.columns) == 2:
        price_col = raw.columns[1]
        warnings.append(f"Se interpreta la columna «{price_col}» como precio.")
    if date_col is None or price_col is None:
        return pd.DataFrame(), warnings, [
            "No se identifican las columnas. Usa encabezados como «fecha» y «precio» "
            f"(columnas encontradas: {', '.join(map(str, raw.columns))})."]
    dates_txt = raw[date_col].astype(str).str.strip()
    iso = dates_txt.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.8
    dates = pd.to_datetime(dates_txt, errors="coerce", format="%Y-%m-%d" if iso else None,
                           dayfirst=not iso)
    if not iso:
        warnings.append("Fechas interpretadas en formato día/mes/año.")
    prices = _parse_number(raw[price_col])
    frame = pd.DataFrame({"close": prices.values}, index=dates)
    bad_dates = int(frame.index.isna().sum())
    if bad_dates:
        warnings.append(f"{bad_dates} filas con fecha no válida descartadas.")
        frame = frame[frame.index.notna()]
    bad_prices = int(frame["close"].isna().sum())
    if bad_prices:
        warnings.append(f"{bad_prices} filas con precio vacío o no numérico descartadas.")
        frame = frame.dropna(subset=["close"])
    frame["adj_close"] = np.nan
    frame, notes = _clean_price_frame(frame)
    warnings += notes
    new_idx, note = align_period_dates(frame.index)
    if note:
        frame.index = new_idx
        frame.index.name = "date"
        frame = frame[~frame.index.duplicated(keep="last")]
        warnings.append(note)
    if len(frame) < 2:
        errors.append("El archivo debe contener al menos dos observaciones válidas.")
    return frame, warnings, errors


def slugify(text: str) -> str:
    t = _norm(text).replace(" ", "-")
    return re.sub(r"-+", "-", t).strip("-")[:40] or "serie"


def store_csv_series(name: str, currency: str, frame: pd.DataFrame, kind: str,
                     asset_type: str, is_total_return: bool) -> str:
    ccy, divisor = normalize_currency(currency)
    sid = f"CSV:{slugify(name)}"
    cfg.replace_series(sid, frame)
    first, last, count = cfg.series_date_range(sid)
    now = cfg.utc_now_iso()
    cfg.upsert_meta(sid, kind=kind, source="CSV", ticker=sid, name=name, currency=ccy,
                    raw_currency=currency, price_divisor=divisor, asset_type=asset_type,
                    exchange="", is_total_return=int(bool(is_total_return)), first_date=first,
                    last_date=last, last_success_utc=now, last_attempt_utc=now, status="ok",
                    message=f"Importado desde CSV: {count} observaciones ({first} a {last}). "
                            "Se actualiza importando de nuevo el archivo.",
                    extra={"observations": count})
    cfg.persist_to_storage()
    return sid