# ============================================================
# CELDA 2 · Configuración, rutas, persistencia y base de datos
# ============================================================
"""
config.py — Configuración, rutas, persistencia y base de datos SQLite de «Mi Cartera».

Diseño de persistencia
----------------------
* El código vive en /content/mi_cartera (se regenera ejecutando las celdas).
* Los datos viven en DATA_DIR. Si se ha montado Google Drive (Celda 1), DATA_DIR
  está en /content/drive/MyDrive/MiCartera y sobrevive al cierre de la sesión.
* SQLite no se lleva bien con el sistema de ficheros de Drive (bloqueos lentos o
  fallidos). Por eso se trabaja sobre una copia local (WORK_DB_PATH) y, tras cada
  escritura relevante, se sincroniza de forma atómica con la copia de Drive
  (persist_to_storage). Al arrancar se restaura desde Drive.

Esquema
-------
* portfolio_assets : composición de la cartera y pesos iniciales.
* settings         : preferencias del usuario (JSON por clave).
* observations     : caché de series. Se guardan por separado el cierre original
                     (close) y el cierre ajustado por dividendos/splits (adj_close).
                     Las series en euros NUNCA se guardan: se calculan al vuelo.
* series_meta      : metadatos, fechas de actualización y estado de cada serie.

Identificadores de serie (series_id)
------------------------------------
  YF:<ticker>        precios de Yahoo Finance
  CSV:<slug>         serie importada por el usuario
  FX:YF:<CCY>        divisa por 1 EUR, Yahoo Finance (ticker EUR<CCY>=X)
  FX:ECB:<CCY>       divisa por 1 EUR, BCE (EXR.D.<CCY>.EUR.SP00.A)
  HICP:EA            nivel del IPCA de la zona euro (BCE o Eurostat)
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

# ---------------------------------------------------------------------------
# Constantes generales
# ---------------------------------------------------------------------------
APP_NAME = "Mi Cartera"
BASE_CURRENCY = "EUR"
LOCAL_TZ = "Europe/Madrid"

TRADING_DAYS_PER_YEAR = 252        # anualización de la volatilidad (días hábiles)
FFILL_LIMIT_BDAYS = 5              # máximo de días hábiles que se arrastra un precio (festivos)
FX_MAX_STALENESS_DAYS = 7          # antigüedad máxima admitida del tipo de cambio aplicado
OVERLAP_DAYS = 10                  # solape al descargar incrementalmente (detecta ajustes)
ADJ_TOLERANCE = 1e-4               # diferencia relativa que obliga a re-descargar el histórico
AUTO_CHECK_MIN_INTERVAL_MIN = 30   # no se vuelve a consultar una serie antes de N minutos (salvo botón)
MIN_OBS_FOR_VOL = 20               # mínimo de rentabilidades diarias para calcular volatilidad
MIN_YEARS_FOR_CAGR = 1.0           # no se anualiza un periodo inferior a un año
SUSPICIOUS_DAILY_MOVE = 0.40       # saltos diarios > 40 % se señalan (no se borran)

# Paleta sobria de gestión patrimonial
COLORS = {
    "navy": "#0B2545",
    "blue": "#13315C",
    "steel": "#8DA9C4",
    "slate": "#5B6B7F",
    "grey": "#9AA5B1",
    "light": "#F5F7FA",
    "line": "#E3E8EF",
    "text": "#1F2933",
    "positive": "#1B7F5B",
    "negative": "#B23A48",
    "inflation": "#A0763B",
}
ASSET_LINE_COLORS = ["#13315C", "#8DA9C4", "#5B6B7F", "#A0763B", "#3E7CB1",
                     "#7A8B99", "#2F4858", "#B4C5D6", "#6C5B7B", "#4F6D7A"]

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
RUNTIME_FILE = CODE_DIR / "runtime.json"


def _load_runtime() -> dict:
    """Lee runtime.json (escrito por la Celda 1) o la variable de entorno."""
    info = {"data_dir": str(CODE_DIR / "datos"), "persistent": False}
    if RUNTIME_FILE.exists():
        try:
            info.update(json.loads(RUNTIME_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    env_dir = os.environ.get("MICARTERA_DATA_DIR")
    if env_dir:
        info["data_dir"] = env_dir
        info["persistent"] = env_dir.startswith("/content/drive")
    return info


RUNTIME = _load_runtime()
DATA_DIR = Path(RUNTIME["data_dir"])
IS_PERSISTENT = bool(RUNTIME.get("persistent", False))
DATA_DIR.mkdir(parents=True, exist_ok=True)

STORAGE_DB_PATH = DATA_DIR / "mi_cartera.sqlite"          # copia persistente (Drive si está montado)
WORK_DIR = CODE_DIR / "_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)
WORK_DB_PATH = WORK_DIR / "mi_cartera_work.sqlite"         # copia local de trabajo
CATALOG_PATH = DATA_DIR / "catalogo_activos.csv"           # catálogo local editable

_DB_LOCK = threading.RLock()
_RESTORED = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def to_local_str(iso_utc: str | None) -> str:
    """Convierte una marca ISO UTC a texto en hora de Madrid."""
    if not iso_utc:
        return "—"
    try:
        ts = pd.Timestamp(iso_utc)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(LOCAL_TZ).strftime("%d/%m/%Y %H:%M")
    except Exception:
        return str(iso_utc)


# ---------------------------------------------------------------------------
# Restauración y sincronización con el almacenamiento persistente
# ---------------------------------------------------------------------------
def restore_from_storage() -> None:
    """Copia la BD persistente a la copia de trabajo (una vez por proceso)."""
    global _RESTORED
    with _DB_LOCK:
        if _RESTORED:
            return
        if STORAGE_DB_PATH.exists():
            if (not WORK_DB_PATH.exists()
                    or STORAGE_DB_PATH.stat().st_mtime > WORK_DB_PATH.stat().st_mtime):
                shutil.copy2(STORAGE_DB_PATH, WORK_DB_PATH)
        _RESTORED = True


def persist_to_storage() -> tuple[bool, str]:
    """Copia la BD de trabajo al almacenamiento persistente de forma atómica."""
    with _DB_LOCK:
        try:
            tmp = STORAGE_DB_PATH.with_suffix(".sqlite.tmp")
            shutil.copy2(WORK_DB_PATH, tmp)
            os.replace(tmp, STORAGE_DB_PATH)
            return True, f"Datos guardados en {STORAGE_DB_PATH}"
        except Exception as exc:  # Drive desmontado, cuota, etc.
            return False, f"No se pudo guardar la base de datos en {DATA_DIR}: {exc}"


# ---------------------------------------------------------------------------
# Copia de seguridad manual (para servidores con disco temporal)
# ---------------------------------------------------------------------------
def export_db_bytes() -> bytes:
    """Contenido actual de la base de datos, para descargarlo."""
    restore_from_storage()
    with _DB_LOCK:
        return WORK_DB_PATH.read_bytes()


def import_db_bytes(raw: bytes) -> None:
    """Sustituye la base de datos por una copia descargada antes. Lanza ValueError si no es válida."""
    with _DB_LOCK:
        tmp = WORK_DIR / "importada.sqlite"
        tmp.write_bytes(raw)
        try:
            con = sqlite3.connect(tmp)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            finally:
                con.close()
            if not {"portfolio_assets", "settings", "observations", "series_meta"} <= tables:
                raise ValueError("El archivo no es una copia de Mi Cartera.")
        except sqlite3.DatabaseError as exc:
            tmp.unlink(missing_ok=True)
            raise ValueError("El archivo no es una base de datos válida.") from exc
        except ValueError:
            tmp.unlink(missing_ok=True)
            raise
        version = data_version() if WORK_DB_PATH.exists() else 0
        os.replace(tmp, WORK_DB_PATH)
        init_db()
        set_setting("data_version", max(version, data_version()) + 1)


# ---------------------------------------------------------------------------
# Conexión y esquema
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS portfolio_assets (
    series_id   TEXT PRIMARY KEY,
    ticker      TEXT NOT NULL,
    name        TEXT,
    asset_type  TEXT,
    exchange    TEXT,
    currency    TEXT,
    weight      REAL NOT NULL,
    source      TEXT,
    position    INTEGER,
    added_utc   TEXT
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    series_id TEXT NOT NULL,
    date      TEXT NOT NULL,
    close     REAL,
    adj_close REAL,
    PRIMARY KEY (series_id, date)
);
CREATE TABLE IF NOT EXISTS series_meta (
    series_id          TEXT PRIMARY KEY,
    kind               TEXT,      -- asset | benchmark | fx | hicp
    source             TEXT,      -- Yahoo Finance | BCE | Eurostat | CSV
    ticker             TEXT,
    name               TEXT,
    currency           TEXT,      -- divisa ISO normalizada (GBp -> GBP)
    raw_currency       TEXT,      -- divisa tal y como la publica el proveedor
    price_divisor      REAL DEFAULT 1.0,
    asset_type         TEXT,
    exchange           TEXT,
    is_total_return    INTEGER,   -- 1 si la serie usada ya es de rentabilidad total
    first_date         TEXT,
    last_date          TEXT,
    last_success_utc   TEXT,
    last_attempt_utc   TEXT,
    status             TEXT,      -- ok | sin_novedades | error
    message            TEXT,
    extra              TEXT       -- JSON libre
);
"""

META_COLUMNS = ["series_id", "kind", "source", "ticker", "name", "currency", "raw_currency",
                "price_divisor", "asset_type", "exchange", "is_total_return", "first_date",
                "last_date", "last_success_utc", "last_attempt_utc", "status", "message", "extra"]


@contextmanager
def connect():
    restore_from_storage()
    with _DB_LOCK:
        con = sqlite3.connect(WORK_DB_PATH, timeout=30)
        try:
            con.execute("PRAGMA foreign_keys=ON")
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()


def init_db() -> None:
    with connect() as con:
        con.executescript(SCHEMA)
    ensure_catalog_file()


# ---------------------------------------------------------------------------
# Preferencias
# ---------------------------------------------------------------------------
def get_setting(key: str, default: Any = None) -> Any:
    with connect() as con:
        row = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row[0])
    except Exception:
        return default


def set_setting(key: str, value: Any, persist: bool = True) -> None:
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)",
                    (key, json.dumps(value, default=str)))
    if persist:
        persist_to_storage()


def data_version() -> int:
    """Contador que cambia con cada escritura de datos (sirve como clave de caché)."""
    return int(get_setting("data_version", 0) or 0)


def bump_data_version() -> None:
    set_setting("data_version", data_version() + 1, persist=False)


# ---------------------------------------------------------------------------
# Observaciones
# ---------------------------------------------------------------------------
def _frame_to_rows(series_id: str, frame: pd.DataFrame) -> list[tuple]:
    rows = []
    for dt, rec in frame.iterrows():
        close = rec.get("close")
        adj = rec.get("adj_close")
        rows.append((series_id, pd.Timestamp(dt).strftime("%Y-%m-%d"),
                     None if pd.isna(close) else float(close),
                     None if pd.isna(adj) else float(adj)))
    return rows


def upsert_observations(series_id: str, frame: pd.DataFrame) -> int:
    """Inserta o sustituye observaciones por fecha (sin duplicar fechas)."""
    if frame is None or frame.empty:
        return 0
    rows = _frame_to_rows(series_id, frame)
    with connect() as con:
        con.executemany("INSERT OR REPLACE INTO observations(series_id, date, close, adj_close) "
                        "VALUES (?, ?, ?, ?)", rows)
    bump_data_version()
    return len(rows)


def replace_series(series_id: str, frame: pd.DataFrame) -> int:
    """Sustituye la serie completa en una única transacción.
    Solo se llama con una descarga válida: si algo falla, el histórico previo se conserva."""
    if frame is None or frame.empty:
        raise ValueError("No se reemplaza una serie con datos vacíos.")
    rows = _frame_to_rows(series_id, frame)
    with connect() as con:
        con.execute("DELETE FROM observations WHERE series_id=?", (series_id,))
        con.executemany("INSERT INTO observations(series_id, date, close, adj_close) "
                        "VALUES (?, ?, ?, ?)", rows)
    bump_data_version()
    return len(rows)


def read_frame(series_id: str) -> pd.DataFrame:
    """Devuelve DataFrame indexado por fecha con columnas close y adj_close."""
    with connect() as con:
        df = pd.read_sql_query("SELECT date, close, adj_close FROM observations "
                               "WHERE series_id=? ORDER BY date", con, params=(series_id,))
    if df.empty:
        return pd.DataFrame(columns=["close", "adj_close"], index=pd.DatetimeIndex([], name="date"))
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def delete_series(series_id: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM observations WHERE series_id=?", (series_id,))
        con.execute("DELETE FROM series_meta WHERE series_id=?", (series_id,))
    bump_data_version()


def series_date_range(series_id: str) -> tuple[str | None, str | None, int]:
    with connect() as con:
        row = con.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM observations "
                          "WHERE series_id=?", (series_id,)).fetchone()
    return row[0], row[1], int(row[2] or 0)


# ---------------------------------------------------------------------------
# Metadatos
# ---------------------------------------------------------------------------
def get_meta(series_id: str) -> dict | None:
    with connect() as con:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM series_meta WHERE series_id=?", (series_id,)).fetchone()
    if row is None:
        return None
    meta = dict(row)
    try:
        meta["extra"] = json.loads(meta["extra"]) if meta.get("extra") else {}
    except Exception:
        meta["extra"] = {}
    return meta


def upsert_meta(series_id: str, **fields: Any) -> None:
    """Actualiza solo los campos indicados, conservando el resto."""
    current = get_meta(series_id) or {"series_id": series_id}
    current.update({k: v for k, v in fields.items() if k in META_COLUMNS})
    extra = current.get("extra", {})
    current["extra"] = json.dumps(extra if isinstance(extra, dict) else {}, default=str)
    cols = [c for c in META_COLUMNS if c in current]
    with connect() as con:
        con.execute(f"INSERT OR REPLACE INTO series_meta({', '.join(cols)}) "
                    f"VALUES ({', '.join('?' for _ in cols)})", [current[c] for c in cols])


def all_meta(kinds: Iterable[str] | None = None) -> pd.DataFrame:
    with connect() as con:
        df = pd.read_sql_query("SELECT * FROM series_meta ORDER BY kind, series_id", con)
    if kinds is not None:
        df = df[df["kind"].isin(list(kinds))]
    return df


# ---------------------------------------------------------------------------
# Cartera
# ---------------------------------------------------------------------------
PORTFOLIO_COLUMNS = ["series_id", "ticker", "name", "asset_type", "exchange", "currency",
                     "weight", "source", "position", "added_utc"]


def load_portfolio() -> pd.DataFrame:
    with connect() as con:
        df = pd.read_sql_query("SELECT * FROM portfolio_assets ORDER BY position, added_utc", con)
    return df if not df.empty else pd.DataFrame(columns=PORTFOLIO_COLUMNS)


def add_portfolio_asset(series_id: str, ticker: str, name: str, asset_type: str,
                        exchange: str, currency: str, weight: float, source: str) -> None:
    with connect() as con:
        pos = con.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM portfolio_assets").fetchone()[0]
        con.execute("INSERT OR REPLACE INTO portfolio_assets VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (series_id, ticker, name, asset_type, exchange, currency, float(weight),
                     source, int(pos), utc_now_iso()))
    persist_to_storage()


def remove_portfolio_asset(series_id: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM portfolio_assets WHERE series_id=?", (series_id,))
    persist_to_storage()


def update_portfolio_weights(weights: dict[str, float]) -> None:
    with connect() as con:
        for sid, w in weights.items():
            con.execute("UPDATE portfolio_assets SET weight=? WHERE series_id=?", (float(w), sid))
    persist_to_storage()


# ---------------------------------------------------------------------------
# Catálogo local editable
# ---------------------------------------------------------------------------
# Semilla inicial. Son tickers de uso común en Yahoo Finance; NO se usan en
# ningún cálculo hasta que la aplicación descarga y valida su histórico real.
# La divisa se deja vacía a propósito: se toma del proveedor al descargar.
# El archivo se puede editar libremente (Drive/MiCartera/catalogo_activos.csv).
CATALOG_SEED = [
    ("AAPL", "Apple Inc.", "Acción", "NASDAQ", "", "Pendiente de verificar al añadir"),
    ("IBM", "International Business Machines (IBM)", "Acción", "NYSE", "", "Pendiente de verificar al añadir"),
    ("MSFT", "Microsoft Corporation", "Acción", "NASDAQ", "", "Pendiente de verificar al añadir"),
    ("^IBEX", "IBEX 35 (índice de precios)", "Índice", "BME", "", "Índice no invertible; sin dividendos"),
    ("SAN.MC", "Banco Santander", "Acción", "BME", "", "Pendiente de verificar al añadir"),
    ("ITX.MC", "Inditex", "Acción", "BME", "", "Pendiente de verificar al añadir"),
    ("^GSPC", "S&P 500 (índice de precios)", "Índice", "SNP", "", "Índice no invertible; sin dividendos"),
    ("^STOXX50E", "EURO STOXX 50 (índice de precios)", "Índice", "STOXX", "", "Índice no invertible; sin dividendos"),
    ("IWDA.AS", "iShares Core MSCI World UCITS ETF (Acc)", "ETF", "Euronext Amsterdam", "", "Pendiente de verificar al añadir"),
    ("SPY", "SPDR S&P 500 ETF Trust", "ETF", "NYSE Arca", "", "Pendiente de verificar al añadir"),
    ("AGG", "iShares Core U.S. Aggregate Bond ETF", "ETF", "NYSE Arca", "", "Pendiente de verificar al añadir"),
    ("GLD", "SPDR Gold Shares (oro)", "ETF", "NYSE Arca", "", "Oro físico vía ETF"),
    ("GC=F", "Oro – futuro COMEX (contrato continuo)", "Materia prima", "COMEX", "", "Futuro: no equivale a oro físico"),
    ("BTC-EUR", "Bitcoin en euros", "Criptomoneda", "CCC", "", "Pendiente de verificar al añadir"),
    ("BTC-USD", "Bitcoin en dólares", "Criptomoneda", "CCC", "", "Pendiente de verificar al añadir"),
    ("ETH-EUR", "Ethereum en euros", "Criptomoneda", "CCC", "", "Pendiente de verificar al añadir"),
]
CATALOG_COLUMNS = ["ticker", "name", "asset_type", "exchange", "currency", "notes"]


def ensure_catalog_file() -> None:
    if not CATALOG_PATH.exists():
        pd.DataFrame(CATALOG_SEED, columns=CATALOG_COLUMNS).to_csv(CATALOG_PATH, index=False)


def load_catalog() -> pd.DataFrame:
    ensure_catalog_file()
    try:
        df = pd.read_csv(CATALOG_PATH, dtype=str).fillna("")
    except Exception:
        df = pd.DataFrame(CATALOG_SEED, columns=CATALOG_COLUMNS)
    for col in CATALOG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[CATALOG_COLUMNS]


def append_to_catalog(ticker: str, name: str, asset_type: str, exchange: str,
                      currency: str, notes: str = "Verificado en Yahoo Finance") -> None:
    df = load_catalog()
    df = df[df["ticker"].str.upper() != ticker.upper()]
    df.loc[len(df)] = [ticker, name, asset_type, exchange, currency, notes]
    df.to_csv(CATALOG_PATH, index=False)