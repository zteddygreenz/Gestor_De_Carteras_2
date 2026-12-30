# ============================================================
# CELDA 5 · Benchmarks e IPC
# ============================================================
"""
benchmarks.py — Definición de benchmarks, comparación en euros e IPC / rentabilidad real.

Criterio
--------
* Se prioriza el índice original cuando Yahoo Finance lo publica gratis.
* Para los índices Bloomberg no hay serie original gratuita en Yahoo: se usan ETF
  que replican ese índice, indicándolo siempre como «ETF aproximado».
* Cada benchmark tiene variantes explícitas; el usuario ve en todo momento cuál se
  usa. Si la variante no tiene datos, NO se cambia en silencio a otra: se informa y
  se ofrece importar un CSV.
* Todos los benchmarks se convierten a euros con el mismo motor que la cartera.
* El IPC no es un activo invertible: se muestra como referencia del poder
  adquisitivo y para calcular la rentabilidad real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analytics as an
import config as cfg

IPC_KEY = "IPC"

# Cada variante: ticker de Yahoo, tipo (original/ETF), tipo de rentabilidad declarada y notas.
BENCHMARKS: dict[str, dict] = {
    "SP500": {
        "name": "S&P 500",
        "variants": [
            {"id": "^SP500TR", "ticker": "^SP500TR", "label": "S&P 500 Total Return (índice original)",
             "nature": "Índice original", "return_type": "Rentabilidad total (dividendos brutos reinvertidos)",
             "notes": "Índice en USD; se convierte a EUR con tipos de cambio históricos."},
            {"id": "^GSPC", "ticker": "^GSPC", "label": "S&P 500 (índice original de precios)",
             "nature": "Índice original", "return_type": "Rentabilidad de precio (sin dividendos)",
             "notes": "Infraestima la rentabilidad frente a una cartera con dividendos."},
        ],
    },
    "SX5E": {
        "name": "EURO STOXX 50",
        "variants": [
            {"id": "^STOXX50E", "ticker": "^STOXX50E", "label": "EURO STOXX 50 (índice original de precios)",
             "nature": "Índice original", "return_type": "Rentabilidad de precio (sin dividendos)",
             "notes": "Serie sin dividendos: frente a una cartera con dividendos reinvertidos, el índice "
                      "queda penalizado por su rentabilidad por dividendo. Si necesitas la versión de "
                      "rentabilidad total, usa el ETF o importa la serie en CSV."},
            {"id": "EXW1.DE", "ticker": "EXW1.DE", "label": "iShares Core EURO STOXX 50 UCITS ETF (DE) — ETF aproximado",
             "nature": "ETF aproximado", "return_type": "Rentabilidad total aproximada (precio ajustado por repartos, neto de comisiones)",
             "notes": "Cotiza en Xetra. Incluye la comisión del ETF; la divisa se toma del proveedor."},
        ],
    },
    "MSCIW": {
        "name": "MSCI World",
        "variants": [
            {"id": "IWDA.AS", "ticker": "IWDA.AS", "label": "iShares Core MSCI World UCITS ETF (Acc) — ETF aproximado",
             "nature": "ETF aproximado", "return_type": "Rentabilidad total neta (ETF de acumulación)",
             "notes": "Cotiza en Euronext Amsterdam. Incluye la comisión del ETF. Se usa un ETF porque no se "
                      "ha verificado una serie gratuita del índice original con dividendos en Yahoo Finance."},
            {"id": "URTH", "ticker": "URTH", "label": "iShares MSCI World ETF (EE. UU.) — ETF aproximado",
             "nature": "ETF aproximado", "return_type": "Rentabilidad total aproximada (precio ajustado por repartos)",
             "notes": "Cotiza en EE. UU.; se convierte a EUR con tipos históricos."},
        ],
    },
    "GLOBAGG": {
        "name": "Bloomberg Global Aggregate Bond Index",
        "variants": [
            {"id": "AGGG.L", "ticker": "AGGG.L", "label": "iShares Core Global Aggregate Bond UCITS ETF — ETF aproximado",
             "nature": "ETF aproximado", "return_type": "Rentabilidad total aproximada (precio ajustado por repartos)",
             "notes": "Replica el Bloomberg Global Aggregate. No se ha encontrado el índice original gratis "
                      "en Yahoo Finance. Comprueba en la ficha del ETF la clase (cobertura de divisa o no)."},
        ],
    },
    "USAGGINT": {
        "name": "Bloomberg US Aggregate Bond Index (tramo medio)",
        "variants": [
            {"id": "AGGM", "ticker": "AGGM",
             "label": "iShares 1-10 Year U.S. Aggregate Bond ETF (AGGM) — ETF aproximado",
             "nature": "ETF aproximado", "return_type": "Rentabilidad total aproximada (precio ajustado por repartos)",
             "notes": "Desde septiembre de 2026 replica el Bloomberg Intermediate US Aggregate Index. Antes era "
                      "el iShares Government/Credit Bond ETF (GBF), con otro índice de referencia: el histórico "
                      "anterior NO corresponde exactamente al US Aggregate de tramo medio. Para periodos largos, "
                      "importa la serie del índice en CSV."},
        ],
    },
    IPC_KEY: {
        "name": "IPC de la zona euro (IPCA)",
        "variants": [
            {"id": "HICP:EA", "ticker": None, "label": "IPCA zona euro — nivel del índice (BCE/Eurostat)",
             "nature": "Indicador oficial de precios", "return_type": "No es una rentabilidad: mide la inflación",
             "notes": "Serie mensual; se usa como referencia de poder adquisitivo, no como inversión."},
        ],
    },
}


def benchmark_options() -> dict[str, str]:
    return {k: v["name"] for k, v in BENCHMARKS.items()}


def csv_benchmark_variants() -> list[dict]:
    """Series CSV importadas como benchmark (disponibles en cualquier benchmark)."""
    metas = cfg.all_meta(["benchmark"])
    out = []
    for _, m in metas[metas["source"] == "CSV"].iterrows():
        out.append({"id": m["series_id"], "ticker": None, "series_id": m["series_id"],
                    "label": f"{m['name']} — serie CSV importada", "nature": "Serie CSV del usuario",
                    "return_type": "Rentabilidad total (según el CSV)" if m["is_total_return"]
                    else "Rentabilidad de precio (según el CSV)",
                    "notes": "Serie aportada por el usuario; su calidad depende del archivo importado."})
    return out


def variants_for(key: str) -> list[dict]:
    base = [dict(v) for v in BENCHMARKS[key]["variants"]]
    if key != IPC_KEY:
        base += csv_benchmark_variants()
    for v in base:
        v.setdefault("series_id", f"YF:{v['ticker']}" if v.get("ticker") else v["id"])
    return base


def variant_status(variant: dict) -> dict:
    meta = cfg.get_meta(variant["series_id"]) or {}
    first, last, n = cfg.series_date_range(variant["series_id"])
    return {"available": n > 1, "first": first, "last": last, "n": n,
            "status": meta.get("status"), "message": meta.get("message"),
            "currency": meta.get("currency"), "source": meta.get("source")}


def benchmark_series_eur(variant: dict, fx_preference: str) -> tuple[pd.Series, dict, list[str]]:
    """Serie del benchmark en EUR + ficha descriptiva."""
    sid = variant["series_id"]
    eur, info, warnings = an.get_series_in_eur(sid, fx_preference, prefer_adjusted=True)
    meta = cfg.get_meta(sid) or {}
    if eur.empty and meta.get("message"):
        # Se muestra el motivo real que devolvió el proveedor en la última descarga.
        warnings.append(f"Última respuesta de {meta.get('source') or 'la fuente'} para "
                        f"{variant.get('ticker') or sid}: {meta['message']}")
    sheet = {
        "Benchmark": variant["label"],
        "Naturaleza": variant["nature"],
        "Fuente de datos": meta.get("source") or "—",
        "Identificador": variant.get("ticker") or sid,
        "Divisa original": meta.get("currency") or "—",
        "Divisa de comparación": "EUR",
        "Conversión": info.get("fx_source", "—"),
        "Tipo de rentabilidad": variant["return_type"],
        "Limitaciones": variant["notes"],
        "Datos disponibles": f"{meta.get('first_date') or '—'} a {meta.get('last_date') or '—'}",
    }
    # Si el proveedor no publica precio ajustado, lo que se usa es rentabilidad de precio.
    if "precio" in info.get("return_type", "").lower() and "total" in variant["return_type"].lower() \
            and variant["nature"] == "ETF aproximado":
        sheet["Tipo de rentabilidad"] = info["return_type"]
        warnings.append("El ETF de referencia no tiene precio ajustado en los datos: se compara solo el precio.")
    return eur, sheet, warnings


def compare_with_benchmark(port_values: pd.Series, bench_eur: pd.Series) -> dict:
    """Alinea cartera y benchmark en un periodo común y los rebasa a 100."""
    out = {"ok": False, "warnings": []}
    if port_values.empty or bench_eur.empty:
        out["warnings"].append("No hay datos suficientes del benchmark para compararlo.")
        return out
    b = an.to_business_calendar(bench_eur, port_values.index[0], port_values.index[-1]).reindex(port_values.index)
    both = port_values.notna() & b.notna()
    if both.sum() < 2:
        out["warnings"].append("La cartera y el benchmark no tienen un periodo común suficiente.")
        return out
    idx = both[both].index
    out.update(ok=True, start=idx[0], end=idx[-1], bench=an.rebase(b.loc[idx]),
               portfolio=an.rebase(port_values.loc[idx]),
               coverage=float(both.mean()))
    return out


# ---------------------------------------------------------------------------
# IPC y rentabilidad real
# ---------------------------------------------------------------------------
def get_hicp() -> tuple[pd.Series, dict]:
    frame = cfg.read_frame("HICP:EA")
    meta = cfg.get_meta("HICP:EA") or {}
    s = frame["close"].dropna() if not frame.empty else pd.Series(dtype=float)
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp()
    return s, meta


def hicp_daily(start, end) -> pd.Series:
    """IPCA en días hábiles: cada día toma el índice de su mes. Tras el último mes
    publicado la serie queda vacía (no se extrapola)."""
    s, _ = get_hicp()
    cal = pd.bdate_range(start, end)
    if s.empty or len(cal) == 0:
        return pd.Series(index=cal, dtype=float)
    months = cal.to_period("M").to_timestamp()
    return pd.Series(s.reindex(months).values, index=cal)


def inflation_between(start, end) -> dict:
    """Convención: el nivel de precios de una fecha es el IPCA (media mensual) de su mes.
    Inflación acumulada = IPC(mes final) / IPC(mes inicial) - 1.
    Si el mes final aún no se ha publicado, se usa el último publicado y se marca como incompleta."""
    s, meta = get_hicp()
    out = {"ok": False, "complete": False, "warnings": [], "source": meta.get("ticker") or "—"}
    if s.empty:
        out["warnings"].append("No hay datos del IPCA. Pulsa «Actualizar datos».")
        return out
    m0 = pd.Timestamp(start).to_period("M").to_timestamp()
    m1 = pd.Timestamp(end).to_period("M").to_timestamp()
    if m0 not in s.index:
        out["warnings"].append(f"El IPCA no está disponible para {m0:%m/%Y} "
                               f"(serie desde {s.index.min():%m/%Y}). No se calcula la inflación.")
        return out
    if m1 in s.index:
        end_month, complete = m1, True
    else:
        avail = s[s.index <= m1]
        end_month, complete = avail.index.max(), False
        out["warnings"].append(f"El IPCA de {m1:%m/%Y} aún no se ha publicado. La inflación se mide hasta "
                               f"{end_month:%m/%Y}, por lo que la rentabilidad real es aproximada.")
    if end_month < m0:
        out["warnings"].append("No hay IPCA posterior al mes inicial.")
        return out
    i0, i1 = float(s.loc[m0]), float(s.loc[end_month])
    out.update(ok=True, complete=complete, start_month=m0, end_month=end_month,
               ipc_start=i0, ipc_end=i1, inflation=i1 / i0 - 1)
    return out


def real_return(nominal: float | None, inflation: float | None) -> float | None:
    """Rentabilidad real = (1 + nominal) / (1 + inflación) - 1."""
    if nominal is None or inflation is None:
        return None
    return (1 + nominal) / (1 + inflation) - 1