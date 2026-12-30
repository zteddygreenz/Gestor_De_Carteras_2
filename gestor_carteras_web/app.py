# ============================================================
# CELDA 6 · Aplicación Streamlit: navegación y Cartera principal
# ============================================================
"""
app.py — Interfaz Streamlit de «Mi Cartera».
Se ejecuta con: streamlit run app.py  (la Celda 7 lo hace por ti).

Tres hojas dentro de la misma aplicación, con un menú superior:
  1. Cartera principal          (esta misma página)
  2. Simulación de Montecarlo   (page_montecarlo.py)
  3. Creador de carteras        (page_creador.py)
La configuración y los resultados se guardan en la sesión o en SQLite, de modo que
se conservan al cambiar de hoja.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import benchmarks as bm
import config as cfg
import data_sources as ds
import extras as ex
import quant as q
import ui
from ui import C, fmt_num, fmt_pct, kpi, num, pct, show_messages, style_signed

CSV_CONTENT = ["Precios o valores", "Rendimientos en %", "Rendimientos en tanto por uno"]
CSV_UNITS = {"Rendimientos en %": "pct", "Rendimientos en tanto por uno": "frac"}

st.set_page_config(page_title=cfg.APP_NAME, layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

# ---------------------------------------------------------------------------
# Inicialización y preferencias
# ---------------------------------------------------------------------------
cfg.init_db()
ex.init_extras()
q.init()
prefs = {
    "benchmark": cfg.get_setting("benchmark", "SP500"),
    "variant": cfg.get_setting("benchmark_variant", None),
    "start": cfg.get_setting("start_date", (date.today() - timedelta(days=365 * 5)).isoformat()),
    "end_mode": cfg.get_setting("end_mode", "hoy"),
    "end": cfg.get_setting("end_date", date.today().isoformat()),
    "fx": cfg.get_setting("fx_source", "auto"),
    "chart_mode": cfg.get_setting("chart_mode", "Índice base 100"),
    "extra_benchmarks": cfg.get_setting("extra_benchmarks", []),
    "compare_saved": cfg.get_setting("compare_saved", []),
    "rf_mode": cfg.get_setting("rf_mode", "ecb"),
    "rf_manual": float(cfg.get_setting("rf_manual", 2.0)),
    "risk_freq": cfg.get_setting("risk_freq", "W"),
}


def save_pref(key, value):
    if cfg.get_setting(key) != value:
        cfg.set_setting(key, value)


portfolio = cfg.load_portfolio()


def rename_assets(names: dict) -> None:
    """Cambia el nombre visible de los activos de la cartera actual."""
    with cfg.connect() as con:
        for sid_, name_ in names.items():
            con.execute("UPDATE portfolio_assets SET name=? WHERE series_id=?", (name_, sid_))
    cfg.persist_to_storage()


def required_benchmark_tickers(bkey: str, variant_id: str | None) -> list[str]:
    if bkey == bm.IPC_KEY:
        return []
    for v in bm.variants_for(bkey):
        if v["id"] == variant_id and v.get("ticker"):
            return [v["ticker"]]
    first = bm.variants_for(bkey)[0]
    return [first["ticker"]] if first.get("ticker") else []


def default_variant(key: str) -> dict:
    """Serie por defecto de un benchmark adicional: la primera de su lista (se muestra su nombre)."""
    return bm.variants_for(key)[0]


def saved_asset_sids(names: list[str]) -> list[str]:
    sids = []
    for n in names:
        sids += ex.get_saved(n)["series_id"].tolist()
    return sids


def run_update(force: bool):
    bar = st.progress(0.0, text="Comprobando datos nuevos…")
    try:
        all_saved = ex.list_saved()["name"].tolist()
        assets_to_check = list(dict.fromkeys(portfolio["series_id"].tolist() + saved_asset_sids(all_saved)))
        tickers = required_benchmark_tickers(prefs["benchmark"], prefs["variant"])
        for k_ in prefs["extra_benchmarks"]:
            if k_ in bm.BENCHMARKS and k_ != bm.IPC_KEY and default_variant(k_).get("ticker"):
                tickers.append(default_variant(k_)["ticker"])
        results = ds.update_all(assets_to_check, list(dict.fromkeys(tickers)),
                                force=force, progress=lambda f, t: bar.progress(min(max(f, 0.0), 1.0), text=t))
        results += ex.update_risk_free(force=force)
        results += q.update_yields(force=force)
    finally:
        bar.empty()
    st.session_state["last_results"] = results
    st.cache_data.clear()
    return results


# ---------------------------------------------------------------------------
# Barra lateral: actualización, estado y preferencias (común a las tres hojas)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='mc-side-label' style='border-top:none;margin-top:0;padding-top:0'>Datos</div>",
                unsafe_allow_html=True)
    force_clicked = st.button("Actualizar datos", type="primary", width="stretch", icon=":material/sync:",
                              help="Fuerza la comprobación y descarga de las últimas observaciones publicadas.")

if force_clicked:
    res = run_update(force=True)
    errs = [r for r in res if not r["ok"]]
    if errs:
        st.toast(f"Actualización con {len(errs)} incidencias. Revisa «Datos y estado».")
    else:
        st.toast("Datos comprobados y actualizados.")
elif not st.session_state.get("auto_checked"):
    st.session_state["auto_checked"] = True
    run_update(force=False)

with st.sidebar:
    last_ok = cfg.get_setting("last_successful_update_utc")
    st.markdown(f"<div class='mc-side-stat'><div class='mc-kpi-label'>Última actualización correcta</div>"
                f"<b>{cfg.to_local_str(last_ok)}</b></div>", unsafe_allow_html=True)
    last_res = st.session_state.get("last_results", [])
    n_err = sum(1 for r in last_res if not r["ok"])
    n_new = sum(r.get("new_rows", 0) for r in last_res if r["ok"])
    if last_res:
        st.caption(f"Última comprobación: {len(last_res)} series · {n_new} observaciones nuevas"
                   + (f" · {n_err} con error" if n_err else ""))
    st.caption("Los datos no son en tiempo real: dependen de cuándo publica cada proveedor "
               "(Yahoo Finance tras el cierre de cada mercado; BCE en días hábiles hacia las 16:00 CET; "
               "IPCA mensual).")
    ui.side_label("Divisas")
    fx_labels = {"auto": "Automático (Yahoo; BCE si Yahoo no cubre)", "yahoo": "Yahoo Finance", "ecb": "BCE"}
    fx_choice = st.radio("Tipos de cambio", list(fx_labels), index=list(fx_labels).index(prefs["fx"]),
                         format_func=fx_labels.get)
    save_pref("fx_source", fx_choice)
    prefs["fx"] = fx_choice
    ui.side_label("Riesgo y rentabilidad")
    rf_labels = {"ecb": "BCE: EONIA / €STR (histórico diario)", "manual": "Tipo fijo"}
    rf_choice = st.radio("Tipo sin riesgo (Sharpe y alfa)", list(rf_labels),
                         index=list(rf_labels).index(prefs["rf_mode"]) if prefs["rf_mode"] in rf_labels else 0,
                         format_func=rf_labels.get)
    rf_manual = st.number_input("Tipo fijo anual (%)", value=prefs["rf_manual"], step=0.25, format="%.2f",
                                help="Se usa si eliges «Tipo fijo» o para fechas sin dato del BCE.")
    freq_labels = {"W": "Semanal (recomendada)", "D": "Diaria"}
    risk_freq = st.radio("Frecuencia para Sharpe, beta y alfa", list(freq_labels),
                         index=list(freq_labels).index(prefs["risk_freq"]) if prefs["risk_freq"] in freq_labels else 0,
                         format_func=freq_labels.get, horizontal=True,
                         help="Con datos diarios, mercados con horarios distintos infraestiman la beta.")
    save_pref("rf_mode", rf_choice)
    save_pref("rf_manual", float(rf_manual))
    save_pref("risk_freq", risk_freq)
    prefs["rf_mode"], prefs["rf_manual"], prefs["risk_freq"] = rf_choice, float(rf_manual), risk_freq
    ui.side_label("Almacenamiento")
    if cfg.IS_PERSISTENT:
        st.caption(f"Almacenamiento persistente: `{cfg.DATA_DIR}`")
    else:
        st.warning("El disco del servidor es temporal: descarga una copia después de hacer cambios "
                   "y restáurala si la app aparece vacía.")
    st.download_button("Descargar copia", data=cfg.export_db_bytes, file_name="mi_cartera.sqlite",
                       mime="application/octet-stream", width="stretch", icon=":material/download:")
    backup = st.file_uploader("Restaurar copia", type=["sqlite"], key="backup_upload")
    if backup is not None and st.button("Restaurar", width="stretch"):
        try:
            cfg.import_db_bytes(backup.getvalue())
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.cache_data.clear()
            st.session_state.clear()
            st.rerun()


# ---------------------------------------------------------------------------
# Navegación entre hojas
# ---------------------------------------------------------------------------
PAGES = ["Cartera principal", "Simulación de Montecarlo", "Creador de carteras"]
if "goto_page" in st.session_state:                      # p. ej. tras transferir una cartera
    st.session_state["nav_page"] = st.session_state.pop("goto_page")
if st.session_state.get("nav_page") not in PAGES:
    st.session_state["nav_page"] = st.session_state.get("last_page", PAGES[0])

PAGE_ICONS = {"Cartera principal": ":material/donut_large:", "Simulación de Montecarlo": ":material/ssid_chart:",
              "Creador de carteras": ":material/tune:"}
with st.container(key="hdr"):
    h1, h2 = st.columns([1, 1.9], vertical_alignment="center")
    h1.markdown(ui.brand(), unsafe_allow_html=True)
    with h2:
        page = st.segmented_control("Hoja", PAGES, key="nav_page", label_visibility="collapsed",
                                    format_func=lambda p_: f"{PAGE_ICONS[p_]} {p_}")
page = page or st.session_state.get("last_page", PAGES[0])
st.session_state["last_page"] = page

ctx = {"prefs": prefs, "save_pref": save_pref}

if page == "Simulación de Montecarlo":
    import page_montecarlo
    page_montecarlo.render(ctx)
    st.stop()
if page == "Creador de carteras":
    import page_creador
    page_creador.render(ctx)
    st.stop()


# ===========================================================================
# HOJA 1 · CARTERA PRINCIPAL
# ===========================================================================
ui.page_intro("Cartera principal", "Evolución de tu cartera en euros, comparada con benchmarks, otras carteras e inflación.")
with ui.card("filtros"):
    ui.section("Periodo y referencias", "Elige las fechas y con qué series quieres comparar tu cartera.")
    c1, c2, c3, c4 = st.columns([1, 1, 1.3, 2])
    start_input = c1.date_input("Fecha inicial", value=pd.Timestamp(prefs["start"]).date(),
                                min_value=date(1970, 1, 1), max_value=date.today(), format="DD/MM/YYYY")
    end_default = date.today() if prefs["end_mode"] == "hoy" else pd.Timestamp(prefs["end"]).date()
    end_input = c2.date_input("Fecha final", value=min(end_default, date.today()),
                              min_value=date(1970, 1, 2), max_value=date.today(), format="DD/MM/YYYY")
    bopts = bm.benchmark_options()
    bkey = c3.selectbox("Benchmark", list(bopts), index=list(bopts).index(prefs["benchmark"])
                        if prefs["benchmark"] in bopts else 0, format_func=bopts.get)
    variants = bm.variants_for(bkey)
    vids = [v["id"] for v in variants]
    vidx = vids.index(prefs["variant"]) if prefs["variant"] in vids else 0
    variant_id = c4.selectbox("Serie del benchmark", vids, index=vidx,
                              format_func=lambda i: next(v["label"] for v in variants if v["id"] == i))
    variant = next(v for v in variants if v["id"] == variant_id)

    saved_list = ex.list_saved()
    e1, e2 = st.columns([2, 1.3])
    extra_opts = [k_ for k_ in bopts if k_ not in (bkey, bm.IPC_KEY)]
    extra_sel = e1.multiselect("Benchmarks adicionales para comparar", extra_opts,
                               default=[k_ for k_ in prefs["extra_benchmarks"] if k_ in extra_opts],
                               format_func=lambda k_: f"{bopts[k_]} · {default_variant(k_)['label']}")
    saved_names = saved_list["name"].tolist()
    saved_sel = e2.multiselect("Carteras guardadas para comparar", saved_names,
                               default=[n for n in prefs["compare_saved"] if n in saved_names],
                               max_selections=ex.MAX_SAVED_PORTFOLIOS)
    save_pref("extra_benchmarks", extra_sel)
    save_pref("compare_saved", saved_sel)
    prefs["extra_benchmarks"], prefs["compare_saved"] = extra_sel, saved_sel
    # Descarga inmediata de los benchmarks adicionales que aún no están en caché.
    for k_ in extra_sel:
        v_ = default_variant(k_)
        if v_.get("ticker") and not bm.variant_status(v_)["available"] \
                and not st.session_state.get(f"tried_{v_['series_id']}"):
            st.session_state[f"tried_{v_['series_id']}"] = True
            with st.spinner(f"Descargando {v_['label']}…"):
                ds.update_yahoo_series(v_["ticker"], kind="benchmark")
                m_ = cfg.get_meta(v_["series_id"]) or {}
                if m_.get("currency") and m_["currency"] != cfg.BASE_CURRENCY:
                    ds.update_fx_yahoo(m_["currency"])
                    ds.update_fx_ecb(m_["currency"])
                cfg.persist_to_storage()
                st.cache_data.clear()

save_pref("start_date", start_input.isoformat())
save_pref("end_mode", "hoy" if end_input == date.today() else "fija")
save_pref("end_date", end_input.isoformat())
if bkey != prefs["benchmark"] or variant_id != prefs["variant"]:
    save_pref("benchmark", bkey)
    save_pref("benchmark_variant", variant_id)
    prefs["benchmark"], prefs["variant"] = bkey, variant_id
    if variant.get("ticker") and not bm.variant_status(variant)["available"]:
        with st.spinner(f"Descargando {variant['label']}…"):
            ds.update_yahoo_series(variant["ticker"], kind="benchmark")
            meta = cfg.get_meta(variant["series_id"]) or {}
            if meta.get("currency") and meta["currency"] != cfg.BASE_CURRENCY:
                ds.update_fx_yahoo(meta["currency"])
                ds.update_fx_ecb(meta["currency"])
            cfg.persist_to_storage()
            st.cache_data.clear()

if start_input >= end_input:
    st.error("La fecha inicial debe ser anterior a la fecha final.")
    st.stop()


# ---------------------------------------------------------------------------
# Cálculos (cacheados por versión de datos)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_portfolio(assets_records: tuple, start: str, end: str, fx: str, version: int):
    assets = pd.DataFrame(list(assets_records), columns=["series_id", "name", "weight"])
    return an.build_portfolio(assets, start, end, fx)


@st.cache_data(show_spinner=False)
def cached_benchmark(variant_items: tuple, fx: str, version: int):
    return bm.benchmark_series_eur(dict(variant_items), fx)


version = cfg.data_version()
assets_records = tuple((r.series_id, r.name or r.ticker, float(r.weight)) for r in portfolio.itertuples())
start_ts, end_ts = pd.Timestamp(start_input), pd.Timestamp(end_input)

port = None
bench_cmp = None
bench_sheet = {}
bench_warn: list[str] = []
analysis_start, analysis_end = start_ts, end_ts

if portfolio.empty:
    st.info("Tu cartera está vacía. Añade activos en la pestaña «Añadir activos» y asigna pesos que sumen 100 %.")
else:
    with st.spinner("Calculando la cartera…"):
        port = cached_portfolio(assets_records, start_ts.isoformat(), end_ts.isoformat(), prefs["fx"], version)
    if port.ok and bkey != bm.IPC_KEY:
        b_eur, bench_sheet, bench_warn = cached_benchmark(tuple(sorted(variant.items())), prefs["fx"], version)
        if b_eur.empty:
            st.warning(f"No hay datos utilizables de «{variant['label']}». No se sustituye por otro benchmark: "
                       "pulsa «Actualizar datos», elige otra serie o importa un CSV en «Benchmark».")
        else:
            cmp_ = bm.compare_with_benchmark(port.values, b_eur)
            bench_warn += cmp_["warnings"]
            if cmp_["ok"]:
                # Si el benchmark acorta el periodo, se reconstruye la cartera desde el inicio común.
                if cmp_["start"] > port.eff_start or cmp_["end"] < port.eff_end:
                    bench_warn.append(f"Para comparar en fechas homogéneas, el análisis se limita al periodo "
                                      f"común {cmp_['start']:%d/%m/%Y} – {cmp_['end']:%d/%m/%Y}, en el que "
                                      "existen datos de la cartera y del benchmark.")
                    port = cached_portfolio(assets_records, cmp_["start"].isoformat(),
                                            cmp_["end"].isoformat(), prefs["fx"], version)
                    if port.ok:
                        cmp_ = bm.compare_with_benchmark(port.values, b_eur)
                bench_cmp = cmp_ if cmp_.get("ok") else None
    if port is not None and port.ok:
        analysis_start, analysis_end = port.eff_start, port.eff_end

metrics = an.compute_metrics(port.values) if port is not None and port.ok else None
infl = bm.inflation_between(analysis_start, analysis_end)
real = bm.real_return(metrics["cum_return"] if metrics else None, infl.get("inflation") if infl["ok"] else None)

# ---------------------------------------------------------------------------
# Valor de la cartera
# ---------------------------------------------------------------------------
if port is not None and not port.ok:
    show_messages(port.warnings, port.errors, "Detalles")
if metrics:
    kv = st.columns([1.3, 3])
    kpi(kv[0], "Valor de la cartera", num(port.values.iloc[-1]) + " €",
        f"sobre 100 € iniciales · {analysis_start:%d/%m/%Y} – {analysis_end:%d/%m/%Y}", big=True)


# ---------------------------------------------------------------------------
# Comparativa: cartera, benchmarks y carteras guardadas en un periodo común
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_comparison(assets_records: tuple, saved_items: tuple, bench_items: tuple,
                      start: str, end: str, fx: str, version: int) -> dict:
    """Las carteras (comprar y mantener) se reconstruyen desde el inicio común, de modo que
    los pesos iniciales se aplican ese día; los benchmarks se rebasan a 100 en esa fecha."""
    warnings: list[str] = []
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    raw: dict[str, pd.Series] = {}
    kinds: dict[str, str] = {}
    port_defs: dict[str, tuple] = {"Mi cartera": assets_records}
    for name, recs in saved_items:
        port_defs[f"Cartera guardada: {name}"] = recs
    for name, recs in port_defs.items():
        r = cached_portfolio(recs, start, end, fx, version)
        if r.ok:
            raw[name] = r.values
            kinds[name] = "Cartera"
        else:
            warnings.append(f"{name}: no se puede calcular ({' '.join(r.errors)})")
    bench_eur: dict[str, pd.Series] = {}
    for name, items in bench_items:
        eur, _, w = cached_benchmark(items, fx, version)
        if eur.empty:
            warnings.append(f"{name}: sin datos utilizables; no se incluye (no se sustituye por otra serie).")
            continue
        cal = an.to_business_calendar(eur, s0, e0).dropna()
        if len(cal) < 2:
            warnings.append(f"{name}: sin datos en el periodo elegido.")
            continue
        bench_eur[name] = eur
        raw[name] = cal
        kinds[name] = "Benchmark"
    if "Mi cartera" not in raw:
        return {"ok": False, "warnings": warnings}
    cs, ce, k_start, k_end = ex.common_window(raw)
    if cs is None or cs >= ce:
        warnings.append("Las series seleccionadas no tienen un periodo común.")
        return {"ok": False, "warnings": warnings}
    if k_start != "Mi cartera" and cs > raw["Mi cartera"].index[0] + pd.Timedelta(days=7):
        warnings.append(f"El periodo común empieza el {cs:%d/%m/%Y} porque «{k_start}» no tiene datos antes.")
    if k_end != "Mi cartera" and ce < raw["Mi cartera"].index[-1] - pd.Timedelta(days=7):
        warnings.append(f"El periodo común termina el {ce:%d/%m/%Y} por «{k_end}».")
    aligned: dict[str, pd.Series] = {}
    for name, recs in port_defs.items():
        if name in raw:
            r = cached_portfolio(recs, cs.isoformat(), ce.isoformat(), fx, version)
            if r.ok:
                aligned[name] = r.values
    base_idx = aligned["Mi cartera"].index
    for name, eur in bench_eur.items():
        aligned[name] = an.to_business_calendar(eur, base_idx[0], base_idx[-1]).reindex(base_idx)
    df = pd.DataFrame(aligned).dropna()
    if len(df) < 2:
        warnings.append("Menos de dos fechas comunes a todas las series.")
        return {"ok": False, "warnings": warnings}
    return {"ok": True, "df": df, "kinds": kinds, "start": df.index[0], "end": df.index[-1],
            "warnings": warnings}


comparison = None
if port is not None and port.ok:
    bench_items = []
    if bkey != bm.IPC_KEY:
        bench_items.append((f"{bopts[bkey]} (principal)", tuple(sorted(variant.items()))))
    for k_ in prefs["extra_benchmarks"]:
        bench_items.append((bopts[k_], tuple(sorted(default_variant(k_).items()))))
    saved_items = []
    for n_ in prefs["compare_saved"]:
        sa = ex.get_saved(n_)
        if not sa.empty:
            saved_items.append((n_, tuple((r.series_id, r.name or r.ticker, float(r.weight))
                                          for r in sa.itertuples())))
    with st.spinner("Preparando la comparativa…"):
        comparison = cached_comparison(assets_records, tuple(saved_items), tuple(bench_items),
                                       start_ts.isoformat(), end_ts.isoformat(), prefs["fx"], version)

    with ui.card("comparativa"):
        ui.section("Comparativa", "Rentabilidad, riesgo y eficiencia de tu cartera frente a las series elegidas.")
        if not comparison["ok"]:
            for w in comparison["warnings"]:
                st.warning(w)
        else:
            cdf = comparison["df"]
            ref_name = next((c for c in cdf.columns if comparison["kinds"].get(c) == "Benchmark"), None)
            infl_c = bm.inflation_between(comparison["start"], comparison["end"])
            table = ex.comparison_table({c: cdf[c] for c in cdf.columns}, comparison["kinds"], ref_name,
                                        prefs["rf_mode"], prefs["rf_manual"], prefs["risk_freq"],
                                        infl_c["inflation"] if infl_c["ok"] else None)
            st.markdown(f"<p class='mc-sub'>Periodo común: <b>{comparison['start']:%d/%m/%Y}</b> – "
                        f"<b>{comparison['end']:%d/%m/%Y}</b> · todas las series en EUR · beta y alfa frente a "
                        f"<b>{ref_name or 'n/d'}</b> · frecuencia {'semanal' if prefs['risk_freq'] == 'W' else 'diaria'}"
                        "</p>", unsafe_allow_html=True)
            pct_cols = ["Rent. acumulada", "Rent. anualizada", "Máx. caída", "Rent. real", "Alfa Jensen (anual)"]
            signed_cols = ["Rent. acumulada", "Rent. anualizada", "Máx. caída",
                           "Rent. real", "Sharpe", "Alfa Jensen (anual)"]
            styler = (table.style
                      .format({c: fmt_pct for c in pct_cols}
                              | {"Volatilidad": lambda x: fmt_pct(x).replace("+", ""), "Sharpe": fmt_num, "Beta": fmt_num})
                      .map(style_signed, subset=signed_cols)
                      .set_properties(subset=["Serie"], **{"font-weight": "600"}))
            st.dataframe(styler, hide_index=True, width="stretch")
            if len(table) > 1:
                base_row = table.iloc[0]
                diff = pd.DataFrame({
                    "Serie": table["Serie"].iloc[1:],
                    "Diferencia rent. acumulada (p.p.)": (base_row["Rent. acumulada"]
                                                          - table["Rent. acumulada"].iloc[1:]) * 100,
                    "Diferencia rent. anualizada (p.p.)": [
                        (base_row["Rent. anualizada"] - x) * 100
                        if base_row["Rent. anualizada"] is not None and x is not None and np.isfinite(x) else None
                        for x in table["Rent. anualizada"].iloc[1:]],
                })
                st.caption("Mi cartera frente a cada serie (positivo = mi cartera lo hace mejor)")
                st.dataframe(diff.style.format({c: (lambda x: "n/d" if x is None or not np.isfinite(x)
                                                     else f"{x:+.2f}".replace(".", ","))
                                                for c in diff.columns[1:]})
                             .map(style_signed, subset=list(diff.columns[1:])),
                             hide_index=True, width="stretch")
            figc = go.Figure()
            palette = [C["navy"], C["steel"], C["inflation"], "#3E7CB1", C["slate"], "#6C5B7B",
                       "#2F4858", "#B4C5D6", "#7A8B99", "#4F6D7A", "#13315C"]
            for i, c in enumerate(cdf.columns):
                is_port = comparison["kinds"].get(c) == "Cartera"
                figc.add_trace(go.Scatter(x=cdf.index, y=an.rebase(cdf[c]), name=c, mode="lines",
                                          line=dict(color=palette[i % len(palette)], width=2.4 if i == 0 else 1.6,
                                                    dash="solid" if is_port else "dot"),
                                          hovertemplate="%{y:.2f}<extra>" + c + "</extra>"))
            st.plotly_chart(ui.base_layout(figc, "Índice (base 100 al inicio del periodo común)", 460),
                            width="stretch", config=ui.PLOT_CONFIG)
            show_messages(comparison["warnings"] + infl_c.get("warnings", [])
                          + (port.warnings if port is not None else []) + bench_warn,
                          [], "Avisos de la comparativa")


# ---------------------------------------------------------------------------
# Edición de una cartera guardada
# ---------------------------------------------------------------------------
def editing_banner(where: str) -> None:
    name = cfg.get_setting("editing_saved")
    if not name or name not in ex.list_saved()["name"].tolist():
        return
    b1, b2, b3 = st.columns([3, 1.4, 1])
    b1.info(f"Estás editando la cartera guardada «{name}». Añade o elimina activos y ajusta sus pesos; "
            "después pulsa «Guardar cambios en la cartera guardada».")
    if b2.button("Guardar cambios en la cartera guardada", type="primary", width="stretch",
                 key=f"edit_save_{where}"):
        ok_, msg_ = ex.save_portfolio(name, cfg.load_portfolio())
        (st.success if ok_ else st.error)(msg_)
    if b3.button("Terminar edición", width="stretch", key=f"edit_stop_{where}"):
        cfg.set_setting("editing_saved", None)
        st.rerun()


# ---------------------------------------------------------------------------
# Pestañas
# ---------------------------------------------------------------------------
with ui.card("detalle"):
    ui.section("Detalle de la cartera", "Composición, gestión de activos, benchmark, inflación y estado de los datos.")
    tab_comp, tab_add, tab_bench, tab_infl, tab_assets, tab_saved, tab_data = st.tabs(
        [":material/pie_chart: Composición", ":material/add_circle: Añadir activos", ":material/flag: Benchmark",
         ":material/trending_up: Inflación", ":material/stacked_line_chart: Activos individuales",
         ":material/folder_open: Mis carteras", ":material/database: Datos y estado"])

    # --- Composición ----------------------------------------------------------
    with tab_comp:
        editing_banner("comp")
        if portfolio.empty:
            st.caption("Sin activos.")
        else:
            ok_port = port is not None and port.ok
            price_rows = []
            for r in portfolio.itertuples():
                meta = cfg.get_meta(r.series_id) or {}
                fr = cfg.read_frame(r.series_id)
                close = fr["close"].dropna()
                if ok_port:
                    close = close[close.index <= port.eff_end]
                divisor = float(meta.get("price_divisor") or 1.0)
                last_px = float(close.iloc[-1]) / divisor if len(close) else None
                prev_px = float(close.iloc[-2]) / divisor if len(close) > 1 else None
                price_rows.append({
                    "Activo": r.name, "Ticker": r.ticker,
                    "Último precio": last_px,
                    "Divisa": ui.ccy_label(r.series_id, r.currency),
                    "Fecha del precio": close.index[-1].strftime("%d/%m/%Y") if len(close) else "—",
                    "Variación último día": (last_px / prev_px - 1) if last_px and prev_px else None,
                    "Rentabilidad del periodo (EUR)": float(port.asset_returns.get(r.series_id, np.nan)) if ok_port else None,
                    "Peso inicial": float(r.weight) / 100,
                    "Peso actual": float(port.current_weights.get(r.series_id, np.nan)) if ok_port else None,
                })
            ptab = pd.DataFrame(price_rows)
            st.markdown("##### Activos de la cartera")
            st.dataframe(
                ptab.style
                .format({"Último precio": lambda x: "n/d" if x is None or not np.isfinite(x) else num(x, 2),
                         "Variación último día": fmt_pct, "Rentabilidad del periodo (EUR)": fmt_pct,
                         "Peso inicial": lambda x: fmt_pct(x).replace("+", ""),
                         "Peso actual": lambda x: fmt_pct(x).replace("+", "")})
                .map(style_signed, subset=["Variación último día", "Rentabilidad del periodo (EUR)"])
                .set_properties(subset=["Activo"], **{"font-weight": "600"}),
                hide_index=True, width="stretch")
            st.caption("Último precio: cierre publicado por el proveedor en su divisa (sin ajustar), en la fecha final "
                       "del análisis. Rentabilidad del periodo: total en euros (dividendos incluidos si hay precio ajustado).")

            pie_cols = st.columns(2)
            pie_colors = cfg.ASSET_LINE_COLORS
            labels = [f"{r.name} ({r.ticker})" for r in portfolio.itertuples()]

            def donut(values, title):
                figp = go.Figure(go.Pie(labels=labels, values=values, hole=0.55, sort=False,
                                        marker=dict(colors=pie_colors[:len(labels)] if len(labels) <= len(pie_colors)
                                                    else None, line=dict(color="white", width=2)),
                                        textinfo="percent", hovertemplate="%{label}<br>%{percent}<extra></extra>"))
                figp.update_layout(template=ui.PLOT_TEMPLATE, height=360, margin=dict(l=10, r=10, t=40, b=10),
                                   title=dict(text=title, font=dict(size=14, color=C["navy"])),
                                   legend=dict(orientation="v", font=dict(size=11)),
                                   font=dict(family="Inter, system-ui, sans-serif", color=C["text"]))
                return figp

            pie_cols[0].plotly_chart(donut(portfolio["weight"].astype(float).values, "Pesos iniciales"),
                                     width="stretch", config=ui.PLOT_CONFIG)
            if ok_port:
                cw = [float(port.current_weights.get(sid, 0.0)) * 100 for sid in portfolio["series_id"]]
                pie_cols[1].plotly_chart(donut(cw, f"Pesos actuales ({port.eff_end:%d/%m/%Y}), tras la deriva"),
                                         width="stretch", config=ui.PLOT_CONFIG)
            st.markdown("##### Editar pesos")
            rows = []
            for r in portfolio.itertuples():
                meta = cfg.get_meta(r.series_id) or {}
                info = port.asset_info.get(r.series_id, {}) if port is not None else {}
                ok = port is not None and port.ok
                rows.append({
                    "Eliminar": False,
                    "Nombre": r.name, "Ticker": r.ticker, "Tipo": r.asset_type, "Mercado": r.exchange,
                    "Divisa": ui.ccy_label(r.series_id, r.currency),
                    "Peso inicial (%)": float(r.weight),
                    "Peso actual (%)": float(port.current_weights.get(r.series_id, np.nan) * 100) if ok else None,
                    "Rentabilidad (EUR)": float(port.asset_returns.get(r.series_id, np.nan) * 100) if ok else None,
                    "Rentabilidad usada": info.get("return_type", "—"),
                    "Fuente": r.source, "series_id": r.series_id,
                })
            table_w = pd.DataFrame(rows)
            edited = st.data_editor(
                table_w, hide_index=True, width="stretch", key="comp_editor",
                disabled=[c for c in table_w.columns if c not in ("Eliminar", "Nombre", "Peso inicial (%)")],
                column_order=[c for c in table_w.columns if c != "series_id"],
                column_config={
                    "Eliminar": st.column_config.CheckboxColumn(width="small"),
                    "Nombre": st.column_config.TextColumn(help="Puedes cambiar el nombre con el que se ve el activo."),
                    "Peso inicial (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5, format="%.2f"),
                    "Peso actual (%)": st.column_config.NumberColumn(format="%.2f", help="Peso tras la deriva de precios (sin reequilibrio)"),
                    "Rentabilidad (EUR)": st.column_config.NumberColumn(format="%+.2f %%", help="Periodo efectivo, en euros"),
                })
            keep = edited[~edited["Eliminar"]]
            total = float(keep["Peso inicial (%)"].sum()) if len(keep) else 0.0
            b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.2, 3])
            if abs(total - 100) > 0.01:
                b4.error(f"Los pesos suman {num(total)} %. Deben sumar 100 %.")
            else:
                b4.success("Los pesos suman 100 %.")
            if b1.button("Guardar cambios", type="primary", width="stretch"):
                errs = an.validate_weights(pd.Series(keep["Peso inicial (%)"].values))
                removed = edited[edited["Eliminar"]]
                if errs and len(keep):
                    for e in errs:
                        st.error(e)
                else:
                    for sid in removed["series_id"]:
                        cfg.remove_portfolio_asset(sid)
                    cfg.update_portfolio_weights(dict(zip(keep["series_id"], keep["Peso inicial (%)"])))
                    rename_assets({s_: str(n_).strip() for s_, n_ in zip(keep["series_id"], keep["Nombre"])
                                   if str(n_).strip()})
                    st.cache_data.clear()
                    st.rerun()
            if b2.button("Pesos iguales", width="stretch", help="Reparte el 100 % a partes iguales"):
                n = len(portfolio)
                eq = np.round(np.full(n, 100.0 / n), 4)
                eq[-1] = round(100.0 - eq[:-1].sum(), 4)
                cfg.update_portfolio_weights(dict(zip(portfolio["series_id"], eq)))
                st.cache_data.clear()
                st.rerun()
            if b3.button("Eliminar seleccionados", width="stretch"):
                for sid in edited[edited["Eliminar"]]["series_id"]:
                    cfg.remove_portfolio_asset(sid)
                st.cache_data.clear()
                st.rerun()
            st.caption("Puedes cambiar el nombre y el peso inicial de cada activo y pulsar «Guardar cambios». Para "
                       "eliminar, marca la casilla y pulsa «Eliminar seleccionados». Los pesos son los de la fecha "
                       "inicial; después derivan con los precios porque no hay reequilibrio.")

    # --- Añadir activos -------------------------------------------------------
    with tab_add:
        st.markdown("##### Editar una cartera guardada")
        if saved_list.empty:
            st.caption("Todavía no tienes carteras guardadas. Guárdalas en la pestaña «Mis carteras».")
        else:
            g1, g2 = st.columns([3, 1.4])
            to_edit = g1.selectbox("Cartera guardada", saved_list["name"].tolist(), key="edit_pick",
                                   label_visibility="collapsed")
            if g2.button("Cargar sus activos para editar", width="stretch"):
                ok_, msg_ = ex.load_saved_into_current(to_edit)
                cfg.set_setting("editing_saved", to_edit if ok_ else None)
                st.session_state["auto_checked"] = False
                st.cache_data.clear()
                st.rerun()
            st.caption("Se cargan todos sus activos y pesos en la cartera actual; no hace falta volver a buscarlos. "
                       "Añade o quita activos aquí, ajusta los pesos en «Composición» y guarda los cambios.")
        editing_banner("add")
        st.markdown("<hr class='mc-rule'>", unsafe_allow_html=True)
        with st.container():
            st.markdown("##### Buscar en Yahoo Finance por nombre o ticker")
            query = st.text_input("Buscar", placeholder="Ej.: Apple, IB, Bitcoin, MSCI World…",
                                  label_visibility="collapsed", key="search_q")
            results, swarn = ([], [])
            if query and len(query.strip()) >= 2:
                if st.session_state.get("search_cache_q") != query:
                    with st.spinner("Buscando…"):
                        st.session_state["search_cache"] = ds.search_assets(query)
                        st.session_state["search_cache_q"] = query
                results, swarn = st.session_state["search_cache"]
            for w in swarn:
                st.caption(w)
            choice = None
            if results:
                labels_s = [f"{r['name']} · {r['ticker']} · {r['asset_type']}"
                            f"{' · ' + r['exchange'] if r['exchange'] else ''} · {r['origin']}" for r in results]
                idx = st.selectbox("Resultados", range(len(results)), format_func=lambda i: labels_s[i])
                choice = results[idx]
            elif query and len(query.strip()) >= 2:
                st.caption("Sin coincidencias. Prueba otro término o introduce el ticker manualmente.")
            manual = st.text_input("…o introduce un ticker de Yahoo Finance manualmente",
                                   placeholder="Ej.: SAN.MC, IWDA.AS, 0P0000XXXX.F")
            w_new = st.number_input("Peso inicial (%)", min_value=0.01, max_value=100.0, value=10.0, step=0.5)
            if st.button("Añadir a la cartera", type="primary"):
                ticker = (manual.strip() or (choice["ticker"] if choice else "")).strip()
                if not ticker:
                    st.error("Selecciona un resultado o escribe un ticker.")
                elif f"YF:{ticker}" in portfolio["series_id"].tolist():
                    st.warning(f"«{ticker}» ya está en la cartera.")
                else:
                    with st.spinner(f"Comprobando «{ticker}» y descargando su histórico completo…"):
                        probe = ds.probe_yahoo_ticker(ticker)
                    if not probe["ok"]:
                        st.error(probe["message"])
                    else:
                        meta = probe["meta"]
                        tk = meta.get("ticker") or ticker
                        if meta["currency"] != cfg.BASE_CURRENCY:
                            with st.spinner(f"Descargando tipos de cambio EUR/{meta['currency']}…"):
                                ds.update_fx_yahoo(meta["currency"])
                                ds.update_fx_ecb(meta["currency"])
                        cfg.add_portfolio_asset(f"YF:{tk}", tk, meta.get("name") or tk, meta.get("asset_type") or "Otro",
                                                meta.get("exchange") or "", meta["currency"], w_new, "Yahoo Finance")
                        cfg.append_to_catalog(tk, meta.get("name") or tk, meta.get("asset_type") or "",
                                              meta.get("exchange") or "", meta["currency"])
                        cfg.persist_to_storage()
                        st.cache_data.clear()
                        st.success(f"Añadido {meta.get('name')} ({tk}) · {meta['currency']} · histórico desde "
                                   f"{meta.get('first_date')}. Ajusta los pesos para que sumen 100 %.")
                        st.rerun()
            st.caption(f"Catálogo local editable: `{cfg.CATALOG_PATH}`. Los activos del catálogo se verifican "
                       "descargando su histórico real antes de añadirlos.")
        st.markdown("<hr class='mc-rule'>", unsafe_allow_html=True)
        st.markdown("##### Crear o completar la cartera con archivos CSV")
        st.caption("Sube uno o varios CSV (uno por activo). Todos los cálculos de ese activo usarán los datos del "
                   "archivo. Cada CSV debe tener una columna de fecha y otra de precio/valor liquidativo, puntos de "
                   "índice o rendimientos; se admiten «,» y «;» y decimales con coma. En la tabla puedes cambiar el "
                   "nombre, la divisa (o «Puntos de índice», sin conversión), el peso y el tipo de contenido.")
        for kind_, msg_ in st.session_state.pop("csv_port_msgs", []):
            (st.success if kind_ == "ok" else st.error)(msg_)
        csv_files = st.file_uploader("Archivos CSV", type=["csv", "txt"], accept_multiple_files=True,
                                     key=f"csv_port_files_{st.session_state.get('csv_port_n', 0)}")
        if csv_files:
            n_f = len(csv_files)
            eq_w = np.round(np.full(n_f, 100.0 / n_f), 2)
            eq_w[-1] = round(100.0 - eq_w[:-1].sum(), 2)
            plan_df = pd.DataFrame({
                "Archivo": [f.name for f in csv_files],
                "Nombre": [re.sub(r"[_\-]+", " ", f.name.rsplit(".", 1)[0]).strip() for f in csv_files],
                "Divisa": "EUR",
                "Peso (%)": eq_w,
                "Contenido": CSV_CONTENT[0],
                "Rentabilidad total": True,
                "Tipo": "Fondo de inversión",
            })
            plan = st.data_editor(
                plan_df, hide_index=True, width="stretch", disabled=["Archivo"],
                key="csv_port_ed_" + str(abs(hash(tuple(f.name for f in csv_files)))),
                column_config={
                    "Nombre": st.column_config.TextColumn(help="Nombre con el que se verá el activo en la aplicación."),
                    "Divisa": st.column_config.SelectboxColumn(
                        options=ui.CCY_OPTIONS, required=True,
                        help="Divisa de los datos del archivo. «Puntos de índice»: la serie no tiene divisa "
                             "(p. ej. S&P 500 o MSCI World en puntos) y se usa tal cual, sin tipo de cambio."),
                    "Peso (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=0.5, format="%.2f"),
                    "Contenido": st.column_config.SelectboxColumn(options=CSV_CONTENT, required=True,
                                                                   help="Qué contiene la segunda columna del archivo."),
                    "Rentabilidad total": st.column_config.CheckboxColumn(
                        help="Marca si el precio ya incluye dividendos (VL de acumulación, índice net/gross)."),
                    "Tipo": st.column_config.SelectboxColumn(options=["Fondo de inversión", "ETF", "Índice", "Acción",
                                                                      "Otro"], required=True),
                })
            u1, u2 = st.columns(2)
            csv_use = u1.radio("Usar como", ["Activos de la cartera", "Series de benchmark"], horizontal=True,
                               key="csv_port_use")
            csv_mode = u2.radio("Cartera actual", ["Añadir a la cartera actual", "Sustituir la cartera actual"],
                                horizontal=True, key="csv_port_mode", disabled=csv_use != "Activos de la cartera")
            w_total = float(plan["Peso (%)"].sum())
            if csv_use == "Activos de la cartera":
                base_w = 0.0 if csv_mode.startswith("Sustituir") else float(portfolio["weight"].astype(float).sum())
                tot = base_w + w_total
                (st.success if abs(tot - 100) <= 0.01 else st.warning)(
                    f"Pesos de los CSV: {num(w_total)} % · total de la cartera resultante: {num(tot)} %"
                    + ("" if abs(tot - 100) <= 0.01 else ". Ajusta los pesos para que sumen 100 % (aquí o en «Composición»)."))
            if st.button("Importar CSV", type="primary", icon=":material/upload_file:", key="csv_port_go"):
                names_ = [str(n).strip() for n in plan["Nombre"]]
                if any(not n for n in names_) or len(set(n.lower() for n in names_)) != len(names_):
                    st.error("Cada archivo necesita un nombre distinto.")
                else:
                    parsed, problems = [], []
                    for f, row in zip(csv_files, plan.itertuples(index=False)):
                        unit = CSV_UNITS.get(row.Contenido)
                        frame, cw, ce = (q.parse_returns_csv(f.getvalue(), unit) if unit
                                         else ds.parse_price_csv(f.getvalue()))
                        if ce:
                            problems.append(f"{f.name}: " + " ".join(ce))
                        else:
                            parsed.append((f, row, frame, cw))
                    for p_ in problems:
                        st.error(p_)
                    if not problems:
                        kind = "asset" if csv_use == "Activos de la cartera" else "benchmark"
                        if kind == "asset" and csv_mode.startswith("Sustituir"):
                            for sid_ in portfolio["series_id"]:
                                cfg.remove_portfolio_asset(sid_)
                            cfg.set_setting("editing_saved", None)
                        msgs = []
                        for f, row, frame, cw in parsed:
                            try:
                                name_ = str(row.Nombre).strip()
                                ccy_in = ui.store_ccy(row.Divisa)
                                sid = ds.store_csv_series(name_, ccy_in, frame, kind, row.Tipo,
                                                          bool(row._5) or CSV_UNITS.get(row.Contenido) is not None)
                                if row.Divisa == ui.POINTS:
                                    ui.mark_points(sid)
                                ccy = cfg.get_meta(sid)["currency"]
                                if ccy != cfg.BASE_CURRENCY:
                                    ds.update_fx_yahoo(ccy)
                                    ds.update_fx_ecb(ccy)
                                if kind == "asset":
                                    cfg.add_portfolio_asset(sid, sid.split(":", 1)[1], name_, row.Tipo, "", ccy,
                                                            float(row._3), "CSV")
                                msgs.append(("ok", f"{f.name} → «{name_}»: {len(frame)} observaciones "
                                                   f"({frame.index.min():%d/%m/%Y} – {frame.index.max():%d/%m/%Y})."))
                            except ds.DataError as exc:
                                msgs.append(("error", f"{f.name}: {exc}"))
                        cfg.persist_to_storage()
                        st.cache_data.clear()
                        st.session_state["csv_port_msgs"] = msgs
                        st.session_state["csv_port_n"] = st.session_state.get("csv_port_n", 0) + 1
                        st.rerun()
            st.caption("Las series de benchmark importadas aparecen como serie seleccionable en cualquier benchmark. "
                       "Para sustituir los datos de un activo de Yahoo que ya está en la cartera por un CSV, usa el "
                       "bloque 8 de «Creador de carteras».")

    # --- Benchmark -------------------------------------------------------------
    with tab_bench:
        st.markdown(f"##### {bopts[bkey]}")
        if bkey == bm.IPC_KEY:
            st.write("Se compara la cartera con la evolución del nivel de precios de la zona euro. El IPCA no es un "
                     "activo invertible: mide la pérdida de poder adquisitivo y sirve para calcular la rentabilidad real.")
            _, hmeta = bm.get_hicp()
            st.caption(hmeta.get("message") or "Sin datos del IPCA todavía.")
        else:
            sheet = bench_sheet or {}
            if not sheet:
                vs = bm.variant_status(variant)
                sheet = {"Benchmark": variant["label"], "Naturaleza": variant["nature"],
                         "Tipo de rentabilidad": variant["return_type"], "Limitaciones": variant["notes"],
                         "Estado": vs.get("message") or "Sin datos descargados"}
            st.table(pd.DataFrame({"": list(sheet.keys()), "Detalle": [str(v) for v in sheet.values()]}).set_index(""))
            st.markdown("###### Disponibilidad de las series de este benchmark")
            avail = []
            for v in variants:
                vs = bm.variant_status(v)
                avail.append({"Serie": v["label"], "Naturaleza": v["nature"],
                              "Datos": f"{vs['first'] or '—'} a {vs['last'] or '—'}" if vs["available"] else "Sin datos",
                              "Divisa": vs["currency"] or "—", "Estado": vs["status"] or "no descargada"})
            st.dataframe(pd.DataFrame(avail), hide_index=True, width="stretch")
            if st.button("Descargar / actualizar todas las series de este benchmark"):
                with st.spinner("Descargando…"):
                    for v in variants:
                        if v.get("ticker"):
                            ds.update_yahoo_series(v["ticker"], kind="benchmark")
                            m = cfg.get_meta(v["series_id"]) or {}
                            if m.get("currency") and m["currency"] != cfg.BASE_CURRENCY:
                                ds.update_fx_yahoo(m["currency"])
                                ds.update_fx_ecb(m["currency"])
                    cfg.persist_to_storage()
                    st.cache_data.clear()
                st.rerun()
            st.caption("Si ninguna serie es fiable para tu caso, importa el índice en CSV (pestaña «Añadir activos», "
                       "opción «Serie de benchmark»); aparecerá como serie seleccionable en cualquier benchmark.")

    # --- Inflación -------------------------------------------------------------
    with tab_infl:
        _, hmeta = bm.get_hicp()
        if infl["ok"]:
            i1, i2, i3, i4, i5 = st.columns(5)
            kpi(i1, f"IPC inicial ({infl['start_month']:%m/%Y})", num(infl["ipc_start"]))
            kpi(i2, f"IPC final ({infl['end_month']:%m/%Y})", num(infl["ipc_end"]))
            kpi(i3, "Inflación acumulada", pct(infl["inflation"]))
            kpi(i4, "Rentabilidad nominal", pct(metrics["cum_return"]) if metrics else "n/d",
                "", metrics["cum_return"] if metrics else None)
            kpi(i5, "Rentabilidad real", pct(real), "(1+nominal)/(1+inflación) − 1", real)
            if not infl["complete"]:
                st.warning(infl["warnings"][-1])
        else:
            for w in infl["warnings"]:
                st.warning(w)
        st.caption(f"Fuente: {hmeta.get('ticker') or '—'}. Convención: el nivel de precios de una fecha es el IPCA "
                   "(media mensual) de su mes. Se verifica que la serie es el nivel del índice y no una tasa de variación.")

    # --- Activos individuales ---------------------------------------------------
    with tab_assets:
        if port is not None and port.ok and not port.prices_eur.empty:
            view = st.radio("Vista", ["Precio en EUR (base 100)", "Contribución al valor de la cartera (€)"],
                            horizontal=True, label_visibility="collapsed")
            fig2 = go.Figure()
            for i, sid in enumerate(port.prices_eur.columns):
                name = port.asset_info.get(sid, {}).get("name", sid)
                y = an.rebase(port.prices_eur[sid]) if view.startswith("Precio") else port.asset_values[sid]
                fig2.add_trace(go.Scatter(x=y.index, y=y, name=name, mode="lines",
                                          line=dict(width=1.6, color=cfg.ASSET_LINE_COLORS[i % len(cfg.ASSET_LINE_COLORS)]),
                                          stackgroup=None if view.startswith("Precio") else "one",
                                          hovertemplate="%{y:.2f}<extra>" + name + "</extra>"))
            st.plotly_chart(ui.base_layout(fig2, "Índice base 100" if view.startswith("Precio") else "€ (sobre 100 € iniciales)", 440),
                            width="stretch", config=ui.PLOT_CONFIG)
            dd = an.drawdown_series(port.values) * 100
            fig3 = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", mode="lines", name="Caída desde máximos",
                                        line=dict(color=C["negative"], width=1), fillcolor="rgba(178,58,72,0.12)",
                                        hovertemplate="%{y:.2f} %<extra>Drawdown</extra>"))
            fig3.update_layout(template=ui.PLOT_TEMPLATE, height=220, margin=dict(l=10, r=10, t=30, b=10),
                               title=dict(text="Caída desde máximos de la cartera", font=dict(size=13, color=C["navy"])),
                               yaxis=dict(title="%", gridcolor=C["line"], side="right"), xaxis=dict(showgrid=False))
            st.plotly_chart(fig3, width="stretch", config=ui.PLOT_CONFIG)
        else:
            st.caption("Añade activos con pesos válidos para ver su evolución.")

    # --- Mis carteras (hasta 5) --------------------------------------------------
    with tab_saved:
        saved_now = ex.list_saved()
        st.markdown(f"##### Carteras guardadas ({len(saved_now)} de {ex.MAX_SAVED_PORTFOLIOS})")
        if saved_now.empty:
            st.caption("Todavía no has guardado ninguna cartera.")
        else:
            st.dataframe(pd.DataFrame({
                "Nombre": saved_now["name"],
                "Guardada": saved_now["created_utc"].map(cfg.to_local_str),
                "Nº de activos": saved_now["n_assets"],
                "Composición (pesos iniciales)": saved_now["composition"],
            }), hide_index=True, width="stretch")
        sc1, sc2 = st.columns(2, gap="large")
        with sc1:
            st.markdown("###### Guardar la cartera actual")
            new_name = st.text_input("Nombre", placeholder="Ej.: Indexada 80/20", key="save_name")
            st.caption("Si usas el nombre de una cartera existente, se sobrescribe.")
            if st.button("Guardar cartera", type="primary"):
                ok_, msg_ = ex.save_portfolio(new_name, portfolio)
                (st.success if ok_ else st.error)(msg_)
                if ok_:
                    st.rerun()
        with sc2:
            st.markdown("###### Cargar o eliminar")
            if saved_now.empty:
                st.caption("Sin carteras guardadas.")
            else:
                pick = st.selectbox("Cartera", saved_now["name"].tolist(), key="saved_pick")
                st.caption("Cargar sustituye la cartera actual por la guardada. Guarda antes la actual si la quieres conservar.")
                lc1, lc2 = st.columns(2)
                if lc1.button("Cargar como cartera actual", width="stretch"):
                    ok_, msg_ = ex.load_saved_into_current(pick)
                    cfg.set_setting("editing_saved", None)
                    st.cache_data.clear()
                    st.session_state["auto_checked"] = False
                    (st.success if ok_ else st.error)(msg_)
                    st.rerun()
                if lc2.button("Eliminar", width="stretch"):
                    ex.delete_saved(pick)
                    if pick in prefs["compare_saved"]:
                        save_pref("compare_saved", [n for n in prefs["compare_saved"] if n != pick])
                    if cfg.get_setting("editing_saved") == pick:
                        cfg.set_setting("editing_saved", None)
                    st.rerun()
        st.caption("Para comparar carteras guardadas con la actual, selecciónalas en «Carteras guardadas para "
                   "comparar» (arriba). Para modificar sus activos, usa «Editar una cartera guardada» en «Añadir activos».")

    # --- Datos y estado ---------------------------------------------------------
    with tab_data:
        metas = cfg.all_meta()
        if metas.empty:
            st.caption("Todavía no hay series descargadas.")
        else:
            status_map = {"ok": "Actualizada", "sin_novedades": "Sin novedades", "error": "Error"}
            view_df = pd.DataFrame({
                "Serie": metas["name"].fillna(metas["series_id"]),
                "Identificador": metas["series_id"],
                "Tipo": metas["kind"].map({"asset": "Activo", "benchmark": "Benchmark", "fx": "Divisa", "hicp": "IPC",
                                           "rf": "Tipo sin riesgo", "yield": "Bono a 10 años",
                                           "override": "CSV de activo"}),
                "Fuente": metas["source"],
                "Desde": metas["first_date"], "Última observación": metas["last_date"],
                "Última actualización correcta": metas["last_success_utc"].map(cfg.to_local_str),
                "Última comprobación": metas["last_attempt_utc"].map(cfg.to_local_str),
                "Estado": metas["status"].map(status_map).fillna("—"),
                "Detalle": metas["message"],
            })
            st.dataframe(view_df, hide_index=True, width="stretch",
                         column_config={"Detalle": st.column_config.TextColumn(width="large")})
        if st.session_state.get("last_results"):
            errs = [r for r in st.session_state["last_results"] if not r["ok"]]
            if errs:
                st.markdown("###### Incidencias de la última comprobación")
                for r in errs:
                    st.error(f"{r['series_id']}: {r['message']}")
        st.caption(f"Base de datos: `{cfg.STORAGE_DB_PATH}` · Si una actualización falla se conserva el histórico "
                   "guardado. La última observación de un día de mercado abierto puede ser provisional y se "
                   "sustituye en la siguiente comprobación.")