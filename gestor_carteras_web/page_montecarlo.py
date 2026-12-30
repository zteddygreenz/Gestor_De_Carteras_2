# ============================================================
# CELDA 6B · Hoja «Simulación de Montecarlo»
# ============================================================
"""
page_montecarlo.py — Hoja «Simulación de Montecarlo».

Interfaz del motor mc_engine.py. Separa:
  A. Simulación Montecarlo probabilística (miles de trayectorias del modelo calibrado).
  B. Escenarios históricos y de estrés (episodios concretos, sin interpretación probabilística).
Los parámetros de entrada (rentabilidad esperada, volatilidad y correlaciones) son los que ya calcula la
aplicación (quant.hist_params y la matriz validada), editables, o las E(r) del CAPM de «Creador de carteras».
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as cfg
import data_sources as ds
import mc_engine as me
import quant as q
import ui
from ui import C, eur, kpi, pct

METHODS = {
    "regime_t": "Regímenes de Markov + t de Student multivariante (predeterminado)",
    "regime_normal": "Regímenes de Markov + normal multivariante",
    "regime_boot": "Regímenes de Markov + bootstrap histórico por régimen",
    "block": "Bootstrap por bloques estacionario (sin modelo de regímenes)",
    "iid": "Bootstrap histórico simple (meses sincronizados)",
    "t": "t de Student multivariante (sin regímenes)",
    "normal": "Normal multivariante (referencia simple)",
}
METHOD_INFO = {
    "regime_t": "El mercado alterna entre regímenes (p. ej. alcista, normal, bajista, crisis) según una cadena de "
                "Markov estimada con un modelo oculto de Markov sobre una serie de referencia. Cada régimen tiene sus "
                "propias medias, volatilidades y correlaciones, estimadas con los datos de los activos. Dentro de cada "
                "régimen, las rentabilidades conjuntas siguen una t de Student multivariante (colas gruesas y "
                "dependencia de cola), con ν estimado por máxima verosimilitud. Limitaciones: duraciones de régimen "
                "geométricas (Markov simple); con pocos datos, los parámetros de los regímenes raros se contraen "
                "hacia los valores medios.",
    "regime_normal": "Igual que el predeterminado, pero dentro de cada régimen la distribución es normal: la mezcla de "
                     "regímenes ya genera colas más gruesas que una normal única. Limitación: sin dependencia de cola "
                     "dentro de un régimen.",
    "regime_boot": "Regímenes de Markov; dentro de cada régimen se remuestrean meses históricos reales (todos los "
                   "activos a la vez) clasificados en ese régimen, centrados y escalados al régimen. Limitación: solo "
                   "puede generar combinaciones de rentabilidades ya observadas en cada régimen.",
    "block": "Remuestrea bloques de periodos históricos consecutivos y sincronizados (bootstrap estacionario de "
             "Politis y Romano), conservando rachas, agrupación de volatilidad y relaciones entre activos. Longitud media "
             "de bloque automática (Politis y White) o manual. Limitación: no puede generar crisis peores que las "
             "contenidas en el histórico elegido.",
    "iid": "Remuestrea periodos históricos completos (todos los activos de la misma fecha). Conserva colas y "
           "correlaciones observadas pero no la dependencia temporal (rachas, agrupación de volatilidad).",
    "t": "Una sola t de Student multivariante (colas gruesas, mismas correlaciones siempre). Limitación: no hay "
         "cambios de régimen ni aumento de correlaciones en crisis.",
    "normal": "Modelo de referencia más simple: normal multivariante con parámetros constantes. Subestima colas, rachas "
              "y aumento de correlaciones en crisis. Útil solo para comparar.",
}
SIM_CHOICES = [10_000, 50_000, 100_000, 250_000]
FREQS = {"M": "Mensual (recomendada)", "W": "Semanal"}
FREQ_RULE = {"W": "W-FRI", "M": "ME"}
REB_OPTS = list(me.REB_STEPS)
PROXIES = {"YF:^GSPC": ("^GSPC", "S&P 500 (índice, Yahoo Finance, histórico largo)"),
           "YF:^STOXX50E": ("^STOXX50E", "EURO STOXX 50 (índice, Yahoo Finance)")}
PORT_PROXY = "__cartera__"


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def num_years(y: float) -> str:
    return f"{ui.num(y, 2 if y % 1 else 0)} años"


def _fp(x, dec=1, signed=False):
    if x is None or not np.isfinite(x):
        return "n/d"
    return (f"{x * 100:+.{dec}f}" if signed else f"{x * 100:.{dec}f}").replace(".", ",") + " %"


# =============================================================================
# Serie de referencia para los regímenes
# =============================================================================
@st.cache_data(show_spinner=False)
def _proxy_series(choice: str, freq: str, end: str, use_ov: bool, version: int, port_key: tuple) -> tuple:
    """Rentabilidades logarítmicas de la serie de referencia (divisa local, sin conversión: se buscan regímenes
    de mercado). Devuelve (serie, etiqueta, aviso)."""
    rule = FREQ_RULE[freq]
    if choice == PORT_PROXY:
        return None, "Cartera (periodo común)", ""
    if choice in PROXIES:
        tk, lab = PROXIES[choice]
        if cfg.read_frame(choice).empty:
            try:
                ds.update_yahoo_series(tk, kind="benchmark")
                cfg.persist_to_storage()
            except Exception as exc:                                   # noqa: BLE001
                return None, lab, f"No se pudo descargar {tk}: {exc}"
        px = q.price_local(choice, False)
    else:
        px = q.price_local(choice, use_ov)
        lab = (cfg.get_meta(choice) or {}).get("name") or choice
    px = px[px.index <= pd.Timestamp(end)].dropna()
    if len(px) < 30:
        return None, lab, f"«{lab}» no tiene datos suficientes."
    s = np.log(px.resample(rule).last().dropna()).diff().dropna()
    if freq == "W":
        s = s[s.index >= s.index[-1] - pd.DateOffset(years=30)]           # límite de cálculo: 30 años semanales
    return s, lab, ""


@st.cache_data(show_spinner=False)
def _calibrate_cached(R_bytes: bytes, shape: tuple, dates: tuple, k: int, mu: tuple, sig: tuple, corr_bytes: bytes,
                      w: tuple, proxy_vals: tuple | None, proxy_dates: tuple | None, cfg_items: tuple) -> dict:
    R = np.frombuffer(R_bytes).reshape(shape)
    corr = np.frombuffer(corr_bytes).reshape(shape[1], shape[1])
    proxy = pd.Series(proxy_vals, index=pd.DatetimeIndex(proxy_dates)) if proxy_vals is not None else None
    return me.calibrate(R, pd.DatetimeIndex(dates), k, np.array(mu), np.array(sig), corr, np.array(w), proxy,
                        dict(cfg_items))


def _x_dates(T: int, freq: str):
    return pd.date_range(pd.Timestamp.today().normalize(), periods=T + 1, freq=FREQ_RULE[freq])


# =============================================================================
# Página
# =============================================================================
def render(ctx: dict) -> None:
    prefs = ctx["prefs"]
    ui.page_intro("Simulación de Montecarlo", "Miles de escenarios futuros de una cartera con regímenes de mercado, "
                  "colas gruesas y correlaciones que cambian en las crisis, más escenarios históricos de estrés.")

    # ------------------------------------------------------------------ 1. Configuración
    with ui.card("mc_config"):
        ui.block("1 · Configuración", "Cartera, horizonte y política de inversión")
        a1, a2, a3, a4 = st.columns([2.2, 1, 1, 1])
        with a1:
            pname, assets = ui.portfolio_selector("Cartera", "mc_portfolio")
        v0 = ui.remember("mc_v0", a2.number_input("Capital inicial (€)", min_value=100.0, step=1000.0, format="%.0f",
                                                  value=float(ui.recall("mc_v0", 10000.0))))
        years = ui.remember("mc_years", a3.number_input("Horizonte (años)", min_value=1.0, max_value=40.0, step=1.0,
                                                        value=float(max(1.0, ui.recall("mc_years", 10.0)))))
        n_sims = ui.remember("mc_nsims2", a4.selectbox(
            "Nº de simulaciones", SIM_CHOICES, index=SIM_CHOICES.index(ui.recall("mc_nsims2", 100_000)),
            format_func=_fmt_int, help="10.000: exploración · 50.000: análisis estable · 100.000: recomendado · "
                                       "250.000: percentiles extremos. Más simulaciones reducen el error de muestreo, "
                                       "no el error del modelo."))
        b1, b2, b3, b4 = st.columns([1.2, 1.2, 1, 1])
        freq = ui.remember("mc_freq2", b1.selectbox("Frecuencia", list(FREQS), format_func=FREQS.get,
                                                    index=list(FREQS).index(ui.recall("mc_freq2", "M"))))
        reb = ui.remember("mc_reb2", b2.selectbox("Política de rebalanceo", REB_OPTS,
                                                  index=REB_OPTS.index(ui.recall("mc_reb2", "Anual")),
                                                  help="Comprar y mantener: los pesos derivan con los precios. "
                                                       "Rebalanceo: se vuelve a los pesos objetivo con esa frecuencia."))
        cost = ui.remember("mc_cost", b3.number_input("Coste de transacción (%)", min_value=0.0, max_value=2.0,
                                                      step=0.05, format="%.2f", value=float(ui.recall("mc_cost", 0.10)),
                                                      help="Sobre el importe negociado en cada rebalanceo.")) / 100
        seed = ui.remember("mc_seed2", b4.number_input("Semilla", min_value=0, step=1, value=int(ui.recall("mc_seed2", 42)),
                                                       help="Misma cartera, parámetros y semilla = mismos resultados."))
        c1, c2, c3, c4 = st.columns([1.2, 1, 1.2, 1])
        flow = ui.remember("mc_flow", c1.number_input("Aportación (+) o retirada (−) periódica (€)", step=50.0,
                                                      format="%.0f", value=float(ui.recall("mc_flow", 0.0))))
        flow_freq = ui.remember("mc_flowf", c2.selectbox("Frecuencia del flujo", ["Mensual", "Anual"],
                                                         index=["Mensual", "Anual"].index(ui.recall("mc_flowf", "Mensual")),
                                                         disabled=flow == 0))
        target = ui.remember("mc_target2", c3.number_input("Objetivo de patrimonio final (€)", min_value=0.0, step=1000.0,
                                                           format="%.0f", value=float(ui.recall("mc_target2", 20000.0))))
        dd_thr = ui.remember("mc_ddthr2", c4.number_input("Umbral de caída máxima (%)", min_value=5.0, max_value=95.0,
                                                          step=5.0, value=float(ui.recall("mc_ddthr2", 20.0)))) / 100
        d1, d2, d3 = st.columns([1, 1, 1.2])
        hist_start = ui.remember("mc_hs", d1.date_input("Histórico desde", format="DD/MM/YYYY",
                                                        value=ui.recall("mc_hs", pd.Timestamp(prefs["start"]).date()),
                                                        max_value=date.today()))
        hist_end = ui.remember("mc_he", d2.date_input("Histórico hasta", format="DD/MM/YYYY",
                                                      value=ui.recall("mc_he", date.today()), max_value=date.today()))
        use_ov = ui.remember("mc_useov", d3.checkbox("Usar CSV adjuntados", value=ui.recall("mc_useov", True),
                                                     help="Los CSV se adjuntan al final de «Creador de carteras»."))
        if assets.empty:
            st.info("La cartera elegida no tiene activos.")
            return
        weights = assets["weight"].astype(float).values / 100
        if abs(weights.sum() - 1) > 1e-4:
            st.error(f"Los pesos de «{pname}» suman {weights.sum():.2%}; deben sumar 100 %.")
            return
        if hist_start >= hist_end:
            st.error("La fecha inicial del histórico debe ser anterior a la final.")
            return
        with st.spinner("Preparando rendimientos históricos…"):
            rd = ui.returns_for(assets, hist_start, hist_end, prefs["fx"], freq, use_ov)
        if not rd.ok:
            ui.show_messages(rd.warnings, rd.errors)
            return
        T_h = len(rd.log)
        k = q.PERIODS[freq]
        st.caption(f"Periodo común de los activos: {rd.start:%d/%m/%Y} – {rd.end:%d/%m/%Y} · {T_h} rendimientos "
                   f"{q.FREQ_LABELS[freq].lower()}es sincronizados ({T_h / k:.1f} años) · fuentes: "
                   + ", ".join(f"{rd.names[s]}: {rd.sources[s]}" for s in rd.simple.columns)
                   + ". Los activos con historiales distintos se limitan a las fechas comunes (no se rellenan huecos).")

        # -------------------------------------------------- parámetros de entrada (cálculos existentes)
        pk = (pname, tuple(assets["series_id"]), freq, str(rd.start), str(rd.end), use_ov)
        if st.session_state.get("mc_param_key") != pk:
            st.session_state["mc_param_key"] = pk
            st.session_state["mc_params"] = q.hist_params(rd)
            st.session_state["mc_corr"] = pd.DataFrame(rd.simple.corr().values, index=list(rd.names.values()),
                                                       columns=list(rd.names.values()))
        capm = st.session_state.get("opt_capm")
        capm_ok = capm is not None and "series_id" in capm and set(assets["series_id"]) <= set(capm["series_id"])
        with st.expander("Parámetros de entrada (los de la aplicación, editables)", expanded=False):
            src_opts = ["Históricas (estimadas con el periodo común)"] + (["CAPM de «Creador de carteras»"] if capm_ok else [])
            src = st.radio("Rentabilidades esperadas", src_opts, horizontal=True, key="mc_mu_src",
                           help="El CAPM solo está disponible si has calculado esa tabla en «Creador de carteras» con "
                                "los mismos activos.")
            p_edit = st.data_editor(st.session_state["mc_params"], hide_index=True, width="stretch",
                                    disabled=["series_id", "Activo"],
                                    column_order=["Activo", "Rentabilidad esperada anual (%)", "Volatilidad anual (%)"],
                                    column_config={"Rentabilidad esperada anual (%)": st.column_config.NumberColumn(format="%.2f"),
                                                   "Volatilidad anual (%)": st.column_config.NumberColumn(min_value=0.0, format="%.2f")})
            st.session_state["mc_params"] = p_edit
            st.markdown("###### Matriz de correlaciones")
            corr_edit = st.data_editor(st.session_state["mc_corr"], width="stretch", key="mc_corr_ed",
                                       column_config={c: st.column_config.NumberColumn(min_value=-1.0, max_value=1.0, format="%.2f")
                                                      for c in st.session_state["mc_corr"].columns})
            st.session_state["mc_corr"] = corr_edit
            if st.button("Restablecer valores históricos"):
                st.session_state.pop("mc_param_key", None)
                st.rerun()
        mu = p_edit["Rentabilidad esperada anual (%)"].astype(float).values / 100
        if src.startswith("CAPM") and capm_ok:
            cmap = dict(zip(capm["series_id"], q.capm_expected(capm).values))
            mu = np.array([cmap[s] for s in assets["series_id"]])
        sig = p_edit["Volatilidad anual (%)"].astype(float).values / 100
        corr_m, corr_msgs = q.validate_corr(st.session_state["mc_corr"])
        for m_ in corr_msgs:
            st.caption(f"Correlaciones: {m_}")
        if corr_m is None:
            return
        port_mu = float(weights @ mu)
        port_sig = float(np.sqrt(weights @ (np.outer(sig, sig) * corr_m) @ weights))
        se_mu = port_sig / np.sqrt(T_h / k)
        st.caption(f"Rentabilidad esperada de la cartera según estos parámetros: {_fp(port_mu)} anual, volatilidad "
                   f"{_fp(port_sig)}. Con {T_h / k:.1f} años de datos, el error estándar de una media histórica es de "
                   f"±{_fp(se_mu)}: la rentabilidad esperada es la entrada más incierta del modelo.")
        if port_mu > 0.10 and T_h / k < 15 and not src.startswith("CAPM"):
            st.warning(f"La rentabilidad esperada de entrada ({_fp(port_mu)} anual) procede de solo {T_h / k:.1f} años de "
                       "histórico y es elevada: si ese periodo fue excepcional, la simulación lo extrapolará a todo el "
                       "horizonte. Considera las E(r) del CAPM («Creador de carteras») o editarlas, o activar la "
                       "incertidumbre de los parámetros.")

        # -------------------------------------------------- configuración avanzada
        with st.expander("Configuración avanzada del modelo", expanded=False):
            e1, e2 = st.columns([2, 1])
            mkeys = list(METHODS)
            method = ui.remember("mc_method2", e1.selectbox("Método de simulación", mkeys, format_func=METHODS.get,
                                                            index=mkeys.index(ui.recall("mc_method2", "regime_t"))))
            n_reg = ui.remember("mc_nreg", e2.selectbox("Número de regímenes", ["Automático", "2", "3", "4", "Sin regímenes"],
                                                        index=["Automático", "2", "3", "4", "Sin regímenes"].index(
                                                            ui.recall("mc_nreg", "Automático")),
                                                        disabled=not method.startswith("regime"),
                                                        help="Automático: el modelo admisible de menor BIC."))
            f1, f2, f3 = st.columns([2, 1.2, 1])
            prox_opts = list(PROXIES) + list(assets["series_id"]) + [PORT_PROXY]
            prox_lab = {**{k_: v_[1] for k_, v_ in PROXIES.items()},
                        **dict(zip(assets["series_id"], [f"{n_} (activo de la cartera)" for n_ in assets["name"]])),
                        PORT_PROXY: "La propia cartera (solo el periodo común)"}
            proxy_choice = ui.remember("mc_proxy", f1.selectbox(
                "Serie de referencia para identificar los regímenes", prox_opts, format_func=prox_lab.get,
                index=prox_opts.index(ui.recall("mc_proxy", "YF:^GSPC")) if ui.recall("mc_proxy", "YF:^GSPC") in prox_opts else 0,
                disabled=not method.startswith("regime"),
                help="Un índice con décadas de historia (incluye 2000, 2008, 2020…) permite estimar mejor la frecuencia "
                     "y duración de crisis y mercados alcistas que un histórico corto."))
            start_opts = ["Actual", "Estacionaria"] + me.REGIME_NAMES[4]
            start_reg = ui.remember("mc_startreg", f2.selectbox(
                "Régimen inicial", start_opts, index=start_opts.index(ui.recall("mc_startreg", "Actual")),
                disabled=not method.startswith("regime"),
                help="Actual: probabilidades filtradas del último dato. Estacionaria: frecuencias de largo plazo. "
                     "Elegir «Crisis severa» es un ejercicio de estrés condicionado."))
            anchor = ui.remember("mc_anchor", f3.checkbox("Anclar media y volatilidad", value=ui.recall("mc_anchor", True),
                                                          help="La media y la volatilidad incondicionales de cada activo "
                                                               "son las de los parámetros de entrada."))
            g1, g2, g3 = st.columns([1, 1, 1.4])
            nu_mode = g1.selectbox("Grados de libertad ν (t)", ["Estimar con los datos", "Manual"], key="mc_nu_mode",
                                   disabled=method not in ("regime_t", "t"))
            nu_val = g2.number_input("ν manual", min_value=2.5, max_value=100.0, step=0.5, value=5.0, key="mc_nu_val",
                                     disabled=nu_mode != "Manual" or method not in ("regime_t", "t"))
            blk_mode = g3.selectbox("Longitud de bloque", ["Automática (Politis y White)", "Manual"], key="mc_blk_mode",
                                    disabled=method != "block")
            blk_val = g3.number_input("Longitud media de bloque (periodos)", min_value=1.0, max_value=60.0, step=1.0,
                                      value=6.0, key="mc_blk_val", disabled=blk_mode != "Manual" or method != "block")
            param_unc = ui.remember("mc_punc", st.checkbox(
                "Incluir incertidumbre de los parámetros", value=ui.recall("mc_punc", False),
                help="Cada lote de simulaciones usa una media extraída de su distribución muestral (error estándar Σ/T) "
                     "y volatilidades de un remuestreo del histórico. Ensancha la distribución para reflejar que los "
                     "parámetros son estimaciones."))
        ui.note(f"<b>Método:</b> {METHODS[method]}. {METHOD_INFO[method]}")
        run = st.button("Ejecutar simulación", type="primary", icon=":material/play_arrow:")

    if run:
        cfg_m = {"method": method, "n_regimes": n_reg, "nu": "auto" if nu_mode.startswith("Estimar") else float(nu_val),
                 "block": "auto" if blk_mode.startswith("Auto") else float(blk_val), "anchor": bool(anchor),
                 "seed": int(seed), "start_regime": start_reg}
        R = rd.log[assets["series_id"]].values.astype(float)
        dates = rd.log.index
        proxy, plab, pwarn = (None, "", "")
        if method.startswith("regime"):
            with st.spinner("Preparando la serie de referencia de los regímenes…"):
                proxy, plab, pwarn = _proxy_series(proxy_choice, freq, str(rd.end), use_ov, cfg.data_version(),
                                                   tuple(assets["series_id"]))
            if proxy is None:
                if pwarn:
                    st.warning(pwarn + " Se usa la propia cartera como referencia.")
                proxy = pd.Series(R @ weights, index=dates)
                plab = "Cartera (periodo común)"
        try:
            with st.spinner("Calibrando el modelo (regímenes, distribución y dependencia)…"):
                model = _calibrate_cached(R.tobytes(), R.shape, tuple(dates), k, tuple(mu), tuple(sig),
                                          np.ascontiguousarray(corr_m, dtype=float).tobytes(), tuple(weights),
                                          tuple(proxy.values) if proxy is not None else None,
                                          tuple(proxy.index) if proxy is not None else None, tuple(sorted(cfg_m.items())))
                model = dict(model)
            bar = st.progress(0.0, text=f"Simulando {_fmt_int(n_sims)} trayectorias…")
            res = me.simulate(model, weights, v0, years, n_sims, reb, cost, flow, flow_freq, int(seed), param_unc,
                              progress=lambda f: bar.progress(min(f, 1.0), text=f"Simulando… {f:.0%}"))
            bar.empty()
            with st.spinner("Comprobando la simulación…"):
                chk = me.checks(model, res, weights, v0, int(seed))
            st.session_state["mc2_last"] = {
                "model": model, "res": res, "chk": chk, "pname": pname, "names": list(assets["name"]),
                "sids": list(assets["series_id"]), "weights": weights, "freq": freq, "years": years, "n_sims": n_sims,
                "v0": v0, "reb": reb, "cost": cost, "flow": flow, "flow_freq": flow_freq, "seed": int(seed),
                "hist": f"{rd.start:%d/%m/%Y} – {rd.end:%d/%m/%Y}", "proxy": proxy, "proxy_label": plab, "cfg": cfg_m,
                "mu": mu, "sig": sig, "corr": corr_m, "fx": prefs["fx"], "use_ov": use_ov, "param_unc": param_unc}
            st.session_state.pop("mc2_hval", None)
        except (ValueError, np.linalg.LinAlgError) as exc:
            st.error(f"No se puede simular con estos datos: {exc}")

    last = st.session_state.get("mc2_last")
    if not last:
        st.caption("Configura los parámetros y pulsa «Ejecutar simulación».")
        _scenarios_block(None)
        return
    res, model = last["res"], last["model"]
    sm = me.summarize(res, target, (0.1, 0.2, 0.3, 0.5) if dd_thr in (0.1, 0.2, 0.3, 0.5) else (0.1, dd_thr, 0.3, 0.5))
    bad = [c for c in last["chk"] if c["Estado"] == "error"]
    warn = [c for c in last["chk"] if c["Estado"] == "aviso"]
    st.markdown(f"<p class='mc-sub'>Resultado: <b>{last['pname']}</b> · {METHODS[model['method']]} · "
                f"{_fmt_int(last['n_sims'])} simulaciones · {num_years(res['years'])} · {FREQS[last['freq']].split(' (')[0].lower()} · "
                f"{last['reb'].lower()} · histórico {last['hist']}</p>", unsafe_allow_html=True)
    if bad:
        st.error("**Resultados NO validados.** Han fallado estos controles: " + "; ".join(c["Control"] for c in bad)
                 + ". Revisa la pestaña «Controles y validación» antes de usar las cifras.")
    elif warn:
        st.warning("Controles superados, con avisos: " + "; ".join(c["Control"] for c in warn) + ".")
    else:
        st.success(f"Los {len(last['chk'])} controles automáticos de la simulación se han superado.")
    for n_ in model["notes"]:
        st.caption(f"• {n_}")

    with ui.card("mc_results"):
        ui.block("2 · Simulación Montecarlo", "Distribución probabilística de resultados del modelo calibrado")
        k_ = st.columns(5)
        inv = float(np.median(res["invested"]))
        kpi(k_[0], "Capital aportado" if last["flow"] else "Capital inicial", eur(inv))
        kpi(k_[1], "Valor final mediano", eur(sm["median"][0]), pct(sm["median"][0] / inv - 1), sm["median"][0] / inv - 1)
        kpi(k_[2], "Rango P5 – P95", f"{eur(sm['pct'][5][0])} – {eur(sm['pct'][95][0])}", "90 % central de escenarios")
        kpi(k_[3], "Probabilidad de pérdida", pct(sm["p_loss"][0], signed=False),
            "valor final < capital aportado")
        kpi(k_[4], "Caída máxima mediana", pct(sm["mdd_median"]), "por trayectoria")
        tabs = st.tabs(["Trayectorias", "Patrimonio final", "Rentabilidad", "Riesgo y caídas", "Regímenes",
                        "Controles y validación", "Precisión"])
        with tabs[0]:
            _paths_tab(res, sm, last)
        with tabs[1]:
            _final_tab(res, sm, last, target)
        with tabs[2]:
            _returns_tab(res, sm, last)
        with tabs[3]:
            _risk_tab(res, sm, last, dd_thr)
        with tabs[4]:
            _regimes_tab(model, res, last)
        with tabs[5]:
            _checks_tab(model, res, last)
        with tabs[6]:
            _precision_tab(res, sm, last)
    _stress_block(last)
    _scenarios_block((last, sm, target))
    _interpretation(sm, res, model, last, bad)


# =============================================================================
# Pestañas de resultados
# =============================================================================
def _paths_tab(res, sm, last):
    W = res["bands_W"]
    T = res["T"]
    x = _x_dates(T, last["freq"])
    sel = np.unique(np.r_[np.arange(0, T + 1, max(1, int(np.ceil((T + 1) / 300)))), T])
    pc = np.percentile(W[:, sel], [5, 10, 25, 50, 75, 90, 95], axis=0)
    n_show = st.slider("Trayectorias individuales visibles", 0, 300, 60, step=10, key="mc_nshow2")
    fig = go.Figure()
    S = res["sample_W"]
    fin = S[:, -1]
    lo, hi = np.quantile(res["final"], [0.2, 0.8])
    for i in range(min(n_show, len(S))):
        col = "rgba(194,65,75,0.22)" if fin[i] < lo else ("rgba(29,78,137,0.22)" if fin[i] > hi else "rgba(91,107,127,0.16)")
        fig.add_trace(go.Scatter(x=x[sel], y=S[i, sel], mode="lines", line=dict(width=0.8, color=col), showlegend=False,
                                 hovertemplate=f"Escenario {i + 1}<br>%{{x|%m/%Y}}: %{{y:,.0f}} €<br>Final: {fin[i]:,.0f} €<extra></extra>"))
    for (a, b), fc, nm in (((0, 6), "rgba(141,169,196,0.18)", "P5 – P95"), ((1, 5), "rgba(91,143,199,0.20)", "P10 – P90"),
                           ((2, 4), "rgba(19,49,92,0.24)", "P25 – P75")):
        fig.add_trace(go.Scatter(x=x[sel], y=pc[b], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x[sel], y=pc[a], fill="tonexty", fillcolor=fc, line=dict(width=0), name=nm,
                                 hovertemplate=nm.split(" ")[0] + ": %{y:,.0f} €<extra></extra>"))
    fig.add_trace(go.Scatter(x=x[sel], y=pc[3], mode="lines", name="Mediana", line=dict(color=C["navy"], width=2.8),
                             hovertemplate="Mediana: %{y:,.0f} €<extra></extra>"))
    for p_, lab, colr in ((0.05, "Escenario desfavorable (≈ P5 final)", C["negative"]),
                          (0.95, "Escenario favorable (≈ P95 final)", C["accent"])):
        tgt = np.quantile(res["final"], p_)
        i = int(np.argmin(np.abs(fin - tgt)))
        fig.add_trace(go.Scatter(x=x[sel], y=S[i, sel], mode="lines", name=lab, line=dict(color=colr, width=1.8, dash="dot"),
                                 hovertemplate=lab + ": %{y:,.0f} €<extra></extra>"))
    if last["flow"]:
        fe = res["flow_every"]
        inv = res["v0"] + np.array([last["flow"] * (t // fe) for t in range(T + 1)])
        fig.add_trace(go.Scatter(x=x[sel], y=np.maximum(inv[sel], 0), mode="lines", name="Capital aportado neto",
                                 line=dict(color=C["inflation"], width=1.6, dash="dash")))
    else:
        fig.add_hline(y=res["v0"], line=dict(color=C["inflation"], width=1.2, dash="dash"),
                      annotation_text=f"Capital inicial {eur(res['v0'])}", annotation_position="bottom left")
    ui.plain_layout(fig, height=540, hovermode="x unified")
    fig.update_yaxes(title="Valor de la cartera (€)", side="right", tickformat=",.0f")
    st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_paths_fig")
    st.caption(f"Bandas calculadas con {_fmt_int(len(W))} trayectorias. Líneas finas: muestra de escenarios (azul: 20 % "
               "mejores; rojo: 20 % peores según su valor final). Valores nominales en euros, sin impuestos.")


def _final_tab(res, sm, last, target):
    fin = res["final"]
    inv = float(np.median(res["invested"]))
    log_x = st.toggle("Escala logarítmica", value=False, key="mc_logx")
    hi = np.quantile(fin, 0.995)
    vals = fin[fin <= hi]
    if log_x:
        edges = np.geomspace(max(vals.min(), 1e-2), hi, 80)
    else:
        edges = np.linspace(vals.min(), hi, 80)
    counts, edges = np.histogram(vals, bins=edges)
    mids = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=mids, y=counts / len(fin) * 100, width=np.diff(edges),
                           marker_color=[C["negative"] if m < inv else C["steel"] for m in mids],
                           customdata=np.c_[edges[:-1], edges[1:]],
                           hovertemplate="%{customdata[0]:,.0f} – %{customdata[1]:,.0f} €<br>%{y:.2f} % de escenarios<extra></extra>"))
    marks = [(inv, "Capital aportado" if last["flow"] else "Capital inicial", C["inflation"], "dash"),
             (sm["median"][0], "Mediana", C["navy"], "solid"), (sm["mean"][0], "Media", C["accent"], "dot"),
             (sm["pct"][5][0], "P5", C["negative"], "dot"), (sm["pct"][95][0], "P95", C["positive"], "dot"),
             (target, "Objetivo", C["positive"], "dash")]
    for j, (v, lab, colr, dsh) in enumerate(sorted(marks, key=lambda t: t[0])):
        fig.add_vline(x=v, line=dict(color=colr, width=1.5, dash=dsh))
        fig.add_annotation(x=v, y=1 - 0.075 * j, yref="paper", text=lab, showarrow=False, xanchor="left",
                           font=dict(size=11, color=colr), bgcolor="rgba(255,255,255,0.85)")
    ui.plain_layout(fig, height=400, bargap=0.02)
    fig.update_xaxes(title="Patrimonio final (€)", tickformat=",.0f", type="log" if log_x else "linear")
    fig.update_yaxes(title="% de escenarios")
    st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_final_fig")
    st.caption("Rojo: por debajo del capital aportado. Se omite del gráfico el 0,5 % de valores más altos (no de los "
               "cálculos). La media supera a la mediana porque la capitalización compuesta genera asimetría a la derecha.")
    rows = [("Capital inicial", res["v0"], None)]
    if last["flow"]:
        rows.append(("Capital aportado neto (mediana)", inv, None))
    rows += [("Valor final medio", sm["mean"][0], f"± {eur(1.96 * sm['mean'][1])}"),
             ("Valor final mediano", sm["median"][0], f"{eur(sm['median'][1])} – {eur(sm['median'][2])}")]
    for p_ in (5, 10, 25, 50, 75, 90, 95):
        rows.append((f"Percentil {p_}", sm["pct"][p_][0], f"{eur(sm['pct'][p_][1])} – {eur(sm['pct'][p_][2])}"))
    rows += [("Peor resultado simulado", sm["worst"], None), ("Mejor resultado simulado", sm["best"], None)]
    tab = pd.DataFrame({"Indicador": [r[0] for r in rows], "Patrimonio": [r[1] for r in rows],
                        "Rentabilidad acumulada s/ aportado": [r[1] / inv - 1 for r in rows],
                        "IC 95 % (error Montecarlo)": [r[2] or "—" for r in rows]})
    st.dataframe(tab.style.format({"Patrimonio": eur, "Rentabilidad acumulada s/ aportado": ui.fmt_pct})
                 .map(ui.style_signed, subset=["Rentabilidad acumulada s/ aportado"]), hide_index=True, width="stretch")
    pr = [("Terminar por debajo del capital aportado", sm["p_loss"]), ("Terminar por debajo de la inversión inicial", sm["p_below_v0"]),
          ("Rentabilidad positiva de la estrategia (TWR > 0)", sm["p_pos"]), (f"Alcanzar el objetivo de {eur(target)}", sm["p_target"]),
          ("Agotar el patrimonio (retiradas)", sm["p_ruin"])]
    st.markdown("###### Probabilidades")
    st.dataframe(pd.DataFrame({"Suceso": [p[0] for p in pr], "Probabilidad": [p[1][0] for p in pr],
                               "Error Montecarlo (±1,96·EE)": [1.96 * p[1][1] for p in pr]})
                 .style.format({"Probabilidad": ui.fmt_pct_u, "Error Montecarlo (±1,96·EE)": lambda x: "± " + _fp(x, 2)}),
                 hide_index=True, width="stretch")


def _returns_tab(res, sm, last):
    opts = ["Rentabilidad anualizada (TWR)", "Rentabilidad acumulada (TWR)"] + (["TIR anual (ponderada por dinero)"] if last["flow"] else [])
    var = st.radio("Variable", opts, horizontal=True, key="mc_retvar")
    if var.startswith("Rentabilidad anualizada"):
        x = res["twr_ann"]
    elif var.startswith("Rentabilidad acumulada"):
        x = res["U_final"] - 1
    else:
        x = res["irr"]
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(x, [0.002, 0.998])
    fig = go.Figure(go.Histogram(x=np.clip(x, lo, hi) * 100, nbinsx=90, marker_color=C["steel"],
                                 hovertemplate="%{x:.1f} %: %{y:,} escenarios<extra></extra>"))
    for v, lab, colr in ((np.median(x), "Mediana", C["navy"]), (np.mean(x), "Media", C["accent"]), (0, "0 %", C["negative"])):
        fig.add_vline(x=v * 100, line=dict(color=colr, width=1.5, dash="solid" if lab == "Mediana" else "dot"),
                      annotation_text=lab, annotation_position="top")
    ui.plain_layout(fig, height=360)
    fig.update_xaxes(title=var + " (%)", ticksuffix=" %")
    fig.update_yaxes(title="Escenarios")
    st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_ret_fig")
    r = sm["ret"]
    rows = [("Rentabilidad acumulada media (TWR)", r["cum_mean"]), ("Rentabilidad acumulada mediana (TWR)", r["cum_median"]),
            ("Rentabilidad anualizada mediana (TWR)", r["twr_median"]), ("Rentabilidad anualizada media (TWR)", r["twr_mean"])]
    if not last["flow"]:
        rows.append(("CAGR del patrimonio mediano", r["cagr_median_wealth"]))
    else:
        rows.append(("TIR anual mediana (ponderada por dinero)", r["irr_median"]))
    st.dataframe(pd.DataFrame({"Indicador": [a for a, _ in rows], "Valor": [b for _, b in rows]})
                 .style.format({"Valor": ui.fmt_pct}), hide_index=True, width="stretch")
    st.caption("TWR (ponderada por tiempo): rentabilidad de la estrategia sin el efecto de aportaciones o retiradas. "
               "TIR (ponderada por dinero): rentabilidad del inversor teniendo en cuenta cuándo entra y sale el dinero. "
               "Sin flujos, la TWR anualizada coincide con la CAGR. La media de rentabilidades anualizadas no es la "
               "rentabilidad anualizada de la media.")


def _risk_tab(res, sm, last, dd_thr):
    r = pd.DataFrame(sm["risk"])
    v = pd.DataFrame({"Horizonte": r["Horizonte"], "Confianza": [f"{c:.0%}" for c in r["Confianza"]],
                      "VaR (% s/ aportado)": r["VaR (%)"], "ES / CVaR (%)": r["ES (%)"],
                      "VaR (€)": r["VaR (€)"], "ES / CVaR (€)": r["ES (€)"], "Error MC del ES": r["Error MC del ES (%)"]})
    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.markdown("###### VaR y Expected Shortfall")
        st.dataframe(v.style.format({"VaR (% s/ aportado)": lambda x: _fp(x), "ES / CVaR (%)": lambda x: _fp(x),
                                     "VaR (€)": eur, "ES / CVaR (€)": eur, "Error MC del ES": lambda x: "± " + _fp(1.96 * x, 2)
                                     if np.isfinite(x) else "n/d"}), hide_index=True, width="stretch")
        st.caption("Pérdida positiva = pérdida; negativa = ganancia incluso en ese percentil. VaR 95 %: pérdida que solo se "
                   "supera en el 5 % de los escenarios. ES (CVaR) 95 %: pérdida MEDIA dentro de ese 5 % peor (siempre ≥ VaR). "
                   "Se miden sobre el capital aportado neto hasta esa fecha.")
        rows = [("Volatilidad anual (mediana por trayectoria)", sm["vol_median"], "pct"),
                ("Caída máxima mediana", sm["mdd_median"], "pct"), ("Caída máxima en el 5 % peor (P5)", sm["mdd_p5"], "pct"),
                ("Peor caída simulada", float(res["mdd"].min()), "pct"),
                ("Mayor tiempo bajo el máximo (mediana)", sm["underwater_median"], "años"),
                ("Tiempo de recuperación tras caídas > 20 % (mediana)", sm["rec_median"], "años")]
        st.dataframe(pd.DataFrame({"Indicador": [a for a, _, _ in rows],
                                   "Valor": [_fp(b) if u == "pct" else (f"{ui.num(b, 1)} años" if np.isfinite(b) else "n/d")
                                             for _, b, u in rows]}), hide_index=True, width="stretch")
        pr = [(f"Caída máxima superior al {t:.0%}", p) for t, p in sm["p_dd"].items()]
        pr.append(("Recuperar el máximo antes del final, tras una caída > 20 %", sm["p_recover_20"]))
        st.dataframe(pd.DataFrame({"Suceso": [a for a, _ in pr], "Probabilidad": [b[0] for _, b in pr],
                                   "Error Montecarlo": [1.96 * b[1] for _, b in pr]})
                     .style.format({"Probabilidad": ui.fmt_pct_u, "Error Montecarlo": lambda x: "± " + _fp(x, 2)}, na_rep="n/d"),
                     hide_index=True, width="stretch")
        st.caption("Caídas medidas sobre el índice de valor de la estrategia (TWR), para que las aportaciones y retiradas "
                   "no las oculten ni las inflen.")
    with c2:
        fig = go.Figure(go.Histogram(x=-res["mdd"] * 100, nbinsx=70, marker_color=C["negative"], opacity=0.8,
                                     hovertemplate="Caída máxima %{x:.1f} %: %{y:,} escenarios<extra></extra>"))
        fig.add_vline(x=dd_thr * 100, line=dict(color=C["navy"], dash="dash"), annotation_text="Umbral")
        ui.plain_layout(fig, height=300, title="Distribución de la caída máxima por trayectoria")
        fig.update_xaxes(title="Caída máxima desde el máximo (%)")
        fig.update_yaxes(title="Escenarios")
        st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_dd_fig")
        rt = res["rec_time"][np.isfinite(res["rec_time"]) & (-res["mdd"] > 0.1)]
        if len(rt):
            fig2 = go.Figure(go.Histogram(x=rt, nbinsx=50, marker_color=C["steel"],
                                          hovertemplate="%{x:.1f} años: %{y:,} escenarios<extra></extra>"))
            ui.plain_layout(fig2, height=260, title="Tiempo de máximo a recuperación (caídas > 10 % recuperadas)")
            fig2.update_xaxes(title="Años")
            st.plotly_chart(fig2, width="stretch", config=ui.PLOT_CONFIG, key="mc_rec_fig")
            st.caption(f"{_fp(np.mean(~res['recovered'][-res['mdd'] > 0.1]), 1)} de las trayectorias con caídas > 10 % no "
                       "recuperan su máximo antes del final del horizonte (no aparecen en el histograma).")


def _regimes_tab(model, res, last):
    rg = model["regimes"]
    if "bic" in model:
        with st.expander("Selección del número de regímenes (BIC)", expanded=rg is None):
            st.dataframe(model["bic"].style.format({"Log-verosimilitud": lambda x: ui.num(x, 1), "BIC": lambda x: ui.num(x, 1),
                                                    "Obs. efectivas mínimas": lambda x: ui.num(x, 1),
                                                    "Admisible": lambda b: "Sí" if b else "No"}, na_rep="—"),
                         hide_index=True, width="stretch")
            st.caption(f"Serie de referencia: {last['proxy_label']}. Admisible: cada régimen tiene al menos 12 meses "
                       "(26 semanas) de observaciones efectivas. Menor BIC = mejor equilibrio entre ajuste y complejidad.")
    if rg is None:
        st.info("Esta simulación no usa modelo de regímenes" + (" (los datos no lo justifican; ver la tabla)." if "bic" in model else "."))
        return
    K, w, k = rg["K"], last["weights"], model["k"]
    occ_exp = me.expected_occupancy(rg["P"], rg["p0"], res["T"])
    hist_states = rg["proxy_states"]
    hist_occ = np.bincount(hist_states, minlength=K) / len(hist_states)
    hist_runs = me.run_lengths(hist_states, K)
    sim_runs = res["regime_sim"]["spells"]
    rows = []
    for s in range(K):
        S = rg["S"][s]
        sd = np.sqrt(np.diag(S))
        cs = S / np.outer(sd, sd)
        avg_c = float(cs[np.triu_indices(len(sd), 1)].mean()) if len(sd) > 1 else np.nan
        rows.append({"Régimen": rg["names"][s], "Referencia: rent. anual": rg["proxy_mu"][s] * k,
                     "Referencia: vol. anual": rg["proxy_sd"][s] * np.sqrt(k),
                     "Cartera: rent. log. anual": float(rg["m"][s] @ w * k), "Cartera: vol. anual": float(np.sqrt(w @ S @ w * k)),
                     "Correlación media entre activos": avg_c, "Obs. efectivas (activos)": rg["n_eff"][s],
                     "Peso de los datos (λ)": rg["lam"][s],
                     "Duración media modelo (años)": rg["durations_model"][s] / k,
                     "Duración media histórica (años)": np.mean(hist_runs[s]) / k if hist_runs[s] else np.nan,
                     "Duración media simulada (años)": np.mean(sim_runs[s]) / k if sim_runs[s] else np.nan,
                     "% tiempo histórico": hist_occ[s], "% tiempo estacionario": rg["pi"][s],
                     "% tiempo simulado": res["regime_sim"]["occ"][s], "Régimen inicial": rg["p0"][s]})
    tab = pd.DataFrame(rows)
    pc = [c for c in tab.columns if c.startswith("Referencia") or c.startswith("Cartera") or c.startswith("%") or c == "Régimen inicial"]
    st.dataframe(tab.style.format({**{c: (lambda x: _fp(x)) for c in pc},
                                   "Correlación media entre activos": lambda x: ui.num(x),
                                   "Obs. efectivas (activos)": lambda x: ui.num(x, 1), "Peso de los datos (λ)": lambda x: ui.num(x),
                                   **{c: (lambda x: ui.num(x, 2)) for c in tab.columns if c.startswith("Duración")}}, na_rep="—"),
                 hide_index=True, width="stretch")
    st.caption("Regímenes ordenados por la rentabilidad media de la serie de referencia. Los parámetros de los activos de "
               "cada régimen se estiman ponderando cada fecha por su probabilidad de régimen y se contraen hacia los "
               "valores medios con peso λ = n / (n + nº de activos + 10): con pocos datos, el régimen se parece más a la "
               "media. Después se anclan media y volatilidad incondicionales a los parámetros de entrada. «Cartera»: "
               "pesos objetivo. Las duraciones simuladas excluyen las rachas cortadas por el final del horizonte.")
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for lab, vals, colr in (("Histórico (referencia)", hist_occ, C["slate"]), ("Estacionario (modelo)", rg["pi"], C["steel"]),
                            ("Simulado", res["regime_sim"]["occ"], C["navy"])):
        fig.add_trace(go.Bar(x=rg["names"], y=vals * 100, name=lab, marker_color=colr,
                             hovertemplate="%{x}: %{y:.1f} %<extra>" + lab + "</extra>"))
    ui.plain_layout(fig, height=320, title="Frecuencia de cada régimen", barmode="group")
    fig.update_yaxes(title="% del tiempo", ticksuffix=" %")
    c1.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_reg_occ")
    fig2 = go.Figure()
    for col_, colr in (("Duración media histórica (años)", C["slate"]), ("Duración media modelo (años)", C["steel"]),
                       ("Duración media simulada (años)", C["navy"])):
        fig2.add_trace(go.Bar(x=tab["Régimen"], y=tab[col_], name=col_.replace(" (años)", ""), marker_color=colr))
    ui.plain_layout(fig2, height=320, title="Duración media de cada régimen (años)", barmode="group")
    c2.plotly_chart(fig2, width="stretch", config=ui.PLOT_CONFIG, key="mc_reg_dur")
    st.markdown("###### Matriz de transición estimada (probabilidad de pasar del régimen de la fila al de la columna en un periodo)")
    st.dataframe(pd.DataFrame(rg["P"], index=rg["names"], columns=rg["names"]).style.format(lambda x: _fp(x, 1)), width="stretch")
    idx = rg["proxy_index"]
    if len(idx) == len(hist_states):
        lvl = np.exp(np.cumsum(last["proxy"].reindex(idx).fillna(0).values)) if last["proxy"] is not None else None
        if lvl is not None:
            fig3 = go.Figure()
            pal = ["rgba(194,65,75,0.22)", "rgba(183,131,47,0.20)", "rgba(127,163,200,0.18)", "rgba(21,128,61,0.16)"][-K:] \
                if K < 4 else ["rgba(194,65,75,0.28)", "rgba(183,131,47,0.22)", "rgba(127,163,200,0.18)", "rgba(21,128,61,0.16)"]
            if K == 2:
                pal = ["rgba(194,65,75,0.22)", "rgba(21,128,61,0.12)"]
            for s in range(K):
                fig3.add_trace(go.Bar(x=idx, y=np.where(hist_states == s, lvl.max() * 1.05, np.nan), marker_color=pal[s],
                                      marker_line_width=0, name=rg["names"][s], hoverinfo="skip", width=None))
            fig3.add_trace(go.Scatter(x=idx, y=lvl, mode="lines", name=last["proxy_label"], line=dict(color=C["navy"], width=1.6),
                                      hovertemplate="%{x|%m/%Y}: %{y:.2f}<extra></extra>"))
            ui.plain_layout(fig3, height=330, title="Regímenes identificados en la serie de referencia (más probable en cada fecha)",
                            barmode="overlay", bargap=0)
            fig3.update_yaxes(title="Índice (base 1)", type="log")
            st.plotly_chart(fig3, width="stretch", config=ui.PLOT_CONFIG, key="mc_reg_hist")


def _checks_tab(model, res, last):
    chk = pd.DataFrame(last["chk"])
    icon = {"ok": "✅ Correcto", "aviso": "⚠️ Aviso", "error": "❌ Error"}
    chk["Estado"] = chk["Estado"].map(icon)
    st.markdown("###### Controles automáticos de la simulación")
    st.dataframe(chk, hide_index=True, width="stretch")
    st.caption("Un error invalida los resultados. Medias, volatilidades y correlaciones se comparan con las del modelo "
               "calibrado con el error estándar de la propia simulación; la capitalización, los flujos y el rebalanceo se "
               "contrastan con una implementación de referencia independiente, paso a paso, sobre las mismas rentabilidades.")
    if model.get("nu") is not None:
        ci = model.get("nu_ci", (np.nan, np.nan))
        st.markdown(f"**t de Student:** ν = {ui.num(model['nu'], 1)}"
                    + (f" (estimado por máxima verosimilitud; IC 95 % {ui.num(ci[0], 1)} – {ui.num(ci[1], 1)})"
                       if model.get("nu_hat") is not None else "")
                    + ". Matriz de dispersión = Σ·(ν−2)/ν, de modo que la covarianza es Σ; el mismo factor de escala "
                      "para todos los activos genera dependencia de cola conjunta.")
    if model.get("block"):
        st.markdown(f"**Bootstrap:** longitud media de bloque {ui.num(model['block'], 1)} periodos"
                    + (f" (automática, Politis y White, sobre las rentabilidades y sus cuadrados: {ui.num(model.get('block_auto', np.nan), 1)})"
                       if "block_auto" in model else "") + ".")
    st.markdown("###### Validación histórica y de robustez")
    st.caption("Bajo demanda (tarda algo más): compara el modelo con el histórico, hace una prueba fuera de muestra y mide la "
               "sensibilidad a ν, a la longitud de bloque, a la ventana histórica y a la semilla.")
    if st.button("Ejecutar validación histórica", icon=":material/fact_check:", key="mc_hval_btn"):
        with st.spinner("Validando frente al histórico…"):
            out = {}
            out["hist"] = me.compare_with_history(model, last["weights"], last["reb"], 2000, last["seed"])
            k = model["k"]
            out["oos"] = me.out_of_sample(model["R"], model["dates"], k, last["proxy"], last["weights"], last["reb"],
                                          last["cfg"])
            out["sens"] = me.sensitivity(last["cfg"], model["R"], model["dates"], k, last["mu"], last["sig"], last["corr"],
                                         last["weights"], last["proxy"], last["v0"], last["years"], last["reb"],
                                         last["cost"], last["flow"], last["flow_freq"], n_paths=10_000)
            st.session_state["mc2_hval"] = out
    hv = st.session_state.get("mc2_hval")
    if hv:
        st.markdown("**1. El modelo frente al histórico (mismo periodo)**")
        st.dataframe(_hist_view(hv["hist"]), hide_index=True, width="stretch")
        st.caption("Se simulan trayectorias de la misma longitud que el histórico y se sitúa el valor histórico en su "
                   "distribución. Compatible si cae entre el percentil 2,5 y el 97,5. Ojo: el modelo se calibró con este "
                   "mismo periodo, así que esta comparación NO es una validación independiente. (Las duraciones y "
                   "correlaciones en caídas usan las filas indicadas como «periodos».)")
        st.markdown("**2. Validación fuera de muestra**")
        o = hv["oos"]
        if not o["ok"]:
            st.info(o["msg"])
        else:
            st.markdown(f"Calibración con {o['train'][0]:%m/%Y} – {o['train'][1]:%m/%Y}; prueba con {o['test'][0]:%m/%Y} – "
                        f"{o['test'][1]:%m/%Y}. Rentabilidad acumulada real del tramo de prueba: **{_fp(o['real_cum'])}**; el "
                        f"modelo calibrado sin ver ese tramo daba P5 {_fp(o['sim_p5'])}, mediana {_fp(o['sim_p50'])}, P95 "
                        f"{_fp(o['sim_p95'])} (el resultado real queda en el percentil {_fp(o['pctl_cum'], 0)}).")
            st.dataframe(_hist_view(o["tab"]), hide_index=True, width="stretch")
            st.caption("Una sola ventana de prueba es evidencia débil: indica si el modelo es claramente incompatible, no "
                       "que sea correcto.")
        st.markdown("**3. Sensibilidad (10.000 simulaciones por variante, mismo resto de supuestos)**")
        s = hv["sens"]
        st.dataframe(s.style.format({c: eur for c in ["P5", "Mediana", "P95"]}
                                    | {"P(pérdida)": ui.fmt_pct_u, "ES 95 % horizonte": lambda x: _fp(x),
                                       "Caída máx. mediana": lambda x: _fp(x)}, na_rep="—"),
                     hide_index=True, width="stretch")
        st.caption("ES 95 %: pérdida media del 5 % peor sobre lo aportado (negativo = incluso ahí hay ganancia). "
                   "Las diferencias entre semillas miden el error de muestreo; entre ν, bloques y ventanas, el riesgo de "
                   "modelo y el error de estimación de parámetros. Aumentar las simulaciones solo reduce el primero.")


def _hist_view(h: pd.DataFrame) -> pd.DataFrame:
    """Tabla de comparación con el histórico, con la unidad adecuada para cada estadístico."""
    def f(key, x):
        if not np.isfinite(x):
            return "n/d"
        if "(años)" in key:
            return f"{ui.num(x, 1)} años"
        if "(periodos)" in key:
            return f"{ui.num(x, 1)} periodos"
        if key.startswith("Correlación"):
            return ui.num(x, 2)
        return _fp(x)
    out = pd.DataFrame({"Estadístico": h["Estadístico"]})
    for c in ["Histórico", "Simulado P5", "Simulado mediana", "Simulado P95"]:
        out[c] = [f(k_, v_) for k_, v_ in zip(h["Estadístico"], h[c])]
    out["Percentil del histórico"] = [_fp(x, 0) for x in h["Percentil del histórico"]]
    out["Compatible"] = ["Sí" if b else "No (fuera de P2,5–P97,5)" for b in h["Compatible"]]
    return out


def _precision_tab(res, sm, last):
    st.markdown("###### Convergencia al aumentar las simulaciones")
    cv = sm["convergence"]
    st.dataframe(cv.style.format({"Simulaciones": _fmt_int, "Mediana": eur, "P5": eur, "P95": eur, "Media": eur,
                                  "P(pérdida)": ui.fmt_pct_u, "ES 95 % (%)": lambda x: _fp(x)}), hide_index=True, width="stretch")
    st.caption("Mismas trayectorias, tomando las primeras 10 %, 25 %, 50 % y 100 % (reproducibles con la semilla). Los "
               "estadísticos deben estabilizarse dentro del error de muestreo; los percentiles extremos y el ES son los "
               "que más tardan.")
    st.markdown("###### Tipos de incertidumbre")
    st.markdown(
        "- **Error de muestreo Montecarlo:** se reduce con más simulaciones (intervalos de la pestaña «Patrimonio final»).\n"
        "- **Error de estimación de parámetros:** la rentabilidad esperada, volatilidades y correlaciones son estimaciones; "
        "actívalo con «Incluir incertidumbre de los parámetros"
        + ("» (activado en esta simulación)." if last["param_unc"] else "» (desactivado en esta simulación).") + "\n"
        "- **Riesgo de modelo:** la forma de la distribución, los regímenes y la dependencia son supuestos; compáralos en "
        "«Controles y validación» → sensibilidad.\n"
        "- **Cambios estructurales:** el futuro puede no parecerse al histórico usado; ningún número de simulaciones lo corrige.")


# =============================================================================
# B. Escenarios históricos y de estrés
# =============================================================================
def _stress_block(last):
    with ui.card("mc_stress"):
        ui.block("3 · Escenarios históricos y de estrés", "Cómo habría respondido la cartera a episodios reales")
        st.caption("No es una simulación probabilística: muestra el efecto de episodios concretos con los pesos objetivo "
                   "(comprar y mantener durante el episodio). Fechas de máximo y mínimo del S&P 500 como referencia común. "
                   "Se usan los datos reales de cada activo en euros cuando existen.")
        if st.button("Calcular escenarios históricos", icon=":material/history:", key="mc_stress_btn"):
            with st.spinner("Reconstruyendo episodios con los datos disponibles…"):
                series = {}
                for sid in last["sids"]:
                    s, _, _ = q.price_eur(sid, last["fx"], last["use_ov"])
                    series[sid] = s.dropna()
                st.session_state["mc2_stress"] = me.historical_stress(series, dict(zip(last["sids"], last["names"])),
                                                                      dict(zip(last["sids"], last["weights"])), last["model"])
        rows = st.session_state.get("mc2_stress")
        if not rows:
            return
        tab = pd.DataFrame([{k: v for k, v in r.items() if k not in ("path", "assets")} for r in rows])
        for c in ("Rentabilidad", "Caída máxima", "Recuperación", "P5 sintético", "P95 sintético"):
            if c not in tab:
                tab[c] = np.nan
        view = tab[["Episodio", "Desde", "Hasta", "Tipo", "Rentabilidad", "Caída máxima", "Recuperación", "P5 sintético",
                    "P95 sintético", "Nota"]].copy()
        for c in ("Rentabilidad", "Caída máxima", "Recuperación", "P5 sintético", "P95 sintético"):
            view[c] = pd.to_numeric(view[c], errors="coerce")
        view["Variación sobre el capital inicial (€)"] = view["Rentabilidad"] * last["v0"]
        view = view.rename(columns={"Rentabilidad": "Rentabilidad (mediana si es sintético)"})
        st.dataframe(view.style.format({"Desde": lambda d: f"{d:%d/%m/%Y}", "Hasta": lambda d: f"{d:%d/%m/%Y}",
                                        "Rentabilidad (mediana si es sintético)": lambda x: _fp(x),
                                        "Caída máxima": lambda x: _fp(x),
                                        "Recuperación": lambda x: f"{ui.num(x, 1)} años" if np.isfinite(x) else "—",
                                        "P5 sintético": lambda x: _fp(x), "P95 sintético": lambda x: _fp(x),
                                        "Variación sobre el capital inicial (€)": eur}, na_rep="—"),
                     hide_index=True, width="stretch",
                     column_config={"Nota": st.column_config.TextColumn(width="large")})
        st.caption("«Histórico»: datos reales de todos los activos. «Aproximación»: algún activo sin datos se sustituye por "
                   "β × el activo con datos más correlacionado (se indica β y R²; omite el riesgo específico). "
                   "«Sintético»: ningún activo tiene datos; se usa el régimen de crisis del modelo durante la duración del "
                   "episodio (no es una reproducción histórica). Recuperación: años desde el mínimo hasta recuperar el "
                   "valor previo al episodio, con datos reales posteriores. Con datos semanales o mensuales, la caída "
                   "intrasemanal real puede ser mayor.")
        paths = [r for r in rows if "path" in r]
        if paths:
            fig = go.Figure()
            for i, r in enumerate(paths):
                pth = r["path"]
                days = (pth.index - pth.index[0]).days
                fig.add_trace(go.Scatter(x=days, y=pth.values * 100, mode="lines", name=r["Episodio"]
                                         + (" (aprox.)" if r["Tipo"].startswith("Aprox") else ""),
                                         line=dict(width=2, color=cfg.ASSET_LINE_COLORS[i % len(cfg.ASSET_LINE_COLORS)],
                                                   dash="dot" if r["Tipo"].startswith("Aprox") else "solid"),
                                         hovertemplate="Día %{x}: %{y:.1f}<extra>" + r["Episodio"] + "</extra>"))
            fig.add_hline(y=100, line=dict(color=C["grey"], dash="dash"))
            ui.plain_layout(fig, height=380, title="Valor de la cartera durante cada episodio (base 100 al inicio)")
            fig.update_xaxes(title="Días naturales desde el máximo de referencia")
            fig.update_yaxes(title="Base 100")
            st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_stress_fig")
            with st.expander("Rentabilidad de cada activo en cada episodio"):
                st.dataframe(pd.DataFrame({r["Episodio"]: r["assets"] for r in paths}).T.style.format(lambda x: _fp(x)),
                             width="stretch")


# =============================================================================
# Escenarios guardados y conclusión
# =============================================================================
def _scenarios_block(current):
    with ui.card("mc_scen"):
        ui.block("4 · Comparación", "Simulaciones guardadas")
        saved = cfg.get_setting("mc2_scenarios", []) or []
        if current is not None:
            last, sm, target = current
            res = last["res"]
            c1, c2 = st.columns([2, 1])
            name = c1.text_input("Nombre", value=f"Simulación {len(saved) + 1}", key="mc_scn_name2")
            if c2.button("Guardar esta simulación para comparar", width="stretch"):
                pts = np.unique(np.linspace(0, res["T"], min(res["T"] + 1, 160)).astype(int))
                pc = np.percentile(res["bands_W"][:, pts], [5, 50, 95], axis=0) / res["v0"]
                saved.append({"Simulación": name, "Cartera": last["pname"], "Método": METHODS[last["model"]["method"]],
                              "Horizonte (años)": res["years"], "Simulaciones": last["n_sims"], "Rebalanceo": last["reb"],
                              "Mediana final": sm["median"][0], "P5": sm["pct"][5][0], "P95": sm["pct"][95][0],
                              "P(pérdida)": sm["p_loss"][0], "ES 95 % (horizonte)": sm["risk"][0]["ES (%)"],
                              "Caída máx. mediana": sm["mdd_median"], "TWR anual mediana": sm["ret"]["twr_median"],
                              "_t": (pts / res["k"]).tolist(), "_p5": pc[0].tolist(), "_p50": pc[1].tolist(),
                              "_p95": pc[2].tolist()})
                cfg.set_setting("mc2_scenarios", saved[-12:])
                st.rerun()
        if not saved:
            st.caption("Guarda simulaciones con distintos métodos o parámetros para compararlas aquí.")
            return
        df = pd.DataFrame(saved)
        st.dataframe(df[[c for c in df.columns if not c.startswith("_")]].style.format(
            {"Mediana final": eur, "P5": eur, "P95": eur, "P(pérdida)": ui.fmt_pct_u, "ES 95 % (horizonte)": lambda x: _fp(x),
             "Caída máx. mediana": lambda x: _fp(x), "TWR anual mediana": lambda x: _fp(x),
             "Horizonte (años)": lambda x: ui.num(x, 1), "Simulaciones": _fmt_int}), hide_index=True, width="stretch")
        fig = go.Figure()
        pal = [C["navy"], C["inflation"], "#3E7CB1", C["positive"], "#6C5B7B", C["slate"], C["negative"], "#2F4858"]
        for i, s in enumerate(saved):
            col = pal[i % len(pal)]
            for key, dash, show in (("_p50", "solid", True), ("_p5", "dot", False), ("_p95", "dot", False)):
                fig.add_trace(go.Scatter(x=s["_t"], y=np.array(s[key]) * 100, mode="lines", legendgroup=s["Simulación"],
                                         name=s["Simulación"], showlegend=show, line=dict(color=col, width=2.2 if show else 1, dash=dash),
                                         hovertemplate="Año %{x:.1f}: %{y:.0f} % del capital<extra>" + s["Simulación"] + "</extra>"))
        fig.add_hline(y=100, line=dict(color=C["grey"], width=1, dash="dash"))
        ui.plain_layout(fig, height=400, title="Mediana (línea) y P5–P95 (puntos), en % del capital inicial")
        fig.update_xaxes(title="Años")
        fig.update_yaxes(title="% del capital inicial", side="right")
        st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="mc_scn_fig")
        e1, e2, e3 = st.columns([2, 1, 1])
        drop = e1.selectbox("Simulación", [s["Simulación"] for s in saved], key="mc_scn_drop2", label_visibility="collapsed")
        if e2.button("Eliminar", width="stretch", key="mc_scn_del"):
            cfg.set_setting("mc2_scenarios", [s for s in saved if s["Simulación"] != drop])
            st.rerun()
        if e3.button("Borrar todas", width="stretch", key="mc_scn_clear"):
            cfg.set_setting("mc2_scenarios", [])
            st.rerun()


def _interpretation(sm, res, model, last, bad):
    with ui.card("mc_interp"):
        ui.block("Interpretación", "Qué dicen los resultados")
        inv = float(np.median(res["invested"]))
        es = sm["risk"][0]
        rg = model["regimes"]
        reg_txt = (f"El modelo alterna entre {rg['K']} regímenes ({', '.join(rg['names'])}) estimados con "
                   f"{last['proxy_label']}." if rg is not None else "No se usan regímenes de mercado.")
        ui.note(
            ("<b>Atención: los controles automáticos han detectado errores; no uses estas cifras.</b><br>" if bad else "")
            + f"<b>Escenario central.</b> Con {eur(inv)} aportados y {num_years(res['years'])}, la mitad de los escenarios "
            f"termina por encima de {eur(sm['median'][0])} y la otra mitad por debajo. El 90 % central queda entre "
            f"{eur(sm['pct'][5][0])} y {eur(sm['pct'][95][0])}.<br>"
            f"<b>Riesgo.</b> Probabilidad de terminar por debajo de lo aportado: {pct(sm['p_loss'][0], signed=False)}. En el 5 % "
            f"de peores escenarios, la pérdida media al final es del {_fp(es['ES (%)'])} de lo aportado (ES 95 %). La "
            f"caída máxima mediana durante el recorrido es del {_fp(-sm['mdd_median'])}.<br>"
            f"<b>Modelo.</b> {METHODS[model['method']]}. {reg_txt} Las rentabilidades esperadas de entrada determinan el "
            "centro de la distribución y son la principal fuente de incertidumbre.<br>"
            "<b>Importante.</b> Son estimaciones bajo supuestos explícitos, no predicciones ni garantías. No incluyen "
            "impuestos ni comisiones de gestión (sí los costes de rebalanceo indicados).")