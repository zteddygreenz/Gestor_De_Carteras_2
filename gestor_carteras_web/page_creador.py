# ============================================================
# CELDA 6C · Hoja «Creador de carteras»
# ============================================================
"""
page_creador.py — Hoja «Creador de carteras».

Flujo: cartera de partida → rentabilidad esperada por CAPM y volatilidad histórica →
matriz de correlaciones (histórica o editable) → restricciones → optimización de
Markowitz → VaR paramétrico → transferencia a la pantalla principal → CSV de históricos.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import composition as cp
import config as cfg
import extras as ex
import quant as q
import ui
from ui import C, eur, kpi, pct

OBJECTIVES = {"minvol": "Minimizar la volatilidad", "maxret": "Maximizar la rentabilidad esperada",
              "maxsharpe": "Maximizar el ratio de Sharpe"}
OBJ_LABELS = OBJECTIVES | {"frontier": "Punto elegido de la frontera eficiente"}
HORIZONS = {"1 día": 1, "1 semana (5 días)": 5, "1 mes (21 días)": 21, "3 meses (63 días)": 63,
            "1 año (252 días)": 252, "Personalizado": None}


def replace_current_portfolio(assets: pd.DataFrame, weights_pct: np.ndarray) -> None:
    with cfg.connect() as con:
        con.execute("DELETE FROM portfolio_assets")
        pos = 0
        for r, w in zip(assets.to_dict("records"), weights_pct):
            if w <= 0:
                continue
            con.execute("INSERT INTO portfolio_assets VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (r["series_id"], r["ticker"], r["name"], r.get("asset_type"), r.get("exchange"),
                         r.get("currency"), float(w), r.get("source"), pos, cfg.utc_now_iso()))
            pos += 1
    cfg.persist_to_storage()


def render(ctx: dict) -> None:
    prefs = ctx["prefs"]
    ui.page_intro("Creador de carteras", "Optimiza una de tus carteras con el modelo de Markowitz: rentabilidades "
                  "esperadas por CAPM, volatilidades y correlaciones históricas, restricciones de peso y VaR.")

    # ------------------------------------------------------------------ 1
    with ui.card("opt_b1"):
        ui.block("1 · Cartera de partida", "Activos y datos históricos")
        a1, a2, a3, a4, a5 = st.columns([2.2, 1, 1, 1, 1.1])
        with a1:
            pname, assets = ui.portfolio_selector("Cartera", "opt_portfolio")
        hs = ui.remember("opt_hs", a2.date_input("Histórico desde", format="DD/MM/YYYY", max_value=date.today(),
                                                 value=ui.recall("opt_hs", pd.Timestamp(prefs["start"]).date())))
        he = ui.remember("opt_he", a3.date_input("Histórico hasta", format="DD/MM/YYYY", max_value=date.today(),
                                                 value=ui.recall("opt_he", date.today())))
        freqs = list(q.FREQ_LABELS)
        freq = ui.remember("opt_freq", a4.selectbox("Frecuencia", freqs, index=freqs.index(ui.recall("opt_freq", "W")),
                                                    format_func=q.FREQ_LABELS.get))
        use_ov = ui.remember("opt_useov", a5.checkbox("Usar CSV adjuntados", value=ui.recall("opt_useov", True),
                                                      help="Los CSV se adjuntan al final de esta hoja."))
        if assets.empty:
            st.info("La cartera elegida no tiene activos. Puedes adjuntar CSV al final de la hoja una vez elegida una cartera.")
            return
        if len(assets) < 2:
            st.info("Markowitz necesita al menos dos activos.")
            _csv_block(assets, _saved_bench_name())
            return
        if hs >= he:
            st.error("La fecha inicial del histórico debe ser anterior a la final.")
            return
        with st.spinner("Preparando rendimientos históricos…"):
            rd = ui.returns_for(assets, hs, he, prefs["fx"], freq, use_ov)
        if not rd.ok:
            ui.show_messages(rd.warnings, rd.errors)
            _csv_block(assets, _saved_bench_name())
            return
        st.caption(f"Periodo común: {rd.start:%d/%m/%Y} – {rd.end:%d/%m/%Y} · {len(rd.simple)} rendimientos "
                   f"{q.FREQ_LABELS[freq].lower()}es en EUR · fuentes: "
                   + ", ".join(f"{rd.names[s]}: {rd.sources[s]}" for s in rd.simple.columns))
        key = (pname, tuple(assets["series_id"]), freq, str(rd.start), str(rd.end), use_ov)
        names = [rd.names[s] for s in assets["series_id"]]
        hist_corr = pd.DataFrame(rd.simple[assets["series_id"]].corr().values, index=names, columns=names)

    # ------------------------------------------------------------------ 2
    with ui.card("opt_b2"):
        ui.block("2 · Rentabilidad esperada", "CAPM: E(ri) = rf + β · [E(rm) − rf]")
        ust, ust_src = q.latest_yield(q.UST_SID)
        bund, bund_src = q.latest_yield(q.BUND_SID)
        y1, y2, y3, y4 = st.columns([1, 1, 1.6, 1])
        kpi(y1, "US 10Y Treasury", ui.fmt_pct_u(None if ust is None else ust / 100), ust_src)
        kpi(y2, "Bund alemán 10 años", ui.fmt_pct_u(None if bund is None else bund / 100), bund_src)
        erm_opts = {"premium": "rf + prima de riesgo de mercado", "historica": "Rentabilidad histórica anualizada del benchmark"}
        erm_mode = ui.remember("opt_erm", y3.radio("E(rm)", list(erm_opts), format_func=erm_opts.get,
                                                   index=list(erm_opts).index(ui.recall("opt_erm", "premium"))))
        erp = ui.remember("opt_erp", y4.number_input("Prima de riesgo de mercado (%)", min_value=0.0, max_value=15.0,
                                                     step=0.5, value=float(ui.recall("opt_erp", 5.0)),
                                                     disabled=erm_mode != "premium")) / 100
        if ust is None or bund is None:
            st.warning("Falta algún tipo a 10 años: pulsa «Actualizar datos» en la barra lateral o escribe rf en la tabla.")

        # Benchmark (mercado de referencia) para calcular las betas; la elección queda guardada.
        b_opts = q.beta_benchmark_options()
        b_ids = [o["id"] for o in b_opts]
        if st.session_state.get("opt_beta_bench") not in b_ids:          # valor guardado de la última vez
            saved_b = cfg.get_setting("beta_bench_id", b_ids[0])
            st.session_state["opt_beta_bench"] = saved_b if saved_b in b_ids else b_ids[0]
        if "opt_beta_bench_name" not in st.session_state:
            st.session_state["opt_beta_bench_name"] = cfg.get_setting("beta_bench_name", "") or ""
        z1, z2 = st.columns([2.2, 1.6])
        bench_id = z1.selectbox("Benchmark para calcular las betas", b_ids, key="opt_beta_bench",
                                format_func=lambda i: next(o["label"] for o in b_opts if o["id"] == i))
        if cfg.get_setting("beta_bench_id") != bench_id:
            cfg.set_setting("beta_bench_id", bench_id)
        bench_name = None
        if bench_id == q.OTHER_BENCH_ID:
            bench_name = z2.text_input("Nombre del benchmark", key="opt_beta_bench_name",
                                       placeholder="Ej.: MSCI ACWI Net Return").strip() or None
            if (bench_name or "") != (cfg.get_setting("beta_bench_name", "") or ""):
                cfg.set_setting("beta_bench_name", bench_name or "")
            if bench_name:
                stt = q.custom_bench_status(bench_name)
                if stt["available"]:
                    z2.caption(f"Datos guardados: {stt['n']} observaciones ({stt['first']} – {stt['last']}).")
                else:
                    st.info(f"Adjunta el CSV con los datos de «{bench_name}» en el bloque 8 (al final de la hoja) y "
                            f"asígnalo a «Benchmark de las betas: {bench_name}». Si son rendimientos, indica si están en % "
                            "o en tanto por uno.")
            bench = {"label": bench_name or q.OTHER_BENCH_LABEL, "ticker": None,
                     "series_id": q.custom_bench_sid(bench_name) if bench_name else None}
        else:
            bench = next(o for o in b_opts if o["id"] == bench_id)
            z2.caption("Datos de Yahoo Finance. Se descargan si aún no están guardados.")

        capm_key = key + (erm_mode, round(erp, 6), bench_id, bench_name, cfg.data_version())
        if st.session_state.get("opt_capm_key") != capm_key:
            with st.spinner("Calculando betas y rentabilidades esperadas…"):
                tab, warns = q.capm_table(assets, rd, hs, he, freq, use_ov, erm_mode, erp, bench)
            pts = [ui.is_points(s_) or (use_ov and ui.is_points(q.override_sid(s_))) for s_ in tab["series_id"]]
            tab["Divisa"] = [ui.POINTS if p_ else d_ for p_, d_ in zip(pts, tab["Divisa"])]
            if any(pts):
                warns = warns + ["Series en puntos de índice: no tienen divisa, así que se usan sin tipo de cambio y "
                                 "se les asigna por defecto el Bund como rf. Si el índice es de EE. UU., puedes "
                                 "escribir el rf del Treasury en la tabla."]
            st.session_state["opt_capm"], st.session_state["opt_capm_warn"] = tab, warns
            st.session_state["opt_capm_key"] = capm_key
            st.session_state.pop("opt_result", None)
        with st.expander("Cómo se calculan rf, β y E(rm)", icon=":material/info:"):
            st.markdown("rf: Treasury para activos en USD y Bund para el resto (índices amplios según la divisa del ETF o fondo; "
                        "las series en puntos de índice no tienen divisa y reciben el Bund, editable). "
                        "β = Cov(x, y) / Var(y), con Cov(x, y) = ρxy · σx · σy, para todos los activos (acciones, fondos, ETF…): "
                        "x son los rendimientos del activo, y los del benchmark elegido, en las mismas fechas y con la frecuencia "
                        "elegida; σ es la desviación típica poblacional (σ² = Σ(xi − μ)² / N). ρ y σ se muestran en la tabla "
                        "(σ anualizada). Con prima de riesgo, E(rm) = rf del activo + prima, así que E(rm) − rf es la prima. "
                        "Puedes editar rf, β, E(rm) y la volatilidad.")
        edited = st.data_editor(
            st.session_state["opt_capm"], hide_index=True, width="stretch", key=f"capm_ed_{hash(capm_key)}",
            column_order=["Activo", "Ticker", "Tipo", "Divisa", "Benchmark (β)", "Tipo sin riesgo", "rf (%)",
                          "ρ con benchmark", "σ activo (%)", "σ benchmark (%)", "Beta", "E(rm) (%)", "Volatilidad (%)"],
            disabled=["Activo", "Ticker", "Tipo", "Divisa", "Benchmark (β)", "Tipo sin riesgo", "ρ con benchmark",
                      "σ activo (%)", "σ benchmark (%)"],
            column_config={"rf (%)": st.column_config.NumberColumn(format="%.2f"),
                           "ρ con benchmark": st.column_config.NumberColumn(format="%.2f"),
                           "σ activo (%)": st.column_config.NumberColumn(format="%.2f"),
                           "σ benchmark (%)": st.column_config.NumberColumn(format="%.2f"),
                           "Beta": st.column_config.NumberColumn(format="%.2f"),
                           "E(rm) (%)": st.column_config.NumberColumn(format="%.2f"),
                           "Volatilidad (%)": st.column_config.NumberColumn(min_value=0.0, format="%.2f")})
        st.session_state["opt_capm"] = edited            # las ediciones se conservan al cambiar de hoja
        ui.show_messages(st.session_state.get("opt_capm_warn", []), [], "Avisos del CAPM")
        if edited[["rf (%)", "Beta", "E(rm) (%)", "Volatilidad (%)"]].isna().any().any():
            st.error("Completa rf, β, E(rm) y volatilidad de todos los activos.")
            _csv_block(assets, bench_name)
            return
        mu = q.capm_expected(edited).values
        vols = edited["Volatilidad (%)"].astype(float).values / 100
        summ = pd.DataFrame({"Activo": edited["Activo"], "E(ri) CAPM": mu, "Volatilidad": vols,
                             "Peso actual": assets["weight"].values / 100})
        st.dataframe(summ.style.format({"E(ri) CAPM": ui.fmt_pct, "Volatilidad": ui.fmt_pct_u, "Peso actual": ui.fmt_pct_u})
                     .map(ui.style_signed, subset=["E(ri) CAPM"]), hide_index=True, width="stretch")
        st.caption("E(ri) está en la divisa del mercado de cada activo (no se prevé variación del tipo de cambio); la "
                   "volatilidad y las correlaciones se miden en euros, porque la cartera se valora en euros.")

    # ------------------------------------------------------------------ 3
    with ui.card("opt_b3"):
        ui.block("3 · Correlaciones", "Matriz histórica y matriz editable")
        if st.session_state.get("opt_corr_key") != key:
            st.session_state["opt_corr_key"] = key
            st.session_state["opt_corr_edit"] = hist_corr.copy()
        t1, t2 = st.tabs(["Matriz histórica", "Matriz editable"])
        with t1:
            hm = go.Figure(go.Heatmap(z=hist_corr.values, x=names, y=names, zmin=-1, zmax=1,
                                      colorscale=[[0, C["negative"]], [0.5, "#F5F7FA"], [1, C["navy"]]],
                                      text=np.round(hist_corr.values, 2), texttemplate="%{text}",
                                      hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
            ui.plain_layout(hm, height=max(300, 60 * len(names) + 80))
            hm.update_yaxes(autorange="reversed")
            st.plotly_chart(hm, width="stretch", config=ui.PLOT_CONFIG)
            st.caption(f"Correlaciones de rendimientos {q.FREQ_LABELS[freq].lower()}es en EUR, {rd.start:%d/%m/%Y} – {rd.end:%d/%m/%Y}.")
        with t2:
            st.caption("Escribe los valores que quieras (entre −1 y 1). La diagonal es 1; si la matriz no es simétrica o no es "
                       "coherente, se ajusta automáticamente a la matriz válida más cercana.")
            ce = st.data_editor(st.session_state["opt_corr_edit"], width="stretch", key=f"corr_ed_{hash(key)}",
                                column_config={c: st.column_config.NumberColumn(min_value=-1.0, max_value=1.0, format="%.2f")
                                               for c in names})
            st.session_state["opt_corr_edit"] = ce
            if st.button("Restablecer a la matriz histórica"):
                st.session_state.pop("opt_corr_key", None)
                st.rerun()
        mat_opts = ["Histórica", "Editable"]
        mat_choice = ui.remember("opt_mat", st.radio("Matriz para la optimización", mat_opts, horizontal=True,
                                                     index=mat_opts.index(ui.recall("opt_mat", "Histórica"))))
        corr, msgs = q.validate_corr(hist_corr if mat_choice == "Histórica" else st.session_state["opt_corr_edit"])
        for m in msgs:
            st.caption(f"Matriz {mat_choice.lower()}: {m}")
        if corr is None:
            _csv_block(assets, bench_name)
            return
        cov = q.cov_from(vols, corr)

    # ------------------------------------------------------------------ 4
    with ui.card("opt_b4"):
        ui.block("4 · Restricciones", "Límites de peso por activo y por grupo")
        if st.session_state.get("opt_bounds_key") != key:
            st.session_state["opt_bounds_key"] = key
            st.session_state["opt_bounds"] = pd.DataFrame({"Activo": names, "Peso mínimo (%)": 0.0, "Peso máximo (%)": 100.0})
            st.session_state["opt_groups"] = []
        bed = st.data_editor(st.session_state["opt_bounds"], hide_index=True, width="stretch", disabled=["Activo"],
                             key=f"bounds_ed_{hash(key)}",
                             column_config={"Peso mínimo (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.2f"),
                                            "Peso máximo (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, format="%.2f")})
        st.session_state["opt_bounds"] = bed
        st.markdown("###### Restricciones de grupo")
        g1, g2, g3, g4 = st.columns([2.6, 0.8, 1, 1])
        g_assets = g1.multiselect("Activos del grupo", names, key="opt_g_assets")
        g_op = g2.selectbox("Condición", ["≤", "≥", "="], key="opt_g_op",
                            help="≤: como máximo · ≥: como mínimo · =: exactamente ese peso conjunto.")
        g_lim = g3.number_input("Límite conjunto (%)", min_value=0.0, max_value=100.0, value=50.0, step=5.0, key="opt_g_lim")
        if g4.button("Añadir restricción", width="stretch"):
            if not g_assets:
                st.error("Elige al menos un activo.")
            else:
                st.session_state["opt_groups"].append({"assets": g_assets, "op": g_op, "limit": g_lim / 100,
                                                       "label": f"{' + '.join(g_assets)} {g_op} {g_lim:.1f} %"})
                st.rerun()
        groups_ui = st.session_state.get("opt_groups", [])
        if groups_ui:
            for i, g in enumerate(groups_ui):
                h1, h2 = st.columns([5, 1])
                h1.markdown(f"- {g['label']}")
                if h2.button("Quitar", key=f"opt_g_del_{i}"):
                    groups_ui.pop(i)
                    st.rerun()
        else:
            st.caption("Ejemplos: «Activo A + Activo B ≤ 40 %» limita lo que pueden pesar juntos; «Activo A + Activo B = "
                       "60 %» fija su peso conjunto. Para fijar el peso de un solo activo, pon el mismo valor como "
                       "mínimo y máximo en la tabla o usa «=» con ese activo.")
        bounds = [(float(r["Peso mínimo (%)"]) / 100, float(r["Peso máximo (%)"]) / 100) for _, r in bed.iterrows()]
        # Restricciones tal como las define el usuario (para mostrar y exportar)…
        groups_view = [{"idx": [names.index(a) for a in g["assets"]], "op": g["op"], "limit": g["limit"],
                        "label": g["label"]} for g in groups_ui]
        # …y para el optimizador: «=» equivale a «≤» y «≥» con el mismo límite.
        groups = []
        for g in groups_view:
            if g["op"] == "=":
                groups += [dict(g, op="≤"), dict(g, op="≥")]
            else:
                groups.append(g)
        for e in q.feasibility(bounds, groups):
            st.error(e)

    # ------------------------------------------------------------------ 5
    with ui.card("opt_b5"):
        ui.block("5 · Optimización", "Markowitz")
        o1, o2, o3 = st.columns([2, 1, 1])
        objective = ui.remember("opt_obj", o1.radio("Objetivo", list(OBJECTIVES), format_func=OBJECTIVES.get,
                                                    index=list(OBJECTIVES).index(ui.recall("opt_obj", "maxsharpe"))))
        rf_default = bund if bund is not None else 2.5
        rf_p = ui.remember("opt_rfp", o2.number_input("rf para el Sharpe de la cartera (%)", step=0.1, format="%.2f",
                                                      value=float(ui.recall("opt_rfp", round(rf_default, 2))),
                                                      help="Por defecto, el Bund a 10 años (cartera en euros).")) / 100
        run = o3.button("Optimizar cartera", type="primary", width="stretch", icon=":material/auto_graph:")
        w0 = assets["weight"].values / 100
        cur = {"ret": float(w0 @ mu), "vol": float(np.sqrt(w0 @ cov @ w0))}
        cur["sharpe"] = (cur["ret"] - rf_p) / cur["vol"] if cur["vol"] > 0 else None
        if run:
            with st.spinner("Optimizando…"):
                r = q.optimize(mu, cov, objective, bounds, groups, rf_p)
                front = q.efficient_frontier(mu, cov, bounds, groups, rf_p) if r["ok"] else pd.DataFrame()
                cloud = q.feasible_cloud(mu, cov, bounds, groups, rf_p) if r["ok"] else pd.DataFrame()
                low = _lower_branch(mu, cov, bounds, groups, rf_p, front) if r["ok"] else pd.DataFrame()
                tang = r if objective == "maxsharpe" else q.optimize(mu, cov, "maxsharpe", bounds, groups, rf_p)
            st.session_state.pop("front_idx", None)
            st.session_state["opt_result"] = {"r": r, "front": front, "cloud": cloud, "tangent": tang, "low": low,
                                              "objective": objective, "matrix": mat_choice,
                                              "key": capm_key, "names": names, "assets": assets.copy(), "mu": mu,
                                              "vols": vols, "cov": cov}
        res = st.session_state.get("opt_result")
        if res and res["key"] != capm_key:
            res = None
        if res and not res["r"]["ok"]:
            st.error(res["r"]["message"])
        elif res:
            r = res["r"]
            w = r["weights"]
            st.markdown(f"<p class='mc-sub'>Resultado: <b>{OBJ_LABELS[res['objective']]}</b> · matriz "
                        f"{res['matrix'].lower()} · {len(groups_view)} restricciones de grupo</p>", unsafe_allow_html=True)
            k = st.columns(6)
            kpi(k[0], "Rentabilidad esperada", pct(r["ret"]), f"actual: {pct(cur['ret'])}", r["ret"])
            kpi(k[1], "Volatilidad", pct(r["vol"], signed=False), f"actual: {pct(cur['vol'], signed=False)}")
            kpi(k[2], "Ratio de Sharpe", ui.fmt_num(r["sharpe"]), f"actual: {ui.fmt_num(cur['sharpe'])}", r["sharpe"])
            kpi(k[3], "Mejora de Sharpe", ui.fmt_num((r["sharpe"] or 0) - (cur["sharpe"] or 0)), "óptima − actual",
                (r["sharpe"] or 0) - (cur["sharpe"] or 0))
            wtab = pd.DataFrame({"Activo": names, "Peso actual": w0, "Peso óptimo": w, "Diferencia": w - w0,
                                 "E(ri)": mu, "Volatilidad": vols})
            c1, c2 = st.columns([1.1, 1])
            c1.dataframe(wtab.style.format({"Peso actual": ui.fmt_pct_u, "Peso óptimo": ui.fmt_pct_u, "Diferencia": ui.fmt_pct,
                                            "E(ri)": ui.fmt_pct, "Volatilidad": ui.fmt_pct_u})
                         .map(ui.style_signed, subset=["Diferencia"]), hide_index=True, width="stretch")
            bar = go.Figure()
            bar.add_trace(go.Bar(y=names, x=w0 * 100, orientation="h", name="Actual", marker_color=C["steel"],
                                 hovertemplate="%{y}: %{x:.2f} %<extra>Actual</extra>"))
            bar.add_trace(go.Bar(y=names, x=w * 100, orientation="h", name="Óptima", marker_color=C["navy"],
                                 hovertemplate="%{y}: %{x:.2f} %<extra>Óptima</extra>"))
            ui.plain_layout(bar, height=max(260, 46 * len(names) + 90), barmode="group")
            bar.update_xaxes(title="Peso (%)")
            c2.plotly_chart(bar, width="stretch", config=ui.PLOT_CONFIG)
            _frontier_explorer(res, names, mu, vols, cur, rf_p, capm_key)
        else:
            st.caption("Configura las restricciones, elige el objetivo y pulsa «Optimizar cartera».")

    # ------------------------------------------------------------------ 6
    with ui.card("opt_b6"):
        ui.block("6 · Valor en Riesgo", "VaR = V · Z · σ · √t")
        v1, v2, v3, v4 = st.columns([1, 1, 1.4, 1])
        which_opts = ["Cartera óptima", "Cartera de partida"] if (res and res["r"]["ok"]) else ["Cartera de partida"]
        which = v1.selectbox("Cartera", which_opts, key="opt_var_which")
        V = ui.remember("opt_V", v2.number_input("Valor de la cartera V (€)", min_value=0.0, step=1000.0, format="%.0f",
                                                 value=float(ui.recall("opt_V", 10000.0))))
        h_lab = ui.remember("opt_h", v3.selectbox("Horizonte t", list(HORIZONS),
                                                  index=list(HORIZONS).index(ui.recall("opt_h", "1 día"))))
        days = HORIZONS[h_lab] or ui.remember("opt_days", v4.number_input("Días hábiles", min_value=1, max_value=2520,
                                                                          value=int(ui.recall("opt_days", 10))))
        sigma = res["r"]["vol"] if (which == "Cartera óptima" and res) else cur["vol"]
        vt = q.parametric_var(V, sigma, days)
        sig_h = sigma * np.sqrt(days / 252)
        st.caption(f"σ anual de la {which.lower()} = {pct(sigma, signed=False)}. Para {days} "
                   f"{'día hábil' if days == 1 else 'días hábiles'}: "
                   f"σ·√t = {pct(sigma, signed=False)} × √({days}/252) = {pct(sig_h, signed=False)}. Si la volatilidad ya "
                   "estuviera expresada para el mismo horizonte, √t se eliminaría (t = 1).")
        vv = pd.DataFrame({"Nivel de confianza": [f"{c:.0%}" for c in vt["Nivel de confianza"]],
                           "Z": [ui.num(z, 3) for z in vt["Z"]], "VaR (€)": [eur(x, 2) for x in vt["VaR (€)"]],
                           "VaR (% de V)": [ui.fmt_pct_u(x) for x in vt["VaR (%)"]],
                           "Interpretación": [f"Pérdida que solo se espera superar en el {1 - c:.0%} de los casos."
                                              for c in vt["Nivel de confianza"]]})
        st.dataframe(vv, hide_index=True, width="stretch")
        per = {1: "diaria", 5: "semanal", 21: "mensual", 63: "trimestral", 252: "anual"}.get(days, f"a {days} días")
        lines = [f"<b>VaR {c:.0%} = {eur(x, 0)}</b>: con un {c:.0%} de confianza, la pérdida {per} no superará "
                 f"{eur(x, 0)}. Existe un {1 - c:.0%} de probabilidad de perder más de {eur(x, 0)} en ese horizonte."
                 for c, x in zip(vt["Nivel de confianza"], vt["VaR (€)"])]
        ui.note("<br>".join(lines) + "<br><br>Un VaR más alto al 99 % significa que se contempla una pérdida potencial "
                "mayor para un nivel de confianza superior. <b>El VaR no indica la pérdida máxima posible</b>, ya que las "
                "pérdidas pueden superarlo. Supuestos: rendimientos normales con media cero y volatilidad constante.")

    # ------------------------------------------------------------------ 7
    with ui.card("opt_b7"):
        ui.block("7 · Pantalla principal", "Usar la cartera optimizada")
        if res and res["r"]["ok"]:
            w_pct = q.round_weights(res["r"]["weights"])
            st.caption("Pesos redondeados a dos decimales que suman exactamente 100 %: "
                       + ", ".join(f"{n} {ui.num(p)} %" for n, p in zip(names, w_pct)))
            s1, s2, s3 = st.columns([1.2, 1.6, 1.6])
            also_save = s1.checkbox("Guardar también como cartera", value=False, key="opt_also_save")
            save_name = s2.text_input("Nombre", value=f"{pname[:30]} · óptima" if pname != ui.CURRENT_LABEL else "Óptima",
                                      key="opt_save_name", disabled=not also_save)
            if s3.button("Llevar la cartera a la pantalla principal", type="primary", width="stretch"):
                replace_current_portfolio(res["assets"], w_pct)
                cfg.set_setting("editing_saved", None)
                if also_save:
                    ok_, msg_ = ex.save_portfolio(save_name, cfg.load_portfolio())
                    (st.toast if ok_ else st.warning)(msg_)
                st.cache_data.clear()
                st.session_state["goto_page"] = "Cartera principal"
                st.session_state["auto_checked"] = False
                st.rerun()
            st.caption("La cartera actual de la pantalla principal se sustituye por la optimizada (activos con peso 0 % "
                       "se omiten). Guarda antes la actual en «Mis carteras» si quieres conservarla.")
        else:
            st.caption("Disponible después de ejecutar la optimización.")

    # ------------------------------------------------------------------ Exportar
    with ui.card("opt_xls"):
        ui.section("Descargar los cálculos en Excel", "Todos los datos y cálculos de esta hoja, con fórmulas de Excel "
                   "y, al lado, el valor de la aplicación para comprobarlos.", badge="⤓")
        opt_ok = bool(res and res["r"]["ok"])
        x1, x2 = st.columns([1, 2.2])
        if x1.button("Generar Excel", icon=":material/table_view:", width="stretch", key="opt_xls_make"):
            import excel_export
            with st.spinner("Preparando el Excel…"):
                payload = {
                    "pname": pname, "rd": rd, "assets": assets, "names": names, "freq": freq, "hs": hs, "he": he,
                    "use_ov": use_ov, "capm": edited, "mu": mu, "bench": bench, "erm_mode": erm_mode, "erp": erp,
                    "hist_corr": hist_corr, "corr": corr, "corr_msgs": msgs, "mat_choice": mat_choice, "cov": cov,
                    "bounds": bounds, "groups": groups_view, "rf_p": rf_p, "cur": cur, "res": res if opt_ok else None,
                    "objective_label": OBJ_LABELS[res["objective"]] if opt_ok else "Sin optimizar",
                    "V": V, "days": days}
                st.session_state["opt_xls"] = (capm_key, excel_export.build_workbook(payload))
        xls = st.session_state.get("opt_xls")
        if xls and xls[0] == capm_key:
            x2.download_button("Descargar Excel", data=xls[1], icon=":material/download:", type="primary",
                               file_name=f"creador_carteras_{date.today():%Y%m%d}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="opt_xls_dl")
        else:
            x2.caption("Pulsa «Generar Excel» después de configurar la hoja (y de optimizar, si quieres incluir la "
                       "cartera óptima). Si cambias algo, vuelve a generarlo.")
        st.caption("Hojas: precios y rendimientos, volatilidad, correlaciones, una hoja de beta por activo, CAPM, "
                   "covarianzas, optimización, frontera eficiente y VaR. Las columnas «Diferencia» deben ser 0.")

    _composition_block(res, rd, assets, w0, rf_p, bounds, groups_view, groups, freq)
    _csv_block(assets, bench_name)


def _lower_branch(mu, cov, bounds, groups, rf, front, points: int = 14) -> pd.DataFrame:
    """Tramo inferior de la frontera de mínima varianza (de la cartera de mínima rentabilidad a la de mínima
    volatilidad), con las mismas restricciones. Solo se usa para dibujar el contorno completo."""
    from scipy.optimize import linprog
    if front.empty:
        return pd.DataFrame(columns=["ret", "vol"])
    n = len(mu)
    a_ub, b_ub = [], []
    for g in groups:
        row = np.zeros(n)
        row[list(g["idx"])] = 1
        if g["op"] == "≤":
            a_ub.append(row); b_ub.append(g["limit"])
        else:
            a_ub.append(-row); b_ub.append(-g["limit"])
    lp = linprog(np.asarray(mu), A_ub=np.array(a_ub) if a_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                 A_eq=np.ones((1, n)), b_eq=[1.0], bounds=bounds, method="highs")
    if not lp.success:
        return pd.DataFrame(columns=["ret", "vol"])
    r_min, r_mv = float(lp.x @ mu), float(front["ret"].iat[0])
    if r_mv - r_min < 1e-6:
        return pd.DataFrame(columns=["ret", "vol"])
    rows = [{"ret": r_mv, "vol": float(front["vol"].iat[0])}]
    for t in np.linspace(r_mv, r_min, points)[1:]:
        o = q.optimize(mu, cov, "minvol", bounds, groups, rf, target_return=float(t))
        if o["ok"]:
            rows.append({"ret": o["ret"], "vol": o["vol"]})
    return pd.DataFrame(rows)


FRONT_SCALE = [[0, "#DCE6F2"], [0.5, "#5B8FC7"], [1, "#0B2545"]]
SHOW_OPTS = ["Carteras posibles", "Línea del mercado de capitales", "Activos individuales"]


def _mix_text(names, w, min_w=0.005) -> str:
    """Composición de una cartera para la ventana emergente (de mayor a menor peso)."""
    order = np.argsort(-np.asarray(w))
    return "<br>".join(f"{names[i]}: {w[i] * 100:.1f} %".replace(".", ",") for i in order if w[i] >= min_w)


def _frontier_explorer(res: dict, names: list, mu, vols, cur: dict, rf_p: float, capm_key) -> None:
    """Frontera eficiente interactiva: nube de carteras posibles coloreada por Sharpe, línea del
    mercado de capitales, carteras destacadas y un selector para recorrer la frontera y ver la
    composición de cada punto (también haciendo clic sobre la curva)."""
    front = res["front"]
    r = res["r"]
    if front.empty or "w" not in front.columns:
        st.caption("Vuelve a pulsar «Optimizar cartera» para ver la frontera eficiente.")
        return
    cloud = res.get("cloud", pd.DataFrame())
    tang = res.get("tangent") or {}
    W = np.vstack(front["w"].values)
    n_pts = len(front)

    st.markdown("<hr class='mc-rule'>", unsafe_allow_html=True)
    ui.section("Frontera eficiente", "Pasa el ratón para ver la composición de cada cartera. Haz clic en un punto "
               "de la curva o mueve el selector para recorrerla.")
    show = st.pills("Mostrar", SHOW_OPTS, selection_mode="multi", default=SHOW_OPTS, key="front_show",
                    label_visibility="collapsed") or []

    # Clic en la curva → punto seleccionado (solo si el clic es nuevo).
    ev = st.session_state.get("front_chart")
    pts = (ev or {}).get("selection", {}).get("points", []) if ev else []
    sig = tuple((p_.get("curve_number"), p_.get("point_index")) for p_ in pts)
    if pts and sig != st.session_state.get("front_sig"):
        st.session_state["front_sig"] = sig
        p0 = pts[0]
        if p0.get("curve_number") == st.session_state.get("front_curve_no"):
            st.session_state["front_idx"] = int(p0.get("point_index", 0))
    if st.session_state.get("front_idx") not in range(n_pts):
        st.session_state["front_idx"] = int(np.argmin(np.abs(front["vol"].values - r["vol"])
                                                      + np.abs(front["ret"].values - r["ret"])))

    sel = st.select_slider(
        "Recorrer la frontera (de menor a mayor riesgo)", options=list(range(n_pts)), key="front_idx",
        format_func=lambda i: (f"σ {front['vol'].iat[i] * 100:.1f} % · E(r) {front['ret'].iat[i] * 100:.1f} %"
                               ).replace(".", ","))
    ps = front.iloc[sel]
    w_sel = W[sel]

    # ---------------------------------------------------------------- gráfico principal
    fig = go.Figure()
    curve = 0
    if "Carteras posibles" in show and not cloud.empty:
        fig.add_trace(go.Scattergl(
            x=cloud["vol"] * 100, y=cloud["ret"] * 100, mode="markers", name="Carteras posibles",
            marker=dict(size=5, color=cloud["sharpe"], colorscale=FRONT_SCALE, opacity=0.38, showscale=True,
                        colorbar=dict(title=dict(text="Sharpe", side="right"), thickness=12, len=0.75, x=1.02)),
            hovertemplate="Vol %{x:.2f} % · E(r) %{y:.2f} %<br>Sharpe %{marker.color:.2f}<extra>Cartera posible</extra>"))
        curve += 1
    if "Línea del mercado de capitales" in show and tang.get("ok") and tang["ret"] > rf_p:
        x_max = min(front["vol"].max(), 2 * tang["vol"]) * 1.05
        fig.add_trace(go.Scatter(
            x=[0, x_max * 100], y=[rf_p * 100, (rf_p + tang["sharpe"] * x_max) * 100], mode="lines",
            name="Línea del mercado de capitales", line=dict(color=C["inflation"], width=1.6, dash="dash"),
            hovertemplate="rf + Sharpe máx. × σ<br>Vol %{x:.2f} % · E(r) %{y:.2f} %<extra>CML</extra>"))
        curve += 1
    # Frontera de mínima varianza completa: tramo inferior (ineficiente) discontinuo y, debajo de la frontera
    # eficiente, un halo para destacarla. Son solo capas visuales: no cambian ningún cálculo.
    low = res.get("low", pd.DataFrame())
    if low is not None and not low.empty:
        fig.add_trace(go.Scatter(
            x=low["vol"] * 100, y=low["ret"] * 100, mode="lines", name="Tramo ineficiente (mínima varianza)",
            line=dict(color=C["slate"], width=2, dash="dash", shape="spline", smoothing=0.6),
            hovertemplate="<b>Tramo ineficiente</b><br>Vol %{x:.2f} % · E(r) %{y:.2f} %<br>Misma volatilidad que un "
                          "punto de la frontera, pero menos rentabilidad<extra></extra>"))
        curve += 1
    fig.add_trace(go.Scatter(x=front["vol"] * 100, y=front["ret"] * 100, mode="lines", showlegend=False,
                             line=dict(color="rgba(46,111,186,0.20)", width=14, shape="spline", smoothing=0.6),
                             hoverinfo="skip"))
    curve += 1
    st.session_state["front_curve_no"] = curve
    mix = [_mix_text(names, W[i]) for i in range(n_pts)]
    fig.add_trace(go.Scatter(
        x=front["vol"] * 100, y=front["ret"] * 100, mode="lines+markers", name="Frontera eficiente",
        line=dict(color=C["navy"], width=3, shape="spline", smoothing=0.6),
        marker=dict(size=8, color=front["sharpe"], colorscale=FRONT_SCALE, line=dict(color="white", width=1)),
        customdata=np.column_stack([front["sharpe"].values, mix]),
        hovertemplate="<b>Frontera eficiente</b><br>Vol %{x:.2f} % · E(r) %{y:.2f} %<br>Sharpe %{customdata[0]:.2f}"
                      "<br><br>%{customdata[1]}<extra></extra>"))
    if "Activos individuales" in show:
        fig.add_trace(go.Scatter(x=vols * 100, y=mu * 100, mode="markers+text", text=names, textposition="top center",
                                 name="Activos", marker=dict(color=C["grey"], size=10, symbol="circle-open",
                                                             line=dict(width=2)),
                                 textfont=dict(size=11, color=C["slate"]),
                                 hovertemplate="<b>%{text}</b><br>Vol %{x:.2f} % · E(r) %{y:.2f} %<extra></extra>"))
    lo = front.iloc[0]
    top = front.iloc[-1]
    fig.add_annotation(x=top["vol"] * 100, y=top["ret"] * 100, text="Frontera eficiente", showarrow=True, arrowhead=2,
                       ax=-60, ay=-30, font=dict(size=12, color=C["navy"]), bgcolor="rgba(255,255,255,0.85)")
    if tang.get("ok"):
        fig.add_annotation(x=tang["vol"] * 100, y=tang["ret"] * 100, text="Cartera tangente", showarrow=True,
                           arrowhead=2, ax=-70, ay=-35, font=dict(size=11, color=C["inflation"]),
                           bgcolor="rgba(255,255,255,0.85)")
    marks = [("Mínima volatilidad", lo["vol"], lo["ret"], lo["sharpe"], W[0], "circle", C["steel"], 13)]
    if tang.get("ok"):
        marks.append(("Máximo Sharpe (tangente)", tang["vol"], tang["ret"], tang["sharpe"], tang["weights"],
                      "star", C["inflation"], 17))
    marks.append(("Cartera actual", cur["vol"], cur["ret"], cur["sharpe"], res["assets"]["weight"].values / 100,
                  "diamond", C["negative"], 14))
    marks.append(("Cartera óptima", r["vol"], r["ret"], r["sharpe"], r["weights"], "star", C["positive"], 19))
    for lab, x_, y_, s_, w_, sym, col, size in marks:
        fig.add_trace(go.Scatter(
            x=[x_ * 100], y=[y_ * 100], mode="markers", name=lab,
            marker=dict(symbol=sym, size=size, color=col, line=dict(color="white", width=1.5)),
            customdata=[[s_ if s_ is not None else np.nan, _mix_text(names, w_)]],
            hovertemplate=f"<b>{lab}</b><br>Vol %{{x:.2f}} % · E(r) %{{y:.2f}} %<br>Sharpe %{{customdata[0]:.2f}}"
                          "<br><br>%{customdata[1]}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[ps["vol"] * 100], y=[ps["ret"] * 100], mode="markers", name="Punto seleccionado",
                             marker=dict(size=24, color="rgba(0,0,0,0)", line=dict(color=C["accent"], width=3)),
                             hoverinfo="skip"))
    fig.add_vline(x=ps["vol"] * 100, line=dict(color=C["accent"], width=1, dash="dot"))
    ui.plain_layout(fig, height=560, title="Riesgo y rentabilidad esperada", hovermode="closest", dragmode="zoom")
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.14, x=0), margin=dict(b=110),
                      hoverlabel=dict(align="left"))
    fig.update_xaxes(title="Volatilidad anual (%)", ticksuffix=" %", rangemode="tozero")
    fig.update_yaxes(title="Rentabilidad esperada anual (%)", ticksuffix=" %")

    g1, g2 = st.columns([2.3, 1], gap="large")
    with g1:
        st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG | {"scrollZoom": True}, key="front_chart",
                        on_select="rerun", selection_mode="points")
        st.caption("Rueda del ratón o arrastrar: zoom · doble clic: vista completa · clic en la leyenda: mostrar u "
                   "ocultar series. La nube son carteras que cumplen todas tus restricciones; ninguna queda por "
                   "encima de la frontera.")
    with g2:
        st.markdown("###### Cartera seleccionada")
        cells = [("E(r)", pct(ps["ret"])), ("Volatilidad", pct(ps["vol"], signed=False)),
                 ("Sharpe", ui.fmt_num(ps["sharpe"]))]
        st.markdown("<div style='display:flex;gap:.5rem;margin-bottom:.4rem'>" + "".join(
            f"<div class='mc-kpi' style='flex:1;min-height:0;padding:.55rem .7rem'><div class='mc-kpi-label'>{a}</div>"
            f"<div class='mc-kpi-value' style='font-size:1.15rem'>{b}</div></div>" for a, b in cells) + "</div>",
            unsafe_allow_html=True)
        order = np.argsort(w_sel)
        bar = go.Figure()
        bar.add_trace(go.Bar(y=[names[i] for i in order], x=r["weights"][order] * 100, orientation="h", name="Óptima",
                             marker_color="#DCE6F2", hovertemplate="%{y}: %{x:.2f} %<extra>Óptima</extra>"))
        bar.add_trace(go.Bar(y=[names[i] for i in order], x=w_sel[order] * 100, orientation="h", name="Seleccionada",
                             marker_color=C["accent"], text=[f"{w_sel[i] * 100:.1f} %".replace(".", ",") for i in order],
                             textposition="outside", cliponaxis=False,
                             hovertemplate="%{y}: %{x:.2f} %<extra>Seleccionada</extra>"))
        ui.plain_layout(bar, height=max(280, 44 * len(names) + 110), barmode="overlay")
        bar.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.3, x=0), margin=dict(t=10, b=80, r=30))
        bar.update_traces(selector=dict(name="Seleccionada"), width=0.45)
        bar.update_xaxes(title="Peso (%)", range=[0, min(125, max(w_sel.max(), r["weights"].max()) * 100 + 22)], ticksuffix=" %")
        st.plotly_chart(bar, width="stretch", config=ui.PLOT_CONFIG, key="front_bar")
        if st.button("Usar esta cartera como óptima", width="stretch", icon=":material/check_circle:",
                     help="Sustituye el resultado de la optimización por este punto de la frontera (VaR, "
                          "pantalla principal y Excel lo usarán)."):
            res["r"] = {"ok": True, "weights": w_sel.copy(), "ret": float(ps["ret"]), "vol": float(ps["vol"]),
                        "sharpe": float(ps["sharpe"]), "message": "Punto elegido de la frontera."}
            res["objective"] = "frontier"
            st.session_state["opt_result"] = res
            st.rerun()

    # ---------------------------------------------------------------- composición a lo largo de la frontera
    area = go.Figure()
    for j, nm in enumerate(names):
        area.add_trace(go.Scatter(
            x=front["vol"] * 100, y=W[:, j] * 100, mode="lines", stackgroup="w", name=nm,
            line=dict(width=0.6, color=cfg.ASSET_LINE_COLORS[j % len(cfg.ASSET_LINE_COLORS)]),
            hovertemplate=nm + ": %{y:.1f} %<extra></extra>"))
    area.add_vline(x=ps["vol"] * 100, line=dict(color=C["navy"], width=2))
    area.add_annotation(x=ps["vol"] * 100, y=103, text="Seleccionada", showarrow=False,
                        font=dict(size=11, color=C["navy"]), yanchor="bottom")
    ui.plain_layout(area, height=340, title="Composición de las carteras de la frontera", hovermode="x unified")
    area.update_xaxes(title="Volatilidad anual de la cartera (%)", ticksuffix=" %")
    area.update_yaxes(title="Peso (%)", range=[0, 108], ticksuffix=" %")
    st.plotly_chart(area, width="stretch", config=ui.PLOT_CONFIG, key="front_area")
    st.caption("Cómo cambian los pesos al pasar de la cartera de mínima volatilidad (izquierda) a la de máxima "
               "rentabilidad (derecha).")


# ---------------------------------------------------------------------------
# Conclusiones sobre la composición de la cartera
# ---------------------------------------------------------------------------
TONE = {"pos": ("#E9F3EC", "#1E6B3A"), "neu": ("#EEF1F5", "#4A5868"), "low": ("#FBF4E6", "#86581A"),
        "neg": ("#F8EAEB", "#9B2C35"), "zero": ("#FFFFFF", "#7A8696")}


def _pill(lab: str) -> str:
    bg, fg = TONE[lab]
    return (f"<span style='display:inline-block;padding:.12rem .55rem;border-radius:999px;font-size:.72rem;"
            f"font-weight:600;background:{bg};color:{fg};border:1px solid {fg}33;white-space:nowrap'>"
            f"{cp.LABELS[lab]}</span>")


def _ul(items, color=None) -> str:
    col = f"color:{color};" if color else ""
    return "<ul style='margin:.2rem 0 .2rem 1.1rem;padding:0;font-size:.93rem'>" + "".join(
        f"<li style='{col}margin:.18rem 0;line-height:1.5'>{t}</li>" for t in items) + "</ul>"


def _fp(x, dec=2):
    return "n/d" if x is None or not np.isfinite(x) else f"{x * 100:.{dec}f} %".replace(".", ",")


def _fpp(x, dec=2):
    return "n/d" if x is None or not np.isfinite(x) else f"{x * 100:+.{dec}f}".replace(".", ",") + " p.p."


def _fn(x, dec=3, signed=False):
    if x is None or not np.isfinite(x):
        return "n/d"
    return (f"{x:+.{dec}f}" if signed else f"{x:.{dec}f}").replace(".", ",")


def _composition_block(res, rd, assets, w0, rf_p, bounds, groups_view, groups, freq) -> None:
    with ui.card("opt_conc"):
        ui.section("Conclusiones sobre la composición de la cartera",
                   "Qué aporta cada activo según los datos: diversificación, riesgo, rentabilidad esperada y "
                   "eficiencia. No cambia la optimización: la evalúa.", badge="✓")
        if not (res and res["r"]["ok"]):
            st.caption("Disponible después de ejecutar la optimización.")
            return
        which = st.radio("Cartera analizada", ["Cartera óptima", "Cartera de partida"], horizontal=True,
                         key="conc_which", label_visibility="collapsed")
        w = np.asarray(res["r"]["weights"] if which == "Cartera óptima" else w0, float)
        R = rd.simple[res["assets"]["series_id"]].values
        ck = (res["key"], which, tuple(np.round(w, 8)), round(rf_p, 8), tuple(map(tuple, bounds)),
              tuple(g["label"] for g in groups_view), res["objective"])
        if st.session_state.get("conc_key") != ck:
            with st.spinner("Analizando la composición (remuestreo y escenarios)…"):
                st.session_state["conc_res"] = cp.analyze(
                    res["names"], w, res["mu"], res["cov"], rf_p, R, q.PERIODS[freq], bounds, groups_view, groups,
                    res["objective"], q.optimize)
            st.session_state["conc_key"] = ck
        an = st.session_state["conc_res"]
        full, A, txt = an["full"], an["assets"], an["text"]
        n_inc = int((A["Peso"] > cp.MIN_W).sum())

        t1, t2, t3, t4, t5 = st.tabs(["Conclusiones", "Contribución por activo", "Escenarios de exclusión",
                                      "Redundancias", "Robustez y criterios"])
        # ------------------------------------------------------------ conclusiones
        with t1:
            k = st.columns(4)
            kpi(k[0], "Ratio de diversificación", ui.num(full["dr"]) if full["dr"] else "n/d",
                "Σ wᵢσᵢ / σ cartera (1 = sin diversificación)")
            kpi(k[1], "Fuentes de riesgo independientes", f"{ui.num(full['n_sources'], 1)} de {n_inc}",
                "número efectivo según la matriz de correlaciones")
            kpi(k[2], "Nº efectivo de activos", ui.num(full["n_eff_w"], 1), "por peso: 1 / Σ wᵢ²")
            ci = full["sharpe_ci"]
            kpi(k[3], "Ratio de Sharpe", ui.num(full["sharpe"]),
                f"IC 90 %: {ui.num(ci[0])} – {ui.num(ci[1])}" if np.isfinite(ci[0]) else "")
            st.markdown("###### A · Valoración general")
            st.markdown(_ul(txt["general"]), unsafe_allow_html=True)
            st.markdown("###### B · Análisis de los activos")
            cols = st.columns(2, gap="medium")
            for j, a in enumerate(txt["assets"]):
                row = A[A["Activo"] == a["Activo"]].iloc[0]
                metr = (f"Peso {_fp(row['Peso'], 1)} · E(r) {_fp(row['E(r)'])} · σ {_fp(row['Volatilidad'], 1)} · "
                        f"{_fp(row['Contrib. riesgo %'], 1)} del riesgo") if row["Peso"] > cp.MIN_W else \
                       f"E(r) {_fp(row['E(r)'])} · σ {_fp(row['Volatilidad'], 1)}"
                cols[j % 2].markdown(
                    f"<div style='border:1px solid {C['line']};border-radius:12px;padding:.75rem .9rem;margin-bottom:.7rem;"
                    f"background:#FFFFFF'><div style='display:flex;justify-content:space-between;align-items:center;"
                    f"gap:.5rem'><b style='color:{C['navy']}'>{a['Activo']}</b>{_pill(a['Valoración'])}</div>"
                    f"<div class='mc-small' style='margin:.2rem 0 .1rem 0'>{metr}</div>"
                    f"<div style='font-size:.88rem'>{_ul(a['Motivos'])}</div></div>", unsafe_allow_html=True)
            if txt["pairs"]:
                st.markdown("**Parejas muy correlacionadas (ρ ≥ " + ui.num(cp.HIGH_CORR) + ")**")
                st.markdown(_ul(txt["pairs"]), unsafe_allow_html=True)
            st.markdown("###### C · Recomendación basada en los datos")
            ui.note("<br>".join("• " + t for t in txt["rec"]))
            st.markdown(_ul(txt["warn"], C["slate"]), unsafe_allow_html=True)
            st.caption("Valoraciones: «positiva» = mejora de forma robusta el Sharpe o reduce el riesgo sin empeorar "
                       "el Sharpe; «reducida» = quitarlo apenas cambia rentabilidad, riesgo ni Sharpe, o duplica a "
                       "otro activo; «desfavorable» = sin él el Sharpe sube y el remuestreo lo confirma; «neutra» = "
                       "efectos mixtos o no concluyentes. Son indicaciones estadísticas, no certezas.")

        # ------------------------------------------------------------ contribuciones
        with t2:
            view = A.copy()
            tab = pd.DataFrame({
                "Activo": view["Activo"], "Peso": view["Peso"], "E(r)": view["E(r)"],
                "Contrib. a E(r)": view["Contrib. E(r)"], "% de E(r)": view["Contrib. E(r) %"],
                "E(r) − resto": view["E(r) − resto"], "Volatilidad": view["Volatilidad"],
                "Cov. con cartera": view["Cov. con cartera"], "Cov. con resto": view["Cov. con resto"],
                "ρ con resto": view["ρ con resto"], "ρ media ponderada": view["ρ media ponderada"],
                "ρ máxima (con)": [f"{_fn(r_, 2)} ({c_})" for r_, c_ in zip(view["ρ máxima"], view["con"])],
                "β con cartera": view["β con cartera"], "Contrib. marginal al riesgo": view["Contrib. marginal riesgo"],
                "Contrib. al riesgo": view["Contrib. riesgo"], "% del riesgo": view["Contrib. riesgo %"],
                "E(r) − exigida": view["Exceso s/ exigido"],
                "Valoración": view["Valoración"].map(cp.LABELS)})
            pc = ["Peso", "E(r)", "Contrib. a E(r)", "% de E(r)", "Volatilidad", "Contrib. marginal al riesgo",
                  "Contrib. al riesgo", "% del riesgo"]
            st.dataframe(tab.style.format(na_rep="—", formatter={c: ui.fmt_pct_u for c in pc}
                                          | {"E(r) − resto": _fpp, "E(r) − exigida": _fpp,
                                             "Cov. con cartera": lambda x: _fn(x, 4), "Cov. con resto": lambda x: _fn(x, 4),
                                             "ρ con resto": lambda x: _fn(x, 2), "ρ media ponderada": lambda x: _fn(x, 2),
                                             "β con cartera": lambda x: _fn(x, 2)}),
                         hide_index=True, width="stretch")
            st.caption("Contrib. marginal al riesgo = (Σw)ᵢ / σp; contribución al riesgo = wᵢ · (Σw)ᵢ / σp (suman σp); "
                       "% del riesgo = contribución / σp. «E(r) − exigida» = (E(rᵢ) − rf) − βᵢ,p · (E(Rp) − rf): si es "
                       "positiva, aumentar un poco su peso mejoraría el Sharpe; si es negativa, reducirlo.")
            inc = A[A["Peso"] > cp.MIN_W]
            fig = go.Figure()
            for col, lab, colr in (("Peso", "Peso", C["steel"]), ("Contrib. riesgo %", "% del riesgo", C["navy"]),
                                   ("Contrib. E(r) %", "% de la E(r)", C["inflation"])):
                fig.add_trace(go.Bar(x=inc["Activo"], y=inc[col] * 100, name=lab, marker_color=colr,
                                     hovertemplate="%{x}: %{y:.1f} %<extra>" + lab + "</extra>"))
            ui.plain_layout(fig, height=360, title="Peso frente a aportación al riesgo y a la rentabilidad",
                            barmode="group")
            fig.update_yaxes(title="%", ticksuffix=" %")
            st.plotly_chart(fig, width="stretch", config=ui.PLOT_CONFIG, key="conc_bar")
            st.caption("Si la barra de riesgo supera mucho a la de peso, el activo concentra riesgo; si la de "
                       "rentabilidad supera a la de riesgo, aporta más rentabilidad que riesgo.")

        # ------------------------------------------------------------ escenarios
        with t3:
            st.markdown("###### Excluyendo cada activo (sin reoptimizar)")
            sc = an["scenarios"]
            st.dataframe(sc.style.format(na_rep="—", formatter={"E(r)": ui.fmt_pct_u, "Volatilidad": ui.fmt_pct_u, "Sharpe": lambda x: _fn(x),
                                          "Sortino": lambda x: _fn(x), "E(r)/σ": lambda x: _fn(x),
                                          "Ratio de diversificación": lambda x: _fn(x, 2),
                                          "ρ media ponderada": lambda x: _fn(x, 2),
                                          "ΔSharpe": lambda x: _fn(x, 3, True)})
                         .map(ui.style_signed, subset=["ΔSharpe"]), hide_index=True, width="stretch")
            st.caption("Se quita el activo y su peso se reparte entre los demás en proporción a sus pesos (las "
                       "ponderaciones relativas se mantienen). Mismas E(r), covarianzas, periodo y rf que la "
                       "optimización. ΔSharpe = escenario − completa (positivo: la cartera mejora sin el activo). "
                       "Sortino = (E(r) − rf) / desviación a la baja de los rendimientos históricos de la cartera.")
            ro = an["reopt"]
            if not ro.empty:
                st.markdown("###### Segunda comparación: reoptimizando sin cada activo")
                cp_obj = ro.attrs.get("objective", "maxsharpe")
                view = ro.drop(columns=["i"]).rename(columns={"ΔSharpe vs óptima completa": "Pérdida de Sharpe"})
                st.dataframe(view.style.format(na_rep="—", formatter={"E(r)": ui.fmt_pct_u, "Volatilidad": ui.fmt_pct_u,
                                                "Sharpe": lambda x: _fn(x), "Pérdida de Sharpe": lambda x: _fn(x, 3, True),
                                                "Factible": lambda b: "Sí" if b else "No"}),
                             hide_index=True, width="stretch")
                st.caption(f"Se elimina el activo y se vuelve a optimizar el resto con el mismo objetivo "
                           f"({OBJ_LABELS.get(cp_obj, cp_obj)}) y las mismas restricciones (los grupos pierden ese "
                           f"activo). Pérdida de Sharpe = Sharpe óptimo con todos los activos "
                           f"({_fn(ro.attrs.get('base_sharpe'))}) − Sharpe óptimo sin él. Negativa: sin el activo se "
                           "puede conseguir una cartera mejor (suele deberse a un peso mínimo obligatorio).")

        # ------------------------------------------------------------ redundancias
        with t4:
            P = an["pairs"]
            if P.empty:
                st.caption(f"No hay parejas con correlación ≥ {ui.num(cp.MOD_CORR)} entre los activos con peso.")
            else:
                pv = pd.DataFrame({"Activo A": P["Activo A"], "Activo B": P["Activo B"], "ρ": P["ρ"],
                                   "E(r) A": P["E(r) A"], "E(r) B": P["E(r) B"], "σ A": P["σ A"], "σ B": P["σ B"],
                                   "Peso A": P["Peso A"], "Peso B": P["Peso B"]})
                if "ΔSharpe A→B" in P:
                    pv["Coste de pasar A a B (Sharpe)"] = P["ΔSharpe A→B"]
                    pv["Coste de pasar B a A (Sharpe)"] = P["ΔSharpe B→A"]
                st.dataframe(pv.style.format(na_rep="—", formatter={"ρ": lambda x: _fn(x, 2), "E(r) A": ui.fmt_pct_u, "E(r) B": ui.fmt_pct_u,
                                              "σ A": ui.fmt_pct_u, "σ B": ui.fmt_pct_u, "Peso A": ui.fmt_pct_u,
                                              "Peso B": ui.fmt_pct_u,
                                              "Coste de pasar A a B (Sharpe)": lambda x: _fn(x, 3, True),
                                              "Coste de pasar B a A (Sharpe)": lambda x: _fn(x, 3, True)}),
                             hide_index=True, width="stretch")
                st.caption(f"Parejas con ρ ≥ {ui.num(cp.MOD_CORR)}. «Coste de pasar A a B» = Sharpe actual − Sharpe si "
                           "A se elimina y su peso se suma a B. Cerca de 0: mantener ambos apenas aporta "
                           f"(posible redundancia si ρ ≥ {ui.num(cp.HIGH_CORR)}). Negativo: B cubre la misma exposición "
                           "con mejor relación rentabilidad-riesgo. Una correlación alta no implica por sí sola que "
                           "sobre un activo.")
                for t_ in txt["pairs"]:
                    st.markdown(f"- {t_}")
            st.markdown(f"<p class='mc-small'>Fuentes de riesgo independientes: {ui.num(full['n_sources'], 1)} de "
                        f"{n_inc} activos con peso; el primer factor común explica el {_fp(full['first_factor'], 0)} "
                        "de la variación conjunta. Cuanto más cerca del número de activos, más diversificación real "
                        "aporta cada uno.</p>", unsafe_allow_html=True)

        # ------------------------------------------------------------ robustez
        with t5:
            ex_ = A[A["Peso"] > cp.MIN_W]
            rob = pd.DataFrame({"Activo": ex_["Activo"], "ΔSharpe al incluirlo": ex_["ΔSharpe"],
                                "IC 90 % inf.": ex_["ΔSharpe IC90 inf"], "IC 90 % sup.": ex_["ΔSharpe IC90 sup"],
                                "P(mejora el Sharpe)": ex_["P(ΔSharpe>0)"],
                                "Δσ al incluirlo": ex_["Δσ"], "Δσ IC 90 % inf.": ex_["Δσ IC90 inf"],
                                "Δσ IC 90 % sup.": ex_["Δσ IC90 sup"],
                                "ΔSharpe si E(r) −1 p.p.": ex_["ΔSharpe −1 p.p."],
                                "ΔSharpe si E(r) +1 p.p.": ex_["ΔSharpe +1 p.p."]})
            st.markdown("###### Intervalos de confianza y sensibilidad")
            st.dataframe(rob.style.format(na_rep="—", formatter={c: (lambda x: _fn(x, 3, True)) for c in rob.columns
                                           if c.startswith("ΔSharpe") or c.startswith("IC")}
                                          | {c: _fpp for c in rob.columns if c.startswith("Δσ")}
                                          | {"P(mejora el Sharpe)": ui.fmt_pct_u}),
                         hide_index=True, width="stretch")
            st.caption(f"Remuestreo por bloques de {cp.BLOCK} periodos ({an['n_boot']} repeticiones) de los "
                       f"{an['T']} rendimientos históricos: se re-estiman volatilidades y correlaciones y se trasladan "
                       "a la matriz usada en la optimización; las E(r) se mantienen. Si el intervalo incluye 0, la "
                       "diferencia no es concluyente. La sensibilidad muestra el efecto de inclusión si la E(r) del "
                       "activo fuera 1 p.p. menor o mayor.")
            stab = an["stability"]
            if not stab.empty:
                st.markdown("###### Estabilidad entre las dos mitades del periodo")
                st.dataframe(stab.drop(columns=["i"]).style.format(na_rep="—", formatter=
                    {"ρ con resto (1.ª mitad)": lambda x: _fn(x, 2), "ρ con resto (2.ª mitad)": lambda x: _fn(x, 2),
                     "Cambio": lambda x: _fn(x, 2, True), "σ 1.ª/2.ª mitad": lambda x: _fn(x, 2)}),
                    hide_index=True, width="stretch")
                st.caption(f"Un cambio de correlación de {ui.num(cp.STAB_CORR)} o más indica que el papel "
                           "diversificador del activo depende del periodo elegido. σ 1.ª/2.ª mitad: cociente entre "
                           "la volatilidad de la segunda y la primera mitad.")
            with st.expander("Criterios utilizados"):
                st.markdown(
                    f"- Un activo «está» en la cartera si pesa más de {_fp(cp.MIN_W, 1)}.\n"
                    f"- Diferencia de Sharpe relevante: ≥ {ui.num(cp.SHARPE_EPS)} y con el IC 90 % sin incluir el 0.\n"
                    f"- Efecto relevante en volatilidad: ≥ {_fp(cp.VOL_EPS)} (0,25 p.p.); en E(r): ≥ {_fp(cp.RET_EPS)}.\n"
                    f"- Diversifica: correlación con el resto < {ui.num(cp.LOW_CORR_REST)} y reduce la volatilidad o "
                    "sube el ratio de diversificación.\n"
                    f"- Concentra riesgo: % del riesgo ≥ {ui.num(cp.RISK_CONC, 1)} × su peso y ≥ 25 %.\n"
                    f"- Concentración de pesos: algún activo ≥ {_fp(cp.MAX_W_CONC, 0)} o que aporte ≥ 50 % del riesgo.\n"
                    f"- Posible redundancia: ρ ≥ {ui.num(cp.HIGH_CORR)} y pasar el peso de uno al otro cambia el Sharpe "
                    f"menos de {ui.num(cp.SHARPE_EPS)} (o lo mejora).\n"
                    "- Fuentes de riesgo independientes: exp(entropía de los autovalores normalizados de la matriz de "
                    "correlaciones de los activos con peso).\n"
                    "- Ningún activo se elimina automáticamente: las valoraciones ayudan a decidir, no sustituyen el "
                    "criterio del inversor.")


def _saved_bench_name() -> str | None:
    if cfg.get_setting("beta_bench_id") == q.OTHER_BENCH_ID:
        return (cfg.get_setting("beta_bench_name", "") or "").strip() or None
    return None


def _csv_block(assets: pd.DataFrame, bench_name: str | None = None) -> None:
    with ui.card("opt_csv"):
        ui.block("8 · Datos históricos", "Adjuntar CSV de los activos y del benchmark")
        ui.csv_manager(assets, "opt_csv", bench_name)