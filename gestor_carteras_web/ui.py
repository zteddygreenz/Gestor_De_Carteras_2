# ============================================================
# CELDA 6A · Componentes de interfaz compartidos
# ============================================================
"""
ui.py — Componentes de interfaz y estilo visual compartidos por las tres hojas de «Mi Cartera».

Diseño: fondo gris muy claro, contenido en tarjetas blancas, tipografía Inter, azul marino
como color principal, verde/rojo solo para rentabilidades. Pensado para leerse con facilidad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import analytics as an
import config as cfg
import data_sources as ds
import extras as ex
import quant as q

# Paleta (se actualiza en el propio config para que todos los módulos la compartan).
cfg.COLORS.update({
    "navy": "#0B2545", "blue": "#1D4E89", "steel": "#7FA3C8", "slate": "#5B6B7F", "grey": "#98A2B3",
    "light": "#F5F7FB", "line": "#E4E9F0", "text": "#1F2933", "positive": "#15803D", "negative": "#C2414B",
    "inflation": "#B7832F", "page": "#F3F5F9", "card": "#FFFFFF", "accent": "#2E6FBA", "soft": "#EEF3FA",
})
cfg.ASSET_LINE_COLORS[:] = ["#0B2545", "#2E6FBA", "#7FA3C8", "#B7832F", "#5B6B7F",
                            "#3A9D8F", "#8E6C8A", "#C2414B", "#A3B8CC", "#4F6D7A"]
C = cfg.COLORS
CURRENT_LABEL = "Cartera actual (pantalla principal)"

# Divisa de los datos de un CSV. «Puntos de índice» = la serie no tiene divisa: no se convierte.
POINTS = "Puntos de índice"
CCY_OPTIONS = [POINTS, "EUR", "USD", "GBP", "CHF", "JPY", "CAD", "AUD", "SEK", "NOK", "DKK", "HKD"]
POINTS_CODE = "PTS"
FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"

# Plantilla común para todos los gráficos Plotly.
pio.templates["micartera"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=12, color=C["text"]),
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    colorway=cfg.ASSET_LINE_COLORS,
    xaxis=dict(gridcolor="#EEF2F6", linecolor=C["line"], zeroline=False, ticks="outside", tickcolor=C["line"],
               tickfont=dict(color=C["slate"]), title=dict(font=dict(color=C["slate"], size=12))),
    yaxis=dict(gridcolor="#EEF2F6", linecolor=C["line"], zeroline=False,
               tickfont=dict(color=C["slate"]), title=dict(font=dict(color=C["slate"], size=12))),
    hoverlabel=dict(bgcolor="white", bordercolor=C["line"], font=dict(family=FONT, size=12, color=C["text"])),
    legend=dict(font=dict(size=12, color=C["text"]), bgcolor="rgba(0,0,0,0)"),
    title=dict(font=dict(size=14, color=C["navy"], family=FONT), x=0, xanchor="left"),
    separators=",.",
))
PLOT_TEMPLATE = "plotly_white+micartera"
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

LOGO_SVG = ("<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' "
            "stroke-linecap='round' stroke-linejoin='round'><polyline points='3 17 9 11 13 15 21 7'/>"
            "<polyline points='15 7 21 7 21 13'/></svg>")


# ---------------------------------------------------------------------------
# Estilo
# ---------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select {{ font-family: {FONT}; }}
.stApp {{ background: {C['page']}; color: {C['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container, [data-testid="stMainBlockContainer"] {{ padding: 2.6rem 2.5rem 4rem 2.5rem !important; max-width: 1400px; }}
h1, h2, h3, h4, h5, h6 {{ color: {C['navy']}; letter-spacing: -0.01em; font-family: {FONT}; }}
h5 {{ font-size: 1.02rem !important; font-weight: 600 !important; margin-top: .4rem; }}
h6 {{ font-size: .92rem !important; font-weight: 600 !important; color: {C['slate']} !important; }}
p, li {{ line-height: 1.55; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {C['slate']} !important; }}

/* Barra lateral */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {C['line']}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.5rem; }}
.mc-side-brand {{ display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1.2rem 0; }}
.mc-side-label {{ font-size: .7rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
                 color: {C['grey']}; margin: 1.4rem 0 .5rem 0; padding-top: 1rem; border-top: 1px solid {C['line']}; }}
.mc-side-stat {{ background: {C['light']}; border: 1px solid {C['line']}; border-radius: 10px; padding: .7rem .85rem;
                margin: .6rem 0 .4rem 0; }}
.mc-side-stat b {{ color: {C['navy']}; font-size: .98rem; }}

/* Cabecera */
.mc-logo {{ width: 40px; height: 40px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
           background: linear-gradient(135deg, {C['navy']} 0%, {C['accent']} 100%);
           box-shadow: 0 4px 12px rgba(11,37,69,.25); flex-shrink: 0; }}
.mc-brand-wrap {{ display: flex; align-items: center; gap: .85rem; }}
.mc-brand {{ font-size: 1.45rem; font-weight: 700; color: {C['navy']}; margin: 0; line-height: 1.15; }}
.mc-tagline {{ color: {C['slate']}; font-size: .86rem; margin: 0; }}
.mc-sub {{ color: {C['slate']}; font-size: .92rem; margin: .1rem 0 .6rem 0; line-height: 1.5; }}
.mc-page-title {{ font-size: 1.6rem; font-weight: 700; color: {C['navy']}; margin: .4rem 0 .15rem 0; letter-spacing: -0.015em; }}
.mc-page-text {{ color: {C['slate']}; font-size: .97rem; margin: 0 0 1.1rem 0; max-width: 60rem; }}

/* Tarjetas */
[class*="st-key-card_"] {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 16px;
    padding: 1.35rem 1.5rem 1.2rem 1.5rem; box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 6px 20px rgba(16,24,40,.04);
    margin-bottom: .35rem; }}
[class*="st-key-card_"] [class*="st-key-card_"] {{ box-shadow: none; background: {C['light']}; }}
[class*="st-key-hdr"] {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 16px;
    padding: .9rem 1.2rem; box-shadow: 0 1px 2px rgba(16,24,40,.04); margin-bottom: .6rem; }}

/* Títulos de sección */
.mc-sec {{ display: flex; align-items: flex-start; gap: .8rem; margin: 0 0 .9rem 0; }}
.mc-badge {{ width: 30px; height: 30px; border-radius: 9px; background: {C['soft']}; color: {C['blue']};
            font-weight: 700; font-size: .9rem; display: flex; align-items: center; justify-content: center;
            flex-shrink: 0; margin-top: .1rem; }}
.mc-eyebrow {{ font-size: .7rem; font-weight: 600; letter-spacing: .11em; text-transform: uppercase;
              color: {C['accent']}; margin: 0; }}
.mc-sec-title {{ font-size: 1.18rem; font-weight: 650; color: {C['navy']}; margin: 0; line-height: 1.3; }}
.mc-sec-sub {{ color: {C['slate']}; font-size: .88rem; margin: .15rem 0 0 0; }}

/* Indicadores */
.mc-kpi {{ background: {C['light']}; border: 1px solid {C['line']}; border-radius: 12px; padding: .8rem 1rem .75rem 1rem;
          margin-bottom: .6rem; min-height: 92px; }}
.mc-kpi-label {{ color: {C['slate']}; font-size: .72rem; font-weight: 600; text-transform: uppercase; letter-spacing: .07em; }}
.mc-kpi-value {{ color: {C['navy']}; font-size: 1.5rem; font-weight: 650; line-height: 1.3; margin-top: .15rem;
                font-variant-numeric: tabular-nums; }}
.mc-kpi-note {{ color: {C['grey']}; font-size: .78rem; margin-top: .1rem; }}
.mc-kpi.mc-pos-b {{ border-left: 3px solid {C['positive']}; }} .mc-kpi.mc-neg-b {{ border-left: 3px solid {C['negative']}; }}
.mc-kpi-lg {{ background: linear-gradient(135deg, {C['navy']} 0%, {C['blue']} 100%); border: none; color: white;
             min-height: 0; padding: 1.1rem 1.3rem; }}
.mc-kpi-lg .mc-kpi-label {{ color: rgba(255,255,255,.75); }}
.mc-kpi-lg .mc-kpi-value {{ color: #FFFFFF; font-size: 2.1rem; }}
.mc-kpi-lg .mc-kpi-note {{ color: rgba(255,255,255,.75); }}
.mc-pos {{ color: {C['positive']} !important; }} .mc-neg {{ color: {C['negative']} !important; }}

/* Notas y avisos */
.mc-note {{ border-left: 3px solid {C['accent']}; padding: .75rem 1rem; background: {C['soft']}; border-radius: 0 10px 10px 0;
           color: {C['text']}; font-size: .92rem; margin: .5rem 0 .9rem 0; line-height: 1.6; }}
.mc-rule {{ border: none; border-top: 1px solid {C['line']}; margin: 1rem 0 1.1rem 0; }}
.mc-small {{ color: {C['slate']}; font-size: .84rem; }}
div[data-testid="stAlert"] {{ border-radius: 10px; }}
div[data-testid="stExpander"] details {{ border-radius: 10px; border-color: {C['line']}; background: #FFFFFF; }}
div[data-testid="stExpander"] summary {{ font-weight: 500; color: {C['navy']}; }}

/* Tablas, pestañas y botones */
div[data-testid="stDataFrame"], div[data-testid="stTable"] {{ border-radius: 10px; overflow: hidden; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {C['line']}; }}
.stTabs [data-baseweb="tab"] {{ padding: .55rem 0; color: {C['slate']}; font-weight: 500; }}
.stTabs [aria-selected="true"] {{ color: {C['navy']}; font-weight: 600; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 9px; font-weight: 500; }}
.stButton > button[kind="primary"] {{ background: {C['navy']}; border-color: {C['navy']}; }}
.stButton > button[kind="primary"]:hover {{ background: {C['blue']}; border-color: {C['blue']}; }}
div[data-testid="stPlotlyChart"] {{ border-radius: 10px; }}

@media (max-width: 900px) {{
  .block-container, [data-testid="stMainBlockContainer"] {{ padding: 3.2rem .7rem 2rem .7rem !important; }}
  [class*="st-key-card_"] {{ padding: 1rem .9rem; border-radius: 12px; }}
  .mc-kpi-value {{ font-size: 1.25rem; }} .mc-kpi-lg .mc-kpi-value {{ font-size: 1.7rem; }}
  .mc-page-title {{ font-size: 1.3rem; }}
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Estructura de página
# ---------------------------------------------------------------------------
def card(name: str):
    """Tarjeta blanca que agrupa una sección. Uso: with ui.card("nombre"): ..."""
    return st.container(key=f"card_{name}")


def brand(tagline: str = "Análisis de cartera en euros") -> str:
    return (f"<div class='mc-brand-wrap'><div class='mc-logo'>{LOGO_SVG}</div><div>"
            f"<div class='mc-brand'>{cfg.APP_NAME}</div><div class='mc-tagline'>{tagline}</div></div></div>")


def page_intro(title: str, text: str) -> None:
    st.markdown(f"<div class='mc-page-title'>{title}</div><div class='mc-page-text'>{text}</div>", unsafe_allow_html=True)


def section(title: str, subtitle: str = "", badge: str = "") -> None:
    b = f"<div class='mc-badge'>{badge}</div>" if badge else ""
    s = f"<div class='mc-sec-sub'>{subtitle}</div>" if subtitle else ""
    st.markdown(f"<div class='mc-sec'>{b}<div><div class='mc-sec-title'>{title}</div>{s}</div></div>",
                unsafe_allow_html=True)


def side_label(text: str) -> None:
    st.markdown(f"<div class='mc-side-label'>{text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Divisa de los CSV (incluidos los puntos de índice)
# ---------------------------------------------------------------------------
def store_ccy(label: str) -> str:
    """Divisa con la que se guarda la serie. Los puntos de índice se guardan como EUR, de modo que
    nunca se aplica un tipo de cambio (se usan tal cual)."""
    return "EUR" if (not label or label == POINTS) else str(label).strip().upper()


def mark_points(series_id: str) -> None:
    """Marca una serie como «puntos de índice» (sin divisa ni conversión)."""
    meta = cfg.get_meta(series_id) or {}
    msg = meta.get("message") or ""
    if "puntos de índice" not in msg:
        msg = (msg + " Serie en puntos de índice: se usa tal cual, sin conversión de divisa.").strip()
    cfg.upsert_meta(series_id, raw_currency=POINTS_CODE, message=msg)
    cfg.persist_to_storage()


def is_points(series_id: str) -> bool:
    return (cfg.get_meta(series_id) or {}).get("raw_currency") == POINTS_CODE


def ccy_label(series_id: str, fallback: str | None = None) -> str:
    """Texto de la divisa para las tablas: «Puntos de índice» o el código ISO."""
    if is_points(series_id) or is_points(q.override_sid(series_id)):
        return POINTS
    return (cfg.get_meta(series_id) or {}).get("currency") or fallback or "—"


# ---------------------------------------------------------------------------
# Formatos
# ---------------------------------------------------------------------------
def _bad(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x))


def pct(x, signed=True, dec=2) -> str:
    if _bad(x):
        return "n/d"
    s = f"{x * 100:+.{dec}f} %" if signed else f"{x * 100:.{dec}f} %"
    return s.replace(".", ",")


def num(x, dec=2) -> str:
    if _bad(x):
        return "n/d"
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def eur(x, dec=0) -> str:
    return "n/d" if _bad(x) else num(x, dec) + " €"


def fmt_pct(x):
    return "n/d" if _bad(x) else pct(x)


def fmt_pct_u(x):
    return "n/d" if _bad(x) else pct(x, signed=False)


def fmt_num(x):
    return "n/d" if _bad(x) else num(x)


def style_signed(val):
    if _bad(val):
        return f"color: {C['grey']}"
    return f"color: {C['positive']}" if val > 0 else (f"color: {C['negative']}" if val < 0 else "")


def kpi(col, label, value, note="", sign_of=None, big=False):
    """Indicador en tarjeta. sign_of colorea el valor (verde/rojo) y marca el borde izquierdo."""
    cls, box = "", ""
    if sign_of is not None and not _bad(sign_of):
        cls = "mc-pos" if sign_of > 0 else ("mc-neg" if sign_of < 0 else "")
        box = "mc-pos-b" if sign_of > 0 else ("mc-neg-b" if sign_of < 0 else "")
    if big:
        cls, box = "", "mc-kpi-lg"
    col.markdown(f"<div class='mc-kpi {box}'><div class='mc-kpi-label'>{label}</div>"
                 f"<div class='mc-kpi-value {cls}'>{value}</div>"
                 f"<div class='mc-kpi-note'>{note or '&nbsp;'}</div></div>", unsafe_allow_html=True)


def block(step: str, title: str, subtitle: str = "") -> None:
    """Cabecera numerada de un bloque: step como «1 · Configuración»."""
    num, _, eyebrow = step.partition(" · ")
    if not eyebrow:
        num, eyebrow = "i", step
    s = f"<div class='mc-sec-sub'>{subtitle}</div>" if subtitle else ""
    st.markdown(f"<div class='mc-sec'><div class='mc-badge'>{num}</div><div><div class='mc-eyebrow'>{eyebrow}</div>"
                f"<div class='mc-sec-title'>{title}</div>{s}</div></div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f"<div class='mc-note'>{text}</div>", unsafe_allow_html=True)


def show_messages(warnings: list[str], errors: list[str] | None = None, title="Avisos sobre los datos"):
    for e in errors or []:
        st.error(e)
    uniq = list(dict.fromkeys(w for w in warnings if w))
    if uniq:
        with st.expander(f"{title} ({len(uniq)})", expanded=False):
            for w in uniq:
                st.markdown(f"- {w}")


RANGE_BUTTONS = [dict(count=1, label="1M", step="month", stepmode="backward"),
                 dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="YTD", step="year", stepmode="todate"),
                 dict(count=1, label="1A", step="year", stepmode="backward"),
                 dict(count=3, label="3A", step="year", stepmode="backward"),
                 dict(count=5, label="5A", step="year", stepmode="backward"),
                 dict(label="Todo", step="all")]


def base_layout(fig: go.Figure, ytitle: str, height=500):
    fig.update_layout(
        template=PLOT_TEMPLATE, height=height, hovermode="x unified",
        margin=dict(l=10, r=10, t=44, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(rangeselector=dict(buttons=RANGE_BUTTONS, bgcolor=C["light"], activecolor=C["soft"],
                                      bordercolor=C["line"], borderwidth=1, font=dict(size=11, color=C["navy"]), y=1.13),
                   rangeslider=dict(visible=True, thickness=0.05, bgcolor=C["light"], bordercolor=C["line"]),
                   type="date", showgrid=False),
        yaxis=dict(title=ytitle, side="right"),
    )
    return fig


def plain_layout(fig: go.Figure, height=380, title: str | None = None, **kw):
    # Con título, la leyenda va debajo del gráfico para que no se solapen.
    legend = (dict(orientation="h", yanchor="top", y=-0.22, x=0) if title
              else dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(template=PLOT_TEMPLATE, height=height,
                      margin=dict(l=10, r=10, t=50 if title else 20, b=70 if title else 10),
                      title=dict(text=title) if title else None, legend=legend, **kw)
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# Estado persistente entre hojas
# ---------------------------------------------------------------------------
def remember(key: str, value):
    """Guarda un valor de configuración en la sesión (sobrevive al cambio de hoja)."""
    st.session_state[f"keep_{key}"] = value
    return value


def recall(key: str, default):
    return st.session_state.get(f"keep_{key}", default)


# ---------------------------------------------------------------------------
# Selección de cartera
# ---------------------------------------------------------------------------
def portfolio_selector(label: str, key: str) -> tuple[str, pd.DataFrame]:
    """Elige la cartera actual o una guardada. Devuelve (nombre, activos con sus pesos)."""
    saved = ex.list_saved()["name"].tolist()
    options = [CURRENT_LABEL] + saved
    prev = recall(key, CURRENT_LABEL)
    choice = st.selectbox(label, options, index=options.index(prev) if prev in options else 0)
    remember(key, choice)
    assets = cfg.load_portfolio() if choice == CURRENT_LABEL else ex.get_saved(choice)
    if not assets.empty:
        assets = assets.copy()
        assets["weight"] = assets["weight"].astype(float)
    return choice, assets


# ---------------------------------------------------------------------------
# Cálculos cacheados
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_returns(records: tuple, start: str, end: str, fx: str, freq: str, use_override: bool, version: int):
    assets = pd.DataFrame(list(records), columns=["series_id", "name"])
    return q.returns_matrix(assets, start, end, fx, freq, use_override)


def returns_for(assets: pd.DataFrame, start, end, fx: str, freq: str, use_override: bool):
    recs = tuple((r.series_id, r.name or r.ticker) for r in assets.itertuples())
    return cached_returns(recs, pd.Timestamp(start).isoformat(), pd.Timestamp(end).isoformat(), fx, freq,
                          use_override, cfg.data_version())


# ---------------------------------------------------------------------------
# Gestor de CSV con históricos por activo
# ---------------------------------------------------------------------------
def csv_manager(assets: pd.DataFrame, key: str, bench_name: str | None = None) -> None:
    """Adjunta varios CSV y asigna cada uno a un activo o, si se ha elegido «Otros» como benchmark de
    las betas, a ese benchmark. Los de activos sustituyen al histórico del proveedor cuando está activada
    la opción «Usar CSV adjuntados»; el del benchmark queda guardado para las siguientes sesiones."""
    st.caption("Cada archivo debe tener una columna de fecha y otra de precio o valor liquidativo "
               "(admite «;» o «,» y decimales con coma). Asigna cada archivo a su activo y pulsa «Guardar CSV»."
               + (f" El benchmark «{bench_name}» admite precios o rendimientos (en % o en tanto por uno)."
                  if bench_name else ""))
    files = st.file_uploader("Archivos CSV con históricos", type=["csv", "txt"], accept_multiple_files=True,
                             key=f"{key}_files")
    targets = [("asset", i, f"{r.name} ({r.ticker})") for i, r in enumerate(assets.itertuples())]
    if bench_name:
        targets.append(("bench", None, f"Benchmark de las betas: {bench_name}"))
    content_opts = {"precios": "Precios o valores"} | q.RETURN_UNITS
    if files and targets:
        plan = []
        for i, f in enumerate(files):
            c1, c2, c3, c4 = st.columns([2, 2.2, 1.2, 1.4])
            c1.markdown(f"**{f.name}**")
            guess = q.guess_asset_for_file(f.name, assets) if not assets.empty else 0
            if bench_name and (bench_name.lower() in f.name.lower() or assets.empty):
                guess = len(targets) - 1
            t_idx = c2.selectbox("Destino", range(len(targets)), index=guess, format_func=lambda j: targets[j][2],
                                 key=f"{key}_asset_{i}_{f.name}", label_visibility="collapsed")
            kind, a_idx, _ = targets[t_idx]
            meta = (cfg.get_meta(assets.iloc[a_idx]["series_id"]) or {}) if kind == "asset" else {}
            default_ccy = POINTS if kind == "bench" else (POINTS if is_points(assets.iloc[a_idx]["series_id"])
                                                          else (meta.get("currency") or "EUR"))
            ccy = c3.selectbox("Divisa", CCY_OPTIONS,
                               index=CCY_OPTIONS.index(default_ccy) if default_ccy in CCY_OPTIONS else 1,
                               key=f"{key}_ccy_{i}_{f.name}", label_visibility="collapsed",
                               help="«Puntos de índice»: la serie no tiene divisa y se usa sin conversión.")
            if kind == "asset":
                opt = c4.checkbox("Rentabilidad total", value=True, key=f"{key}_tr_{i}_{f.name}",
                                  help="Marca si el precio ya incluye dividendos (VL de acumulación, índice net/gross).")
            else:
                opt = c4.selectbox("Contenido", list(content_opts), format_func=content_opts.get,
                                   key=f"{key}_content_{i}_{f.name}", label_visibility="collapsed")
            plan.append((f, kind, a_idx, ccy, opt))
        if st.button("Guardar CSV", type="primary", key=f"{key}_save"):
            for f, kind, a_idx, ccy, opt in plan:
                if kind == "bench" and opt != "precios":
                    frame, warns, errs = q.parse_returns_csv(f.getvalue(), opt)
                else:
                    frame, warns, errs = ds.parse_price_csv(f.getvalue())
                if errs:
                    st.error(f"{f.name}: " + " ".join(errs))
                    continue
                try:
                    code = store_ccy(ccy)
                    if kind == "bench":
                        sid_new = q.store_custom_benchmark(bench_name, frame, code, f.name)
                        target_name = f"benchmark «{bench_name}»"
                    else:
                        row = assets.iloc[a_idx]
                        sid_new = q.store_override(row["series_id"], frame, code, opt, f.name, row["name"])
                        if code != "EUR":
                            ds.update_fx_yahoo(ds.normalize_currency(code)[0])
                            ds.update_fx_ecb(ds.normalize_currency(code)[0])
                        target_name = row["name"]
                    if ccy == POINTS:
                        mark_points(sid_new)
                    st.success(f"{f.name} → {target_name}: {len(frame)} observaciones "
                               f"({frame.index.min():%d/%m/%Y} – {frame.index.max():%d/%m/%Y}).")
                    for w in warns:
                        st.caption(f"• {w}")
                except ds.DataError as exc:
                    st.error(f"{f.name}: {exc}")
            st.cache_data.clear()
    ov = q.list_overrides()
    if not ov.empty:
        st.markdown("###### CSV guardados")
        view = pd.DataFrame({"Activo": ov["name"], "Archivo": ov["ticker"],
                             "Divisa": [POINTS if is_points(s_) else c_ for s_, c_ in zip(ov["series_id"], ov["currency"])],
                             "Desde": ov["first_date"], "Hasta": ov["last_date"],
                             "Rentabilidad total": ov["is_total_return"].map({1: "Sí", 0: "No"}).fillna("—")})
        st.dataframe(view, hide_index=True, width="stretch")
        d1, d2 = st.columns([3, 1])
        to_del = d1.selectbox("Eliminar un CSV guardado", ov["series_id"].tolist(),
                              format_func=lambda s: ov.set_index("series_id").loc[s, "name"], key=f"{key}_del_sel")
        if d2.button("Eliminar", key=f"{key}_del", width="stretch"):
            q.delete_override(to_del)
            st.cache_data.clear()
            st.rerun()