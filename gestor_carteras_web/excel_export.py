# ============================================================
# CELDA 6D · Exportación a Excel de «Creador de carteras»
# ============================================================
"""
excel_export.py — Exporta a Excel todos los cálculos de la hoja «Creador de carteras».

El libro está pensado para comprobar los resultados con Excel:
* Los datos de partida (precios, tipos, betas usadas, pesos…) se escriben como valores (texto azul).
* Los cálculos se escriben como FÓRMULAS de Excel (texto negro; verde si enlazan otra hoja), de modo
  que se recalculan al abrir el archivo y al cambiar cualquier dato.
* Junto a cada fórmula aparece el valor que calculó la aplicación y la diferencia entre ambos.

Funciones de Excel usadas (compatibles con Excel 2007 y posteriores y con LibreOffice):
AVERAGE, STDEV (muestral, n−1), STDEVP (poblacional, N), VARP, CORREL, COUNT, SUMPRODUCT, SQRT, ABS.
"""
from __future__ import annotations

import io
from datetime import datetime

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L

import quant as q

FONT = "Arial"
F_IN = Font(name=FONT, size=10, color="0000FF")             # datos de entrada
F_CALC = Font(name=FONT, size=10, color="000000")           # fórmulas
F_LINK = Font(name=FONT, size=10, color="008000")           # enlaces a otra hoja
F_APP = Font(name=FONT, size=10, color="7F7F7F", italic=True)  # valor calculado por la aplicación
F_TXT = Font(name=FONT, size=10)
F_BOLD = Font(name=FONT, size=10, bold=True)
F_TITLE = Font(name=FONT, size=14, bold=True, color="0B2545")
F_SUB = Font(name=FONT, size=10, italic=True, color="5B6B7F")
F_HEAD = Font(name=FONT, size=10, bold=True, color="FFFFFF")
FILL_HEAD = PatternFill("solid", fgColor="0B2545")
FILL_KEY = PatternFill("solid", fgColor="FFFF00")
FILL_SOFT = PatternFill("solid", fgColor="EEF3FA")
THIN = Side(style="thin", color="D0D7E2")
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)

PCT = "0.00%;-0.00%;-"
PCT4 = "0.0000%;-0.0000%;-"
NUM = "#,##0.0000;-#,##0.0000;-"
NUM6 = "0.000000;-0.000000;-"
DIFF = "0.0E+00"
EUR = "#,##0.00 €;-#,##0.00 €;-"
DATE = "dd/mm/yyyy"


# ---------------------------------------------------------------------------
# Utilidades de escritura
# ---------------------------------------------------------------------------
def _sheet_ref(name: str) -> str:
    return "'" + name.replace("'", "''") + "'"


def _w(ws, row, col, value, font=F_TXT, fmt=None, fill=None, bold=False, border=True, wrap=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name=font.name, size=font.size, color=font.color, italic=font.italic, bold=bold or font.bold)
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    if border:
        c.border = BOX
    if wrap:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    return c


def _head(ws, row, col, labels):
    for j, lab in enumerate(labels):
        c = _w(ws, row, col + j, lab, font=F_HEAD, fill=FILL_HEAD)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _title(ws, title, subtitle=""):
    ws.cell(row=1, column=1, value=title).font = F_TITLE
    if subtitle:
        ws.cell(row=2, column=1, value=subtitle).font = F_SUB


def _widths(ws, widths: dict):
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


def _num(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _aligned_prices(asset_local: pd.Series, market_local: pd.Series, start, end, freq: str) -> pd.DataFrame:
    """Mismos precios alineados que usa quant.estimate_beta (antes de calcular rendimientos)."""
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    a = asset_local[(asset_local.index >= s0) & (asset_local.index <= e0)].dropna()
    m = market_local[(market_local.index >= s0) & (market_local.index <= e0)].dropna()
    if freq != "D":
        rule = "W-FRI" if freq == "W" else "ME"
        a, m = a.resample(rule).last(), m.resample(rule).last()
    return pd.concat([a.rename("x"), m.rename("y")], axis=1).dropna()


# ---------------------------------------------------------------------------
# Libro
# ---------------------------------------------------------------------------
def build_workbook(d: dict) -> bytes:
    """d: diccionario con todos los datos de la hoja «Creador de carteras» (ver page_creador)."""
    rd = d["rd"]
    assets = d["assets"]
    sids = list(assets["series_id"])
    names = list(d["names"])
    n = len(sids)
    k = q.PERIODS[d["freq"]]
    capm = d["capm"].reset_index(drop=True)
    res = d.get("res")
    opt_ok = bool(res and res["r"].get("ok"))

    wb = Workbook()
    wb.calculation.fullCalcOnLoad = True

    # ----------------------------------------------------------- Resumen (se rellena al final)
    ws_sum = wb.active
    ws_sum.title = "Resumen"

    # ----------------------------------------------------------- Precios y rendimientos
    S_DATA = "Precios y rendimientos"
    ws = wb.create_sheet(S_DATA)
    _title(ws, "Precios en EUR y rendimientos simples",
           f"Precios del periodo común, {q.FREQ_LABELS[d['freq']].lower()} (último dato de cada periodo). "
           "Rendimiento r_t = P_t / P_(t−1) − 1 (fórmula).")
    hdr = 4
    first = hdr + 1
    prices = rd.prices[sids]
    T = len(prices)
    _head(ws, hdr, 1, ["Fecha"] + [f"Precio {nm}" for nm in names])
    gap = n + 3                                        # columna de inicio de los rendimientos
    _head(ws, hdr, gap, ["Fecha"] + [f"Rend. {nm}" for nm in names])
    for i, (dt, row) in enumerate(prices.iterrows()):
        r = first + i
        _w(ws, r, 1, dt.to_pydatetime(), F_IN, DATE)
        for j, sid in enumerate(sids):
            _w(ws, r, 2 + j, _num(row[sid]), F_IN, NUM)
        if i > 0:
            _w(ws, r, gap, f"=A{r}", F_CALC, DATE)
            for j in range(n):
                pc = L(2 + j)
                _w(ws, r, gap + 1 + j, f"={pc}{r}/{pc}{r - 1}-1", F_CALC, PCT4)
    ret_first, ret_last = first + 1, first + T - 1
    ret_col = {sid: L(gap + 1 + j) for j, sid in enumerate(sids)}

    def ret_rng(sid):
        return f"{_sheet_ref(S_DATA)}!${ret_col[sid]}${ret_first}:${ret_col[sid]}${ret_last}"

    _widths(ws, {L(c): 14 for c in range(1, gap + n + 1)})
    ws.freeze_panes = ws.cell(row=first, column=2)

    # ----------------------------------------------------------- Volatilidad
    S_VOL = "Volatilidad"
    ws = wb.create_sheet(S_VOL)
    _title(ws, "Volatilidad histórica de cada activo (en EUR)",
           f"σ periódica = STDEV (muestral, n−1) · σ anual = σ periódica × √k, con k = {k}.")
    _w(ws, 4, 1, "k (periodos por año)", F_BOLD)
    _w(ws, 4, 2, k, F_IN)
    _head(ws, 6, 1, ["Activo", "Nº rendimientos", "Media periódica", "σ periódica (STDEV)", "σ anual (Excel)",
                     "σ anual (aplicación)", "Diferencia", "σ usada en la optimización"])
    vol_used_cell = {}
    for j, sid in enumerate(sids):
        r = 7 + j
        _w(ws, r, 1, names[j], F_TXT)
        _w(ws, r, 2, f"=COUNT({ret_rng(sid)})", F_LINK)
        _w(ws, r, 3, f"=AVERAGE({ret_rng(sid)})", F_LINK, PCT4)
        _w(ws, r, 4, f"=STDEV({ret_rng(sid)})", F_LINK, PCT4)
        _w(ws, r, 5, f"=D{r}*SQRT($B$4)", F_CALC, PCT)
        app_vol = float(rd.simple[sid].std(ddof=1) * np.sqrt(k))
        _w(ws, r, 6, app_vol, F_APP, PCT)
        _w(ws, r, 7, f"=E{r}-F{r}", F_CALC, DIFF)
        _w(ws, r, 8, _num(capm.loc[j, "Volatilidad (%)"]) / 100, F_IN, PCT, fill=FILL_KEY)
        vol_used_cell[sid] = f"{_sheet_ref(S_VOL)}!$H${r}"
    _w(ws, 8 + n, 1, "La columna H es la volatilidad de la tabla CAPM de la aplicación (puedes editarla allí); "
                      "si no la has cambiado coincide con la columna F.", F_SUB, border=False)
    _widths(ws, {"A": 34, "B": 14, "C": 16, "D": 18, "E": 16, "F": 18, "G": 13, "H": 22})

    # ----------------------------------------------------------- Correlaciones
    S_COR = "Correlaciones"
    ws = wb.create_sheet(S_COR)
    _title(ws, "Matrices de correlación",
           "A) histórica calculada con CORREL sobre los rendimientos · B) la de la aplicación · "
           "C) la matriz usada en la optimización.")
    top_a = 5
    _w(ws, top_a - 1, 1, "A) Histórica (fórmulas CORREL)", F_BOLD, border=False)
    _head(ws, top_a, 1, [""] + names)
    for i, si in enumerate(sids):
        _w(ws, top_a + 1 + i, 1, names[i], F_BOLD)
        for j, sj in enumerate(sids):
            _w(ws, top_a + 1 + i, 2 + j, f"=CORREL({ret_rng(si)},{ret_rng(sj)})", F_LINK, NUM)
    top_b = top_a + n + 3
    _w(ws, top_b - 1, 1, "B) Histórica según la aplicación", F_BOLD, border=False)
    _head(ws, top_b, 1, [""] + names)
    hc = d["hist_corr"].values
    for i in range(n):
        _w(ws, top_b + 1 + i, 1, names[i], F_BOLD)
        for j in range(n):
            _w(ws, top_b + 1 + i, 2 + j, float(hc[i, j]), F_APP, NUM)
    rng_a = f"B{top_a + 1}:{L(1 + n)}{top_a + n}"
    rng_b = f"B{top_b + 1}:{L(1 + n)}{top_b + n}"
    _w(ws, top_b + n + 2, 1, "Suma de diferencias absolutas A − B", F_BOLD)
    _w(ws, top_b + n + 2, 2, f"=SUMPRODUCT(ABS({rng_a}-{rng_b}))", F_CALC, DIFF)
    top_c = top_b + n + 5
    _w(ws, top_c - 1, 1, f"C) Matriz usada en la optimización ({d['mat_choice'].lower()}"
                         + (", ajustada a la matriz válida más cercana" if d.get("corr_msgs") else "") + ")",
       F_BOLD, border=False)
    _head(ws, top_c, 1, [""] + names)
    cu = np.asarray(d["corr"])
    corr_used_cell = {}
    for i, si in enumerate(sids):
        _w(ws, top_c + 1 + i, 1, names[i], F_BOLD)
        for j, sj in enumerate(sids):
            _w(ws, top_c + 1 + i, 2 + j, float(cu[i, j]), F_IN, NUM, fill=FILL_KEY)
            corr_used_cell[(i, j)] = f"{_sheet_ref(S_COR)}!${L(2 + j)}${top_c + 1 + i}"
    _widths(ws, {"A": 34, **{L(c): 16 for c in range(2, n + 2)}})

    # ----------------------------------------------------------- Betas
    bench = d["bench"]
    bench_sid = bench.get("series_id")
    market = q.price_local(bench_sid, False) if bench_sid else pd.Series(dtype=float)
    beta_rows = []
    for j, sid in enumerate(sids):
        sheet = f"Beta_{j + 1}"
        ws = wb.create_sheet(sheet)
        _title(ws, f"Beta de «{names[j]}» frente a «{bench['label']}»",
               "β = Cov(x, y) / Var(y), con Cov(x, y) = ρxy · σx · σy y σ poblacional (STDEVP, divide entre N). "
               "x = rendimientos del activo; y = rendimientos del benchmark (divisa local de cada serie).")
        asset_local = q.price_local(sid, d["use_ov"])
        df = _aligned_prices(asset_local, market, d["hs"], d["he"], d["freq"]) if not market.empty else pd.DataFrame()
        data_top = 18
        _head(ws, data_top, 1, ["Fecha", "Precio activo", "Precio benchmark", "x = rend. activo", "y = rend. benchmark"])
        for i, (dt, row) in enumerate(df.iterrows()):
            r = data_top + 1 + i
            _w(ws, r, 1, dt.to_pydatetime(), F_IN, DATE)
            _w(ws, r, 2, _num(row["x"]), F_IN, NUM)
            _w(ws, r, 3, _num(row["y"]), F_IN, NUM)
            if i > 0:
                _w(ws, r, 4, f"=B{r}/B{r - 1}-1", F_CALC, PCT4)
                _w(ws, r, 5, f"=C{r}/C{r - 1}-1", F_CALC, PCT4)
        b_app = q.estimate_beta(asset_local, market, d["hs"], d["he"], d["freq"]) if not market.empty else {}
        lab = ["Nº de rendimientos (N)", "μx (media)", "μy (media)", "σx = STDEVP(x)", "σy = STDEVP(y)",
               "ρxy = CORREL(x, y)", "Cov(x, y) = ρxy · σx · σy", "Var(y) = σy²", "β = Cov(x, y) / Var(y)",
               "Periodos por año", "σx anual", "σy anual"]
        _head(ws, 4, 1, ["Concepto", "Excel", "Aplicación", "Diferencia"])
        if len(df) >= 3:
            rx = f"D{data_top + 2}:D{data_top + len(df)}"
            ry = f"E{data_top + 2}:E{data_top + len(df)}"
            ppy = b_app.get("ppy") or k
            formulas = [f"=COUNT({rx})", f"=AVERAGE({rx})", f"=AVERAGE({ry})", f"=STDEVP({rx})", f"=STDEVP({ry})",
                        f"=CORREL({rx},{ry})", "=B10*B8*B9", "=B9^2", "=B11/B12", ppy, "=B8*SQRT(B14)",
                        "=B9*SQRT(B14)"]
            app = [b_app.get("n"), None, None, b_app.get("sx"), b_app.get("sy"), b_app.get("rho"), b_app.get("cov"),
                   (b_app.get("sy") or 0) ** 2 if b_app.get("sy") else None, b_app.get("beta"), ppy,
                   (b_app.get("sx") or 0) * np.sqrt(ppy) if b_app.get("sx") else None,
                   (b_app.get("sy") or 0) * np.sqrt(ppy) if b_app.get("sy") else None]
            fmts = ["0", PCT4, PCT4, PCT4, PCT4, NUM, NUM6, NUM6, NUM, "0.00", PCT, PCT]
            for i, (lb, f, a, fm) in enumerate(zip(lab, formulas, app, fmts)):
                r = 5 + i
                _w(ws, r, 1, lb, F_BOLD if i == 8 else F_TXT)
                _w(ws, r, 2, f, F_IN if i == 9 else F_CALC, fm, fill=FILL_KEY if i == 8 else None)
                _w(ws, r, 3, _num(a), F_APP, fm)
                if a is not None and i != 9:
                    _w(ws, r, 4, f"=B{r}-C{r}", F_CALC, DIFF)
            beta_rows.append((j, f"{_sheet_ref(sheet)}!$B$13", _num(b_app.get("beta"))))
            if b_app.get("beta") is None:
                _w(ws, 17, 1, "La aplicación no estima la beta con tan pocos datos comunes (usa 1,0 o la que "
                              "escribas en la tabla CAPM).", F_SUB, border=False)
        else:
            _w(ws, 5, 1, "Sin datos comunes suficientes entre el activo y el benchmark.", F_SUB, border=False)
            beta_rows.append((j, None, None))
        _widths(ws, {"A": 30, "B": 16, "C": 18, "D": 18, "E": 20})
        ws.freeze_panes = ws.cell(row=data_top + 1, column=2)

    # ----------------------------------------------------------- CAPM
    S_CAPM = "CAPM"
    ws = wb.create_sheet(S_CAPM)
    _title(ws, "Rentabilidad esperada por CAPM: E(ri) = rf + β · [E(rm) − rf]",
           "rf, β y E(rm) son los valores de la tabla CAPM de la aplicación (incluidas tus ediciones).")
    _head(ws, 4, 1, ["Activo", "Divisa", "Tipo sin riesgo", "rf", "β calculada (hoja Beta)", "β usada",
                     "E(rm)", "E(ri) (Excel)", "E(ri) (aplicación)", "Diferencia", "Peso actual"])
    er_cell = {}
    mu = d["mu"]
    for j, sid in enumerate(sids):
        r = 5 + j
        _w(ws, r, 1, names[j])
        _w(ws, r, 2, capm.loc[j, "Divisa"])
        _w(ws, r, 3, capm.loc[j, "Tipo sin riesgo"])
        _w(ws, r, 4, _num(capm.loc[j, "rf (%)"]) / 100, F_IN, PCT)
        ref = beta_rows[j][1]
        _w(ws, r, 5, f"={ref}" if ref else "n/d", F_LINK if ref else F_TXT, NUM)
        _w(ws, r, 6, _num(capm.loc[j, "Beta"]), F_IN, NUM, fill=FILL_KEY)
        _w(ws, r, 7, _num(capm.loc[j, "E(rm) (%)"]) / 100, F_IN, PCT)
        _w(ws, r, 8, f"=D{r}+F{r}*(G{r}-D{r})", F_CALC, PCT4)
        _w(ws, r, 9, float(mu[j]), F_APP, PCT4)
        _w(ws, r, 10, f"=H{r}-I{r}", F_CALC, DIFF)
        _w(ws, r, 11, float(assets["weight"].iloc[j]) / 100, F_IN, PCT)
        er_cell[sid] = f"{_sheet_ref(S_CAPM)}!$H${r}"
    note_r = 6 + n
    notes = [f"Benchmark para las betas: {bench['label']}.",
             "E(rm): " + ("rf del activo + prima de riesgo de mercado "
                          f"({d['erp'] * 100:.2f} %), de modo que E(rm) − rf = prima.".replace(".", ",", 1)
                          if d["erm_mode"] == "premium" else "rentabilidad histórica anualizada del benchmark."),
             "β usada: la de la tabla CAPM. Si no la has editado, coincide con la β calculada (columna E).",
             "E(ri) se expresa en la divisa del mercado de cada activo (sin prever variaciones del tipo de cambio)."]
    for i, t in enumerate(notes):
        _w(ws, note_r + i, 1, t, F_SUB, border=False)
    _widths(ws, {"A": 34, "B": 8, "C": 20, "D": 10, "E": 20, "F": 10, "G": 10, "H": 14, "I": 16, "J": 12, "K": 12})

    # ----------------------------------------------------------- Covarianzas
    S_COV = "Covarianzas"
    ws = wb.create_sheet(S_COV)
    _title(ws, "Matriz de covarianzas anual: Σij = σi · σj · ρij",
           "σ = volatilidad usada (hoja Volatilidad, columna H); ρ = matriz usada (hoja Correlaciones, bloque C).")
    _head(ws, 4, 1, [""] + names)
    cov_cell = {}
    for i, si in enumerate(sids):
        _w(ws, 5 + i, 1, names[i], F_BOLD)
        for j, sj in enumerate(sids):
            _w(ws, 5 + i, 2 + j, f"={vol_used_cell[si]}*{vol_used_cell[sj]}*{corr_used_cell[(i, j)]}", F_LINK, NUM6)
            cov_cell[(i, j)] = f"{L(2 + j)}{5 + i}"
    top = 7 + n
    _w(ws, top - 1, 1, "Matriz de covarianzas según la aplicación", F_BOLD, border=False)
    _head(ws, top, 1, [""] + names)
    cov = np.asarray(d["cov"])
    for i in range(n):
        _w(ws, top + 1 + i, 1, names[i], F_BOLD)
        for j in range(n):
            _w(ws, top + 1 + i, 2 + j, float(cov[i, j]), F_APP, NUM6)
    _w(ws, top + n + 2, 1, "Suma de diferencias absolutas", F_BOLD)
    _w(ws, top + n + 2, 2, f"=SUMPRODUCT(ABS(B5:{L(1 + n)}{4 + n}-B{top + 1}:{L(1 + n)}{top + n}))", F_CALC, DIFF)
    _w(ws, top + n + 3, 1, "La aplicación añade 1e-10 a la diagonal al optimizar (estabilidad numérica); "
                           "su efecto es despreciable.", F_SUB, border=False)
    _widths(ws, {"A": 34, **{L(c): 16 for c in range(2, n + 2)}})
    cov_rng = f"{_sheet_ref(S_COV)}!$B$5:${L(1 + n)}${4 + n}"

    # ----------------------------------------------------------- Optimización
    S_OPT = "Optimización"
    ws = wb.create_sheet(S_OPT)
    _title(ws, "Optimización de Markowitz",
           "E(Rp) = Σ wi · E(ri) · σp = √(wᵀ Σ w) · Sharpe = (E(Rp) − rf) / σp.")
    _w(ws, 4, 1, "Objetivo", F_BOLD)
    _w(ws, 4, 2, d["objective_label"], F_IN)
    _w(ws, 5, 1, "rf para el Sharpe de la cartera", F_BOLD)
    _w(ws, 5, 2, float(d["rf_p"]), F_IN, PCT, fill=FILL_KEY)
    _head(ws, 7, 1, ["Activo", "E(ri)", "σ usada", "Peso mínimo", "Peso máximo", "w actual", "w óptimo",
                     "(Σ·w) actual", "(Σ·w) óptimo", "Cumple límites (óptimo)"])
    w_opt = res["r"]["weights"] if opt_ok else None
    r0 = 8
    rT = r0 + n + 3        # filas horizontales con los pesos (para Σ·w sin fórmulas matriciales)
    _w(ws, rT - 1, 1, "Pesos en horizontal (auxiliar para Σ·w)", F_SUB, border=False)
    _w(ws, rT, 1, "w actual", F_BOLD)
    _w(ws, rT + 1, 1, "w óptimo", F_BOLD)
    for j, sid in enumerate(sids):
        r = r0 + j
        lo, hi = d["bounds"][j]
        _w(ws, r, 1, names[j])
        _w(ws, r, 2, f"={er_cell[sid]}", F_LINK, PCT4)
        _w(ws, r, 3, f"={vol_used_cell[sid]}", F_LINK, PCT)
        _w(ws, r, 4, float(lo), F_IN, PCT)
        _w(ws, r, 5, float(hi), F_IN, PCT)
        _w(ws, r, 6, float(assets["weight"].iloc[j]) / 100, F_IN, PCT4)
        _w(ws, r, 7, float(w_opt[j]) if opt_ok else None, F_IN, PCT4, fill=FILL_KEY)
        _w(ws, rT, 2 + j, f"=F{r}", F_CALC, PCT4)
        _w(ws, rT + 1, 2 + j, f"=G{r}", F_CALC, PCT4)
        cov_row = f"{_sheet_ref(S_COV)}!$B${5 + j}:${L(1 + n)}${5 + j}"
        _w(ws, r, 8, f"=SUMPRODUCT({cov_row},$B${rT}:${L(1 + n)}${rT})", F_LINK, NUM6)
        _w(ws, r, 9, f"=SUMPRODUCT({cov_row},$B${rT + 1}:${L(1 + n)}${rT + 1})" if opt_ok else None, F_LINK, NUM6)
        _w(ws, r, 10, f'=IF(AND(G{r}>=D{r}-0.000001,G{r}<=E{r}+0.000001),"Sí","No")' if opt_ok else None, F_CALC)
    rs = r0 + n
    _w(ws, rs, 1, "Suma", F_BOLD)
    _w(ws, rs, 6, f"=SUM(F{r0}:F{rs - 1})", F_CALC, PCT4)
    _w(ws, rs, 7, f"=SUM(G{r0}:G{rs - 1})" if opt_ok else None, F_CALC, PCT4)

    rm = rT + 4
    _head(ws, rm, 1, ["Resultado", "Cartera actual (Excel)", "Cartera actual (aplicación)", "Diferencia",
                      "Cartera óptima (Excel)", "Cartera óptima (aplicación)", "Diferencia"])
    rows_m = [("Rentabilidad esperada E(Rp)", f"=SUMPRODUCT(F{r0}:F{rs - 1},B{r0}:B{rs - 1})",
               f"=SUMPRODUCT(G{r0}:G{rs - 1},B{r0}:B{rs - 1})", d["cur"]["ret"], res["r"]["ret"] if opt_ok else None, PCT4),
              ("Varianza σp²", f"=SUMPRODUCT(F{r0}:F{rs - 1},H{r0}:H{rs - 1})",
               f"=SUMPRODUCT(G{r0}:G{rs - 1},I{r0}:I{rs - 1})", d["cur"]["vol"] ** 2,
               res["r"]["vol"] ** 2 if opt_ok else None, NUM6),
              ("Volatilidad σp", f"=SQRT(B{rm + 2})", f"=SQRT(E{rm + 2})", d["cur"]["vol"],
               res["r"]["vol"] if opt_ok else None, PCT4),
              ("Ratio de Sharpe", f"=(B{rm + 1}-$B$5)/B{rm + 3}", f"=(E{rm + 1}-$B$5)/E{rm + 3}", d["cur"]["sharpe"],
               res["r"]["sharpe"] if opt_ok else None, NUM)]
    for i, (lb, fa, fo, va, vo, fm) in enumerate(rows_m):
        r = rm + 1 + i
        _w(ws, r, 1, lb, F_BOLD)
        _w(ws, r, 2, fa, F_CALC, fm)
        _w(ws, r, 3, _num(va), F_APP, fm)
        _w(ws, r, 4, f"=B{r}-C{r}", F_CALC, DIFF)
        if opt_ok:
            _w(ws, r, 5, fo, F_CALC, fm, fill=FILL_SOFT)
            _w(ws, r, 6, _num(vo), F_APP, fm)
            _w(ws, r, 7, f"=E{r}-F{r}", F_CALC, DIFF)
    opt_vol_cell = f"{_sheet_ref(S_OPT)}!$E${rm + 3}"
    cur_vol_cell = f"{_sheet_ref(S_OPT)}!$B${rm + 3}"
    rg = rm + 7
    _w(ws, rg - 1, 1, "Restricciones de grupo", F_BOLD, border=False)
    _head(ws, rg, 1, ["Restricción", "Suma de pesos (óptimo)", "Condición", "Límite", "Cumple"])
    if d["groups"]:
        for i, g in enumerate(d["groups"]):
            r = rg + 1 + i
            _w(ws, r, 1, g["label"])
            _w(ws, r, 2, ("=" + "+".join(f"G{r0 + ix}" for ix in g["idx"])) if opt_ok else None, F_CALC, PCT4)
            _w(ws, r, 3, g["op"])
            _w(ws, r, 4, float(g["limit"]), F_IN, PCT)
            if opt_ok:
                cond = {"≤": f"B{r}<=D{r}+0.000001", "≥": f"B{r}>=D{r}-0.000001",
                        "=": f"ABS(B{r}-D{r})<=0.000001"}[g["op"]]
                _w(ws, r, 5, f'=IF({cond},"Sí","No")', F_CALC)
    else:
        _w(ws, rg + 1, 1, "Sin restricciones de grupo.", F_SUB, border=False)
    if not opt_ok:
        _w(ws, 6, 1, "Todavía no se ha ejecutado la optimización: solo se calcula la cartera actual.", F_SUB,
           border=False)
    _widths(ws, {"A": 34, **{L(c): 17 for c in range(2, max(11, n + 2))}})

    # ----------------------------------------------------------- Frontera
    S_FR = "Frontera eficiente"
    ws = wb.create_sheet(S_FR)
    _title(ws, "Frontera eficiente (con las restricciones)", "Puntos calculados por el optimizador de la aplicación.")
    _head(ws, 4, 1, ["Volatilidad", "Rentabilidad esperada"])
    front = res["front"] if opt_ok else pd.DataFrame()
    for i, row in enumerate(front.itertuples()):
        _w(ws, 5 + i, 1, float(row.vol), F_APP, PCT)
        _w(ws, 5 + i, 2, float(row.ret), F_APP, PCT)
    if front.empty:
        _w(ws, 5, 1, "Sin datos (ejecuta la optimización).", F_SUB, border=False)
    _widths(ws, {"A": 16, "B": 22})

    # ----------------------------------------------------------- VaR
    S_VAR = "VaR"
    ws = wb.create_sheet(S_VAR)
    _title(ws, "Valor en Riesgo paramétrico: VaR = V · Z · σ · √t",
           "σ anual de la cartera (hoja Optimización) · t = días / 252 · media cero.")
    _w(ws, 4, 1, "Valor de la cartera V (€)", F_BOLD)
    _w(ws, 4, 2, float(d["V"]), F_IN, EUR, fill=FILL_KEY)
    _w(ws, 5, 1, "Horizonte (días hábiles)", F_BOLD)
    _w(ws, 5, 2, int(d["days"]), F_IN)
    _w(ws, 6, 1, "t = días / 252", F_BOLD)
    _w(ws, 6, 2, "=B5/252", F_CALC, NUM)
    _w(ws, 7, 1, "σ anual · cartera de partida", F_BOLD)
    _w(ws, 7, 2, f"={cur_vol_cell}", F_LINK, PCT4)
    _w(ws, 8, 1, "σ anual · cartera óptima", F_BOLD)
    _w(ws, 8, 2, f"={opt_vol_cell}" if opt_ok else None, F_LINK, PCT4)
    _head(ws, 10, 1, ["Nivel de confianza", "Z", "VaR cartera de partida (Excel)", "VaR cartera de partida (aplicación)",
                      "Diferencia", "VaR cartera óptima (Excel)", "VaR cartera óptima (aplicación)", "Diferencia"])
    vt_cur = q.parametric_var(d["V"], d["cur"]["vol"], d["days"])
    vt_opt = q.parametric_var(d["V"], res["r"]["vol"], d["days"]) if opt_ok else None
    for i, (conf, z) in enumerate(q.Z_SCORES.items()):
        r = 11 + i
        _w(ws, r, 1, conf, F_IN, "0%")
        _w(ws, r, 2, z, F_IN, "0.000")
        _w(ws, r, 3, f"=$B$4*B{r}*$B$7*SQRT($B$6)", F_CALC, EUR)
        _w(ws, r, 4, float(vt_cur["VaR (€)"].iloc[i]), F_APP, EUR)
        _w(ws, r, 5, f"=C{r}-D{r}", F_CALC, DIFF)
        if opt_ok:
            _w(ws, r, 6, f"=$B$4*B{r}*$B$8*SQRT($B$6)", F_CALC, EUR)
            _w(ws, r, 7, float(vt_opt["VaR (€)"].iloc[i]), F_APP, EUR)
            _w(ws, r, 8, f"=F{r}-G{r}", F_CALC, DIFF)
    _w(ws, 15, 1, "El VaR no indica la pérdida máxima posible: las pérdidas pueden superarlo. Si la volatilidad "
                  "ya estuviera expresada para el mismo horizonte, √t se eliminaría (t = 1).", F_SUB, border=False)
    _widths(ws, {"A": 30, "B": 14, "C": 22, "D": 24, "E": 13, "F": 22, "G": 24, "H": 13})

    # ----------------------------------------------------------- Resumen
    ws = ws_sum
    _title(ws, "Mi Cartera · Creador de carteras — cálculos para comprobar en Excel",
           f"Generado el {datetime.now():%d/%m/%Y %H:%M}. Azul: datos de entrada · Negro: fórmulas · Verde: fórmulas "
           "que enlazan otra hoja · Gris cursiva: valor calculado por la aplicación · Amarillo: datos clave.")
    info = [("Cartera", d["pname"]),
            ("Periodo común de los datos", f"{rd.start:%d/%m/%Y} – {rd.end:%d/%m/%Y}"),
            ("Frecuencia de los rendimientos", f"{q.FREQ_LABELS[d['freq']]} (k = {k} periodos por año)"),
            ("Nº de rendimientos", len(rd.simple)),
            ("Divisa de los cálculos de riesgo", "EUR"),
            ("Origen de los datos", ", ".join(f"{names[j]}: {rd.sources.get(s, '—')}" for j, s in enumerate(sids))),
            ("Benchmark de las betas", bench["label"]),
            ("E(rm)", "rf + prima de riesgo" if d["erm_mode"] == "premium" else "Histórica del benchmark"),
            ("Prima de riesgo de mercado", f"{d['erp'] * 100:.2f} %".replace(".", ",")),
            ("Matriz de correlaciones usada", d["mat_choice"]),
            ("Objetivo de la optimización", d["objective_label"] if opt_ok else "Sin optimizar"),
            ("rf para el Sharpe", f"{d['rf_p'] * 100:.2f} %".replace(".", ","))]
    _head(ws, 4, 1, ["Parámetro", "Valor"])
    for i, (a, b) in enumerate(info):
        _w(ws, 5 + i, 1, a, F_BOLD)
        _w(ws, 5 + i, 2, b, F_TXT, wrap=True)
    r = 6 + len(info)
    _head(ws, r, 1, ["Resultado", "Cartera actual", "Cartera óptima"])
    for i, (lb, fm) in enumerate([("Rentabilidad esperada", PCT), ("Volatilidad", PCT), ("Ratio de Sharpe", NUM)]):
        rr = r + 1 + i
        src = {0: rm + 1, 1: rm + 3, 2: rm + 4}[i]
        _w(ws, rr, 1, lb, F_BOLD)
        _w(ws, rr, 2, f"={_sheet_ref(S_OPT)}!$B${src}", F_LINK, fm)
        _w(ws, rr, 3, f"={_sheet_ref(S_OPT)}!$E${src}" if opt_ok else None, F_LINK, fm)
    r += 5
    _w(ws, r, 1, "Contenido del libro", F_BOLD, border=False)
    sheets = [(S_DATA, "Precios en EUR del periodo común y rendimientos simples (fórmulas)."),
              (S_VOL, "Volatilidad histórica con STDEV (muestral) y anualizada con √k."),
              (S_COR, "Correlaciones con CORREL, las de la aplicación y la matriz usada."),
              ("Beta_1 … Beta_n", "Una hoja por activo: precios alineados, σ poblacional, ρ, Cov y β."),
              (S_CAPM, "E(ri) = rf + β·[E(rm) − rf]."),
              (S_COV, "Σij = σi·σj·ρij."),
              (S_OPT, "Pesos, límites, E(Rp), σp, Sharpe y restricciones de grupo."),
              (S_FR, "Puntos de la frontera eficiente."),
              (S_VAR, "VaR paramétrico al 90, 95 y 99 %.")]
    for i, (a, b) in enumerate(sheets):
        _w(ws, r + 1 + i, 1, a)
        _w(ws, r + 1 + i, 2, b)
    _w(ws, r + 2 + len(sheets), 1, "Las columnas «Diferencia» deben ser 0 o del orden de 1E-15 (redondeo).",
       F_SUB, border=False)
    _widths(ws, {"A": 34, "B": 70, "C": 18})

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()