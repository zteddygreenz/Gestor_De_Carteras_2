# ============================================================
# CELDA 5D · Evaluación estadística de la composición de la cartera
# ============================================================
"""
composition.py — Evaluación estadística de la composición de una cartera optimizada.

No optimiza ni modifica nada: parte de los pesos, las rentabilidades esperadas y la matriz de
covarianzas que ya ha usado la hoja «Creador de carteras» y mide qué aporta cada activo.

Contenido
---------
* Indicadores de cartera: E(r), σ, Sharpe, Sortino, E(r)/σ, ratio de diversificación, correlación
  media ponderada, número efectivo de pesos y de fuentes de riesgo independientes.
* Por activo: contribución a la rentabilidad y al riesgo (marginal, absoluta y %), covarianza y
  correlación con el resto de la cartera, β frente a la cartera, criterio marginal de Sharpe y
  efecto de excluirlo (pesos de los demás renormalizados, SIN reoptimizar).
* Redundancias: pares muy correlacionados y efecto de fusionar uno en el otro.
* Reoptimización sin cada activo (comparación secundaria, con el mismo objetivo y restricciones).
* Robustez: bootstrap por bloques de los rendimientos históricos (IC 90 %), sensibilidad de ±1 p.p.
  en la rentabilidad esperada de cada activo y estabilidad entre las dos mitades del periodo.
* Conclusiones automáticas en texto (valoración general, activos, recomendación).

Las rentabilidades esperadas son estimaciones (CAPM o las editadas por el usuario), no
rentabilidades futuras garantizadas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Umbrales (se muestran al usuario en «Criterios utilizados»)
# ---------------------------------------------------------------------------
MIN_W = 0.005            # peso mínimo para considerar que un activo «está» en la cartera
HIGH_CORR = 0.75         # correlación a partir de la cual una pareja puede ser redundante
MOD_CORR = 0.60          # correlación moderada-alta
LOW_CORR_REST = 0.50     # correlación con el resto por debajo de la cual el activo diversifica
SHARPE_EPS = 0.02        # diferencia de Sharpe a partir de la cual se considera relevante
VOL_EPS = 0.0025         # 0,25 p.p. de volatilidad
RET_EPS = 0.0015         # 0,15 p.p. de rentabilidad esperada
RISK_CONC = 1.5          # % de riesgo ≥ 1,5 × peso y ≥ 25 % → concentra riesgo
MAX_W_CONC = 0.40        # peso individual a partir del cual la cartera está concentrada
STAB_CORR = 0.20         # cambio de correlación entre mitades del periodo que se considera inestable
MU_SHIFT = 0.01          # sensibilidad: ±1 p.p. en la rentabilidad esperada del activo
N_BOOT = 400
BLOCK = 4                # bloques de 4 periodos (conserva algo de autocorrelación)

LABELS = {"pos": "Aportación positiva", "neu": "Aportación neutra o no concluyente",
          "low": "Aportación reducida", "neg": "Aportación desfavorable", "zero": "Sin peso en la cartera"}


# ---------------------------------------------------------------------------
# Formatos (coma decimal)
# ---------------------------------------------------------------------------
def _p(x, dec=2, signed=False):
    if x is None or not np.isfinite(x):
        return "n/d"
    s = f"{x * 100:+.{dec}f}" if signed else f"{x * 100:.{dec}f}"
    return s.replace(".", ",") + " %"


def _pp(x, dec=2):
    """Diferencia en puntos porcentuales con signo."""
    if x is None or not np.isfinite(x):
        return "n/d"
    return f"{x * 100:+.{dec}f}".replace(".", ",") + " p.p."


def _ppa(x, dec=2):
    """Diferencia en puntos porcentuales sin signo."""
    return _pp(abs(x), dec)[1:] if x is not None and np.isfinite(x) else "n/d"


def _n(x, dec=2, signed=False):
    if x is None or not np.isfinite(x):
        return "n/d"
    return (f"{x:+.{dec}f}" if signed else f"{x:.{dec}f}").replace(".", ",")


def _list(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " y " + items[-1]


# ---------------------------------------------------------------------------
# Utilidades numéricas
# ---------------------------------------------------------------------------
def _psd(c: np.ndarray) -> np.ndarray:
    c = (c + c.T) / 2
    val, vec = np.linalg.eigh(c)
    if val.min() >= -1e-12:
        return c
    c = vec @ np.diag(np.clip(val, 1e-10, None)) @ vec.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return c


def _renorm_without(w: np.ndarray, i: int) -> np.ndarray | None:
    w2 = w.copy()
    w2[i] = 0.0
    s = w2.sum()
    return None if s <= 1e-12 else w2 / s


def _merge(w: np.ndarray, a: int, b: int) -> np.ndarray:
    """Quita a y pasa su peso a b."""
    w2 = w.copy()
    w2[b] += w2[a]
    w2[a] = 0.0
    return w2


def _sharpe(w, mu, cov, rf):
    v = float(np.sqrt(max(w @ cov @ w, 1e-16)))
    return (float(w @ mu) - rf) / v


def _effective_sources(corr: np.ndarray) -> tuple[float, float]:
    """(número efectivo de fuentes de riesgo independientes, % de varianza del primer factor).
    N efectivo = exp(entropía de los autovalores normalizados de la matriz de correlaciones)."""
    if corr.shape[0] == 1:
        return 1.0, 1.0
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    p = lam / lam.sum()
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum())), float(lam.max() / lam.sum())


def _violations(w, bounds, groups, names, tol=1e-6) -> list[str]:
    out = []
    for i, (lo, hi) in enumerate(bounds):
        if w[i] < lo - tol:
            out.append(f"{names[i]} < mínimo {_p(lo, 1)}")
        elif w[i] > hi + tol:
            out.append(f"{names[i]} > máximo {_p(hi, 1)}")
    for g in groups:
        s = w[list(g["idx"])].sum()
        lim = g["limit"]
        if (g["op"] == "≤" and s > lim + tol) or (g["op"] == "≥" and s < lim - tol) \
                or (g["op"] == "=" and abs(s - lim) > tol):
            out.append(f"incumple «{g['label']}»")
    return out


# ---------------------------------------------------------------------------
# Indicadores de una cartera
# ---------------------------------------------------------------------------
def portfolio_stats(w, mu, cov, rf, R=None, k=52) -> dict:
    w = np.asarray(w, float)
    sig = np.sqrt(np.diag(cov))
    vol = float(np.sqrt(max(w @ cov @ w, 0)))
    ret = float(w @ mu)
    corr = cov / np.outer(sig, sig)
    off = np.outer(w, w)
    np.fill_diagonal(off, 0)
    avg_corr = float((off * corr).sum() / off.sum()) if off.sum() > 1e-12 else np.nan
    sortino = None
    if R is not None and len(R) >= 26:
        p = R @ w
        rf_p = (1 + rf) ** (1 / k) - 1
        dd = float(np.sqrt(np.mean(np.minimum(p - rf_p, 0) ** 2)) * np.sqrt(k))
        sortino = (ret - rf) / dd if dd > 0 else None
    inc = w > MIN_W
    return {"ret": ret, "vol": vol, "sharpe": (ret - rf) / vol if vol > 0 else None,
            "ret_vol": ret / vol if vol > 0 else None, "sortino": sortino,
            "dr": float(w @ sig) / vol if vol > 0 else None, "avg_corr": avg_corr,
            "n_assets": int(inc.sum()), "n_eff_w": float(1 / np.sum(w ** 2)), "max_w": float(w.max())}


# ---------------------------------------------------------------------------
# Análisis principal
# ---------------------------------------------------------------------------
def analyze(names, w, mu, cov, rf, R_hist, k, bounds, groups_view, groups_opt, objective,
            optimize_fn=None, n_boot: int = N_BOOT, seed: int = 3) -> dict:
    """
    names: nombres de los activos · w: pesos analizados · mu: E(r) usadas · cov: covarianzas anuales
    usadas en la optimización · rf: tipo sin riesgo del Sharpe · R_hist: rendimientos históricos
    periódicos en EUR (T × n, mismo orden) · k: periodos por año · bounds/groups_*: restricciones
    (groups_view con «=»; groups_opt con «=» desdoblado) · objective: objetivo de la optimización ·
    optimize_fn: quant.optimize (para la reoptimización sin cada activo).
    """
    names = list(names)
    n = len(names)
    w = np.asarray(w, float)
    mu = np.asarray(mu, float)
    cov = np.asarray(cov, float)
    R = np.asarray(R_hist, float)
    sig = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sig, sig)
    full = portfolio_stats(w, mu, cov, rf, R, k)
    inc = np.where(w > MIN_W)[0]
    sw = cov @ w
    vp = full["vol"]

    # ------------------------------------------------------------ por activo
    rows, ex_w = [], {}
    for i in range(n):
        wi = w[i]
        r = {"i": i, "Activo": names[i], "Peso": wi, "E(r)": mu[i], "Volatilidad": sig[i],
             "Contrib. E(r)": wi * mu[i], "Contrib. E(r) %": wi * mu[i] / full["ret"] if abs(full["ret"]) > 1e-12 else np.nan,
             "Cov. con cartera": sw[i], "β con cartera": sw[i] / vp ** 2 if vp > 0 else np.nan,
             "Contrib. marginal riesgo": sw[i] / vp if vp > 0 else np.nan,
             "Contrib. riesgo": wi * sw[i] / vp if vp > 0 else np.nan,
             "Contrib. riesgo %": wi * sw[i] / vp ** 2 if vp > 0 else np.nan}
        others = [j for j in range(n) if j != i]
        wo = w[others]
        r["ρ media ponderada"] = float(wo @ corr[i, others] / wo.sum()) if wo.sum() > 1e-12 else np.nan
        jmax = others[int(np.argmax(corr[i, others]))] if others else None
        r["ρ máxima"] = corr[i, jmax] if jmax is not None else np.nan
        r["con"] = names[jmax] if jmax is not None else "—"
        # Exceso sobre la rentabilidad «exigida» por su riesgo sistemático frente a la cartera:
        # > 0 → aumentar un poco su peso mejoraría el Sharpe; < 0 → reducirlo lo mejoraría.
        r["Exceso s/ exigido"] = (mu[i] - rf) - r["β con cartera"] * (full["ret"] - rf)
        we = _renorm_without(w, i) if wi > MIN_W else None
        if we is not None:
            ex_w[i] = we
            st_ = portfolio_stats(we, mu, cov, rf, R, k)
            ve = st_["vol"]
            r.update({"E(r) resto": st_["ret"], "Cov. con resto": float(cov[i] @ we),
                      "ρ con resto": float(cov[i] @ we) / (sig[i] * ve) if ve > 0 else np.nan,
                      "ΔE(r)": full["ret"] - st_["ret"], "Δσ": vp - ve,
                      "ΔSharpe": (full["sharpe"] or 0) - (st_["sharpe"] or 0),
                      "ΔSortino": (full["sortino"] - st_["sortino"]) if full["sortino"] is not None and st_["sortino"] is not None else np.nan,
                      "ΔDR": (full["dr"] or 0) - (st_["dr"] or 0),
                      "Δρ media": full["avg_corr"] - st_["avg_corr"] if np.isfinite(st_["avg_corr"]) else np.nan,
                      "sin": st_, "Incumple": [v for v in _violations(we, bounds, groups_view, names)
                                               if not v.startswith(f"{names[i]} < mínimo")]})
        else:
            # Activo sin peso: correlación con la cartera tal como está.
            r.update({"E(r) resto": full["ret"], "Cov. con resto": sw[i],
                      "ρ con resto": sw[i] / (sig[i] * vp) if vp > 0 else np.nan,
                      "ΔE(r)": np.nan, "Δσ": np.nan, "ΔSharpe": np.nan, "ΔSortino": np.nan,
                      "ΔDR": np.nan, "Δρ media": np.nan, "sin": None, "Incumple": []})
        r["E(r) − resto"] = mu[i] - r["E(r) resto"]
        rows.append(r)
    A = pd.DataFrame(rows)

    # ------------------------------------------------------------ redundancias
    pairs = []
    for a in range(n):
        for b in range(a + 1, n):
            if corr[a, b] >= MOD_CORR and (w[a] > MIN_W or w[b] > MIN_W):
                p = {"a": a, "b": b, "Activo A": names[a], "Activo B": names[b], "ρ": corr[a, b],
                     "E(r) A": mu[a], "E(r) B": mu[b], "σ A": sig[a], "σ B": sig[b], "Peso A": w[a], "Peso B": w[b]}
                if w[a] > MIN_W and w[b] > MIN_W:
                    s0 = full["sharpe"] or 0
                    p["ΔSharpe A→B"] = s0 - _sharpe(_merge(w, a, b), mu, cov, rf)   # quitar A, su peso a B
                    p["ΔSharpe B→A"] = s0 - _sharpe(_merge(w, b, a), mu, cov, rf)
                    p["Δσ A→B"] = vp - np.sqrt(_merge(w, a, b) @ cov @ _merge(w, a, b))
                    p["Δσ B→A"] = vp - np.sqrt(_merge(w, b, a) @ cov @ _merge(w, b, a))
                pairs.append(p)
    P = pd.DataFrame(pairs)

    # ------------------------------------------------------------ bootstrap (covarianzas)
    boot = _bootstrap(w, mu, sig, corr, rf, R, k, ex_w, P, n_boot, seed)
    for col, key in (("ΔSharpe", "dsharpe"), ("Δσ", "dvol")):
        A[col + " IC90 inf"] = [boot[key][i][0] if i in boot[key] else np.nan for i in range(n)]
        A[col + " IC90 sup"] = [boot[key][i][1] if i in boot[key] else np.nan for i in range(n)]
    A["P(ΔSharpe>0)"] = [boot["prob"].get(i, np.nan) for i in range(n)]

    # ------------------------------------------------------------ sensibilidad a E(r) ± 1 p.p.
    sens = []
    for i in ex_w:
        flips = []
        for d in (-MU_SHIFT, MU_SHIFT):
            m2 = mu.copy()
            m2[i] += d
            flips.append(_sharpe(w, m2, cov, rf) - _sharpe(ex_w[i], m2, cov, rf))
        sens.append({"i": i, "ΔSharpe −1 p.p.": flips[0], "ΔSharpe +1 p.p.": flips[1]})
    S = pd.DataFrame(sens, columns=["i", "ΔSharpe −1 p.p.", "ΔSharpe +1 p.p."]).set_index("i")
    A = A.join(S, on="i")

    # ------------------------------------------------------------ estabilidad por periodos
    stab = _stability(w, R, names, inc)

    # ------------------------------------------------------------ fuentes de riesgo
    ci = corr[np.ix_(inc, inc)] if len(inc) else corr
    n_src, first = _effective_sources(ci)
    full.update({"n_sources": n_src, "first_factor": first,
                 "risk_eff": float(1 / np.nansum(A.loc[inc, "Contrib. riesgo %"] ** 2)) if len(inc) else np.nan,
                 "sharpe_ci": boot["port"]})

    # ------------------------------------------------------------ reoptimización sin cada activo
    reopt = _reoptimize(names, w, mu, cov, rf, bounds, groups_opt, objective, optimize_fn, ex_w, full) \
        if optimize_fn is not None else pd.DataFrame()

    A["Valoración"], A["Motivos"] = zip(*[_classify(r, full, P) for r in A.to_dict("records")])
    res = {"full": full, "assets": A, "pairs": P, "stability": stab, "reopt": reopt, "names": names,
           "weights": w, "rf": rf, "n_boot": n_boot, "k": k, "T": len(R)}
    res["scenarios"] = _scenarios(res, bounds, groups_view)
    res["text"] = _conclusions(res)
    return res


def _bootstrap(w, mu, sig, corr, rf, R, k, ex_w, P, n_boot, seed) -> dict:
    """Remuestrea semanas (bloques) de los rendimientos históricos, re-estima volatilidades y
    correlaciones y traslada su variación a la matriz usada en la optimización (que puede ser la
    editable). Las E(r) se mantienen: su incertidumbre se mide aparte (±1 p.p.)."""
    T, n = R.shape
    out = {"dsharpe": {}, "dvol": {}, "prob": {}, "port": (np.nan, np.nan), "pairs": {}}
    if T < 3 * BLOCK or n < 2:
        return out
    rng = np.random.default_rng(seed)
    sd_h = R.std(axis=0, ddof=1)
    c_h = np.corrcoef(R, rowvar=False)
    nb = int(np.ceil(T / BLOCK))
    ds = {i: [] for i in ex_w}
    dv = {i: [] for i in ex_w}
    pr = {(p["a"], p["b"]): [] for p in P.to_dict("records") if "ΔSharpe A→B" in p} if not P.empty else {}
    sp = []
    for _ in range(n_boot):
        starts = rng.integers(0, T - BLOCK + 1, nb)
        idx = (starts[:, None] + np.arange(BLOCK)).ravel()[:T]
        Rb = R[idx]
        sd_b = Rb.std(axis=0, ddof=1)
        if (sd_b <= 0).any():
            continue
        cb = _psd(np.clip(corr + (np.corrcoef(Rb, rowvar=False) - c_h), -0.999, 0.999)
                  + np.eye(n) * (1 - 0.999))
        np.fill_diagonal(cb, 1.0)
        sb = sig * sd_b / sd_h
        covb = np.outer(sb, sb) * cb
        s_full = _sharpe(w, mu, covb, rf)
        v_full = np.sqrt(w @ covb @ w)
        sp.append(s_full)
        for i, we in ex_w.items():
            ds[i].append(s_full - _sharpe(we, mu, covb, rf))
            dv[i].append(v_full - np.sqrt(we @ covb @ we))
        for (a, b) in pr:
            pr[(a, b)].append((s_full - _sharpe(_merge(w, a, b), mu, covb, rf),
                               s_full - _sharpe(_merge(w, b, a), mu, covb, rf)))
    for i in ex_w:
        if ds[i]:
            out["dsharpe"][i] = tuple(np.percentile(ds[i], [5, 95]))
            out["dvol"][i] = tuple(np.percentile(dv[i], [5, 95]))
            out["prob"][i] = float(np.mean(np.array(ds[i]) > 0))
    if sp:
        out["port"] = tuple(np.percentile(sp, [5, 95]))
    for key, vals in pr.items():
        arr = np.array(vals)
        out["pairs"][key] = (tuple(np.percentile(arr[:, 0], [5, 95])), tuple(np.percentile(arr[:, 1], [5, 95])))
    if not P.empty:
        for col, j in (("A→B", 0), ("B→A", 1)):
            P[f"IC90 {col}"] = [out["pairs"].get((a, b), ((np.nan, np.nan), (np.nan, np.nan)))[j]
                                for a, b in zip(P["a"], P["b"])]
    return out


def _stability(w, R, names, inc) -> pd.DataFrame:
    """Correlación de cada activo con el resto de la cartera en la 1.ª y la 2.ª mitad del periodo."""
    T = len(R)
    if T < 52 or len(inc) < 2:
        return pd.DataFrame()
    halves = (R[: T // 2], R[T // 2:])
    rows = []
    for i in inc:
        we = w.copy()
        we[i] = 0
        we = we / we.sum()
        vals = []
        for H in halves:
            rest = H @ we
            vals.append(float(np.corrcoef(H[:, i], rest)[0, 1]) if rest.std() > 0 else np.nan)
        vol = [float(H[:, i].std(ddof=1)) for H in halves]
        rows.append({"i": i, "Activo": names[i], "ρ con resto (1.ª mitad)": vals[0], "ρ con resto (2.ª mitad)": vals[1],
                     "Cambio": vals[1] - vals[0], "σ 1.ª/2.ª mitad": vol[1] / vol[0] if vol[0] > 0 else np.nan})
    return pd.DataFrame(rows)


def _reoptimize(names, w, mu, cov, rf, bounds, groups_opt, objective, optimize_fn, ex_w, full) -> pd.DataFrame:
    """Segunda comparación (claramente distinta): se elimina el activo y se vuelve a optimizar el
    resto con el mismo objetivo y las mismas restricciones (los grupos pierden ese activo)."""
    obj = objective if objective in ("minvol", "maxret", "maxsharpe") else "maxsharpe"
    base = optimize_fn(mu, cov, obj, bounds, groups_opt, rf)
    rows = []
    for i in ex_w:
        keep = [j for j in range(len(names)) if j != i]
        remap = {j: t for t, j in enumerate(keep)}
        g2 = []
        for g in groups_opt:
            idx = [remap[j] for j in g["idx"] if j != i]
            if idx:
                g2.append(dict(g, idx=idx))
            elif g["op"] == "≥" and g["limit"] > 0:
                g2 = None
                break
        row = {"i": i, "Activo excluido": names[i]}
        if g2 is None:
            row.update({"Factible": False, "Nota": "Una restricción de grupo exige peso a este activo."})
        else:
            r = optimize_fn(mu[keep], cov[np.ix_(keep, keep)], obj, [bounds[j] for j in keep], g2, rf)
            if not r["ok"]:
                row.update({"Factible": False, "Nota": r["message"][:120]})
            else:
                row.update({"Factible": True, "E(r)": r["ret"], "Volatilidad": r["vol"], "Sharpe": r["sharpe"],
                            "ΔSharpe vs óptima completa": (base["sharpe"] if base.get("ok") else full["sharpe"]) - r["sharpe"],
                            "Pesos": ", ".join(f"{names[keep[t]]} {_p(x, 1)}" for t, x in
                                               sorted(enumerate(r["weights"]), key=lambda z: -z[1]) if x > MIN_W),
                            "Nota": ""})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["objective"] = obj
    out.attrs["base_sharpe"] = base["sharpe"] if base.get("ok") else None
    return out


def _scenarios(res, bounds, groups_view) -> pd.DataFrame:
    full, A, names = res["full"], res["assets"], res["names"]
    rows = [{"Escenario": "Cartera completa", "E(r)": full["ret"], "Volatilidad": full["vol"],
             "Sharpe": full["sharpe"], "Sortino": full["sortino"], "E(r)/σ": full["ret_vol"],
             "Ratio de diversificación": full["dr"], "ρ media ponderada": full["avg_corr"],
             "ΔSharpe": 0.0, "IC 90 % ΔSharpe": "—", "Restricciones": "Cumple"}]
    for r in A.to_dict("records"):
        s = r["sin"]
        if s is None:
            continue
        rows.append({"Escenario": f"Sin {r['Activo']}", "E(r)": s["ret"], "Volatilidad": s["vol"], "Sharpe": s["sharpe"],
                     "Sortino": s["sortino"], "E(r)/σ": s["ret_vol"], "Ratio de diversificación": s["dr"],
                     "ρ media ponderada": s["avg_corr"], "ΔSharpe": -r["ΔSharpe"],
                     "IC 90 % ΔSharpe": f"[{_n(-r['ΔSharpe IC90 sup'], 3)} ; {_n(-r['ΔSharpe IC90 inf'], 3)}]",
                     "Restricciones": "Cumple" if not r["Incumple"] else "; ".join(r["Incumple"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Clasificación de cada activo
# ---------------------------------------------------------------------------
def _sig_pos(r):
    return np.isfinite(r["ΔSharpe IC90 inf"]) and r["ΔSharpe IC90 inf"] > 0 and r["ΔSharpe"] >= SHARPE_EPS


def _sig_neg(r):
    return np.isfinite(r["ΔSharpe IC90 sup"]) and r["ΔSharpe IC90 sup"] < 0 and r["ΔSharpe"] <= -SHARPE_EPS


def _flags(r, full, P) -> dict:
    f = {}
    if r["Peso"] <= MIN_W:
        return f
    f["diversifica"] = (np.isfinite(r["ρ con resto"]) and r["ρ con resto"] < LOW_CORR_REST
                        and (r["Δσ"] < -VOL_EPS or r["ΔDR"] > 0.02))
    f["reduce_riesgo"] = np.isfinite(r["Δσ IC90 sup"]) and r["Δσ IC90 sup"] < 0 and r["Δσ"] <= -VOL_EPS
    f["sube_riesgo"] = np.isfinite(r["Δσ IC90 inf"]) and r["Δσ IC90 inf"] > 0 and r["Δσ"] >= VOL_EPS
    f["suma_rent"] = r["ΔE(r)"] >= RET_EPS
    f["resta_rent"] = r["ΔE(r)"] <= -RET_EPS
    f["mejora"] = _sig_pos(r)
    f["empeora"] = _sig_neg(r)
    f["concentra"] = r["Contrib. riesgo %"] >= max(RISK_CONC * r["Peso"], 0.25)
    f["sensible"] = (np.isfinite(r.get("ΔSharpe −1 p.p.", np.nan))
                     and np.sign(r["ΔSharpe −1 p.p."]) != np.sign(r["ΔSharpe +1 p.p."])
                     and abs(r["ΔSharpe"]) >= 0.005)
    red = []
    if not P.empty and "ΔSharpe A→B" in P:
        for p in P.to_dict("records"):
            if p["ρ"] < HIGH_CORR or not np.isfinite(p.get("ΔSharpe A→B", np.nan)):
                continue
            kind, cand, other, _ = _pair_verdict(p)
            if kind != "complementarios" and cand == r["Activo"]:
                red.append((other, kind))
    f["redundante"] = red
    return f


def _pair_verdict(p) -> tuple[str, str, str, float]:
    """Veredicto de una pareja muy correlacionada.
    'fusion_mejora': pasar el peso de uno al otro mejora el Sharpe de forma robusta.
    'redundante': pasarlo apenas cambia el Sharpe. 'complementarios': quitar cualquiera empeora."""
    d_ab, d_ba = p["ΔSharpe A→B"], p["ΔSharpe B→A"]
    if d_ab <= d_ba:
        cand, other, d, key = p["Activo A"], p["Activo B"], d_ab, "A→B"
    else:
        cand, other, d, key = p["Activo B"], p["Activo A"], d_ba, "B→A"
    lo, hi = p.get(f"IC90 {key}", (np.nan, np.nan))
    if d <= -SHARPE_EPS and np.isfinite(hi) and hi < 0:
        return "fusion_mejora", cand, other, d
    if _merge_small(p, key):
        return "redundante", cand, other, d
    return "complementarios", cand, other, d


def _merge_small(p, d) -> bool:
    """Pasar el peso de un activo a su pareja muy correlacionada apenas cambia el Sharpe."""
    lo, hi = p.get(f"IC90 {d}", (np.nan, np.nan))
    return abs(p[f"ΔSharpe {d}"]) < SHARPE_EPS or (np.isfinite(lo) and lo <= 0 <= hi)


def _classify(r, full, P) -> tuple[str, list[str]]:
    if r["Peso"] <= MIN_W:
        why = [f"El optimizador no le asigna peso (≤ {_p(MIN_W, 1)})."]
        if np.isfinite(r["Exceso s/ exigido"]):
            if r["Exceso s/ exigido"] < 0:
                why.append(f"Su E(r) ({_p(r['E(r)'])}) es {_ppa(r['Exceso s/ exigido'])} inferior a la que exigiría su "
                           "riesgo dentro de esta cartera: añadirlo empeoraría el Sharpe.")
            else:
                why.append("Por su riesgo y rentabilidad añadirlo podría mejorar el Sharpe, pero las restricciones o "
                           "el objetivo elegido no lo permiten.")
        why.append(f"Correlación con la cartera: {_n(r['ρ con resto'])}.")
        return "zero", why
    if r["sin"] is None:
        return "neu", ["Es el único activo con peso: la cartera depende por completo de él y no se puede medir su "
                       "efecto por exclusión."]
    f = _flags(r, full, P)
    why = []
    ci = f"IC 90 %: {_n(r['ΔSharpe IC90 inf'], 3)} a {_n(r['ΔSharpe IC90 sup'], 3)}"
    if f["mejora"]:
        why.append(f"Sin él, el Sharpe bajaría de {_n(full['sharpe'], 3)} a {_n(r['sin']['sharpe'], 3)} "
                   f"(Δ {_n(r['ΔSharpe'], 3, True)}; {ci}).")
    elif f["empeora"]:
        why.append(f"Sin él, el Sharpe subiría de {_n(full['sharpe'], 3)} a {_n(r['sin']['sharpe'], 3)} "
                   f"(Δ {_n(r['ΔSharpe'], 3, True)}; {ci}).")
    elif np.isfinite(r["ΔSharpe IC90 inf"]) and (r["ΔSharpe IC90 inf"] > 0 or r["ΔSharpe IC90 sup"] < 0):
        why.append(f"Su efecto en el Sharpe es pequeño aunque estable: sin él pasaría de {_n(full['sharpe'], 3)} a "
                   f"{_n(r['sin']['sharpe'], 3)} (Δ {_n(r['ΔSharpe'], 3, True)}; {ci}).")
    else:
        why.append(f"Su efecto en el Sharpe es pequeño y no concluyente (Δ {_n(r['ΔSharpe'], 3, True)}; {ci}).")
    if f["reduce_riesgo"] or (f["diversifica"] and r["Δσ"] < 0):
        why.append(f"Diversifica y reduce el riesgo: correlación con el resto {_n(r['ρ con resto'])}; sin él la "
                   f"volatilidad pasaría de {_p(full['vol'])} a {_p(r['sin']['vol'])}.")
    elif f["diversifica"]:
        why.append(f"Correlación baja con el resto ({_n(r['ρ con resto'])}): diversifica, pero por su propia volatilidad "
                   f"({_p(r['Volatilidad'], 1)}) sube la de la cartera (sin él sería {_p(r['sin']['vol'])}).")
    elif f["sube_riesgo"]:
        why.append(f"Aumenta el riesgo: sin él la volatilidad bajaría a {_p(r['sin']['vol'])} "
                   f"(correlación con el resto {_n(r['ρ con resto'])}).")
    else:
        why.append(f"Correlación con el resto {_n(r['ρ con resto'])}; su efecto en la volatilidad es pequeño "
                   f"({_pp(r['Δσ'])}).")
    if f["suma_rent"]:
        why.append(f"Aporta {_p(r['Contrib. E(r)'])} de los {_p(full['ret'])} de E(r); sin él la E(r) bajaría "
                   f"{_ppa(r['ΔE(r)'])}")
    elif f["resta_rent"]:
        why.append(f"Su E(r) ({_p(r['E(r)'])}) es inferior a la del resto ({_p(r['E(r) resto'])}): reduce la "
                   f"rentabilidad esperada en {_ppa(r['ΔE(r)'])}"
                   + (", a cambio de menos riesgo." if r["Δσ"] < -VOL_EPS else ""))
    if f["concentra"]:
        why.append(f"Concentra riesgo: {_p(r['Contrib. riesgo %'], 1)} del riesgo total con un peso de {_p(r['Peso'], 1)}.")
    for other, kind in f["redundante"]:
        why.append(f"Muy correlacionado con {other}: pasar su peso a ese activo "
                   + ("mejoraría el Sharpe" if kind == "fusion_mejora" else "apenas cambiaría el Sharpe")
                   + " (posible redundancia).")
    if f["sensible"]:
        why.append("La conclusión cambia si su E(r) varía ±1 p.p.: depende de la estimación de rentabilidad.")
    small = (abs(r["ΔSharpe"]) < SHARPE_EPS and abs(r["Δσ"]) < VOL_EPS and abs(r["ΔE(r)"]) < RET_EPS)
    if f["empeora"]:
        lab = "neg"
    elif f["mejora"] or (f["reduce_riesgo"] and not (np.isfinite(r["ΔSharpe IC90 sup"]) and r["ΔSharpe IC90 sup"] < 0)):
        lab = "pos"
    elif small or (f["redundante"] and not f["mejora"]):
        lab = "low"
    else:
        lab = "neu"
    return lab, why


# ---------------------------------------------------------------------------
# Conclusiones en texto
# ---------------------------------------------------------------------------
def _conclusions(res) -> dict:
    full, A, P, stab, reopt = res["full"], res["assets"], res["pairs"], res["stability"], res["reopt"]
    inc = A[A["Peso"] > MIN_W]
    n_inc = len(inc)
    gen = []
    # Diversificación
    div_txt = (f"Ratio de diversificación {_n(full['dr'])} (la volatilidad de la cartera es un "
               f"{_p(1 - 1 / full['dr'], 0)} menor que la media ponderada de las volatilidades individuales) y "
               f"correlación media ponderada entre activos de {_n(full['avg_corr'])}.") if full["dr"] else ""
    if n_inc == 1:
        gen.append(f"Cartera de un solo activo ({inc['Activo'].iat[0]}): no hay diversificación.")
    elif full["dr"] and full["dr"] >= 1.25 and full["avg_corr"] < 0.5:
        gen.append("Diversificación buena. " + div_txt)
    elif full["dr"] and full["dr"] >= 1.10:
        gen.append("Diversificación moderada. " + div_txt)
    else:
        gen.append("Diversificación limitada. " + div_txt)
    if n_inc >= 3:
        extra = n_inc - full["n_sources"]
        txt = (f"Sus {n_inc} activos equivalen a unas {_n(full['n_sources'], 1)} fuentes de riesgo independientes; "
               f"el primer factor común explica el {_p(full['first_factor'], 0)} de la variación conjunta.")
        if extra >= 2 and full["first_factor"] >= 0.55:
            txt += (" Hay más activos que fuentes de riesgo distintas: añadir activos que se mueven igual no reduce "
                    "mucho el riesgo.")
        gen.append(txt)
    # Concentración
    top = inc.sort_values("Peso", ascending=False)
    rtop = inc.sort_values("Contrib. riesgo %", ascending=False)
    conc = (f"Pesos: el mayor es {top['Activo'].iat[0]} ({_p(top['Peso'].iat[0], 1)}); número efectivo de activos "
            f"por peso {_n(full['n_eff_w'], 1)} de {n_inc}. Riesgo: {rtop['Activo'].iat[0]} aporta el "
            f"{_p(rtop['Contrib. riesgo %'].iat[0], 1)} de la volatilidad total.")
    if top["Peso"].iat[0] >= MAX_W_CONC or rtop["Contrib. riesgo %"].iat[0] >= 0.5:
        gen.append("Concentración elevada. " + conc)
    else:
        gen.append("Concentración moderada. " + conc)
    ci = full["sharpe_ci"]
    gen.append(f"Rentabilidad-riesgo: E(r) estimada {_p(full['ret'])}, volatilidad {_p(full['vol'])}, Sharpe "
               f"{_n(full['sharpe'], 2)}" + (f" (IC 90 % por remuestreo: {_n(ci[0], 2)} a {_n(ci[1], 2)})"
                                            if np.isfinite(ci[0]) else "")
               + (f", Sortino {_n(full['sortino'], 2)}" if full["sortino"] is not None else "") + ".")
    n_pos = int((inc["Valoración"] == "pos").sum())
    n_neg = int((inc["Valoración"] == "neg").sum())
    n_low = int((inc["Valoración"] == "low").sum())
    if n_inc == 1:
        gen.append("La composición no está diversificada: todo el riesgo depende de un activo.")
    elif n_neg == 0 and n_low == 0 and not (top["Peso"].iat[0] >= MAX_W_CONC):
        gen.append("En conjunto, la composición parece estadísticamente equilibrada.")
    elif n_neg == 0:
        gen.append("En conjunto, la composición es razonable, con algún punto a revisar (ver abajo).")
    else:
        gen.append("La composición tiene activos que empeoran sus características: conviene revisarla.")

    # Activos
    per = [{"Activo": r["Activo"], "Valoración": r["Valoración"], "Motivos": r["Motivos"],
            "Peso": r["Peso"]} for r in A.sort_values("Peso", ascending=False).to_dict("records")]
    red_pairs = []
    if not P.empty:
        for p in P[P["ρ"] >= HIGH_CORR].to_dict("records"):
            if not np.isfinite(p.get("ΔSharpe A→B", np.nan)):
                continue
            kind, cand, other, dlt = _pair_verdict(p)
            head = f"{p['Activo A']} y {p['Activo B']} (ρ = {_n(p['ρ'])}): "
            if kind == "fusion_mejora":
                red_pairs.append(head + f"pasar el peso de {cand} a {other} subiría el Sharpe en {_n(-dlt, 3)}. "
                                 f"{cand} duplica la exposición de {other} con peor relación rentabilidad-riesgo "
                                 "(posible redundancia).")
            elif kind == "redundante":
                red_pairs.append(head + f"pasar el peso de {cand} a {other} cambiaría el Sharpe solo en "
                                 f"{_n(-dlt, 3, True)}. Mantener ambos aporta poca diversificación adicional "
                                 "(posible redundancia).")
            else:
                red_pairs.append(head + "pese a la correlación alta, mantener ambos mejora la cartera: pasar el peso "
                                 f"de uno al otro costaría al menos {_n(dlt, 3)} de Sharpe.")

    # Recomendación
    rec = []
    neg = inc[inc["Valoración"] == "neg"]["Activo"].tolist()
    low = inc[inc["Valoración"] == "low"]["Activo"].tolist()
    if neg:
        rec.append(f"Revisar {_list(neg)}: los datos indican que su presencia empeora la relación rentabilidad-riesgo "
                   "y la diferencia es robusta al remuestreo.")
    if low:
        rec.append(f"{_list(low)} {'tiene' if len(low) == 1 else 'tienen'} una aportación marginal reducida: "
                   "podría{} eliminarse o sustituirse sin cambiar mucho la cartera.".format("" if len(low) == 1 else "n"))
    if any("posible redundancia" in t for t in red_pairs):
        rec.append("Hay activos que duplican exposición; conviene estudiar si mantener ambos se justifica por otros "
                   "motivos (coste, liquidez, fiscalidad).")
    if top["Peso"].iat[0] >= MAX_W_CONC or rtop["Contrib. riesgo %"].iat[0] >= 0.5:
        rec.append(f"Vigilar la concentración en {rtop['Activo'].iat[0] if rtop['Contrib. riesgo %'].iat[0] >= 0.5 else top['Activo'].iat[0]}.")
    better, weak = [], []
    for r in A.to_dict("records"):
        s = r["sin"]
        if s is not None and r["ΔSharpe"] < -SHARPE_EPS and not r["Incumple"]:
            (better if _sig_neg(r) else weak).append(f"sin {r['Activo']} (Sharpe {_n(s['sharpe'], 3)})")
    if better:
        rec.append("Con los pesos de los demás renormalizados, la cartera mejoraría " + _list(better) + ".")
    if weak:
        rec.append("La cartera podría mejorar algo " + _list(weak) + ", pero la diferencia no es robusta al "
                   "remuestreo: no es concluyente.")
    if not reopt.empty and "Factible" in reopt:
        ok = reopt[reopt["Factible"] == True]  # noqa: E712
        d = ok["ΔSharpe vs óptima completa"] if len(ok) else pd.Series(dtype=float)
        up = ok[d < -0.005]["Activo excluido"].tolist() if len(ok) else []
        near = ok[d.abs() <= 0.005]["Activo excluido"].tolist() if len(ok) else []
        if up:
            rec.append(f"Si se vuelve a optimizar sin {_list(up)}, el Sharpe óptimo sube (normalmente porque deja de "
                       "pesar una restricción de peso mínimo): su inclusión obligatoria tiene un coste.")
        if near:
            rec.append(f"Si se vuelve a optimizar sin {_list(near)}, el Sharpe óptimo apenas cambia (≤ 0,005): su "
                       "exposición puede replicarse con los demás activos.")
    if not rec:
        rec.append("La composición es estadísticamente razonable: todos los activos con peso aportan algo medible y no "
                   "se detectan redundancias claras.")
    # Advertencias de robustez
    warn = ["Las E(r) son estimaciones (CAPM o editadas), no rentabilidades futuras garantizadas; volatilidades y "
            "correlaciones proceden del histórico elegido."]
    sens = [r["Activo"] for r in inc.to_dict("records") if any("±1 p.p." in m for m in r["Motivos"])]
    if sens:
        warn.append(f"Las conclusiones sobre {_list(sens)} cambian con ±1 p.p. en su E(r): son frágiles.")
    if not stab.empty:
        unst = stab[stab["Cambio"].abs() >= STAB_CORR]["Activo"].tolist()
        if unst:
            warn.append(f"La correlación de {_list(unst)} con el resto cambia mucho entre la primera y la segunda mitad "
                        "del periodo: el resultado depende del periodo histórico elegido.")
    if any(len(x) for x in A["Incumple"]):
        warn.append("Al excluir un activo sin reoptimizar, los pesos renormalizados de algunos escenarios incumplen "
                    "las restricciones (ver «Escenarios»): esos escenarios miden el efecto del activo, no son "
                    "carteras admisibles.")
    if res["T"] < 156 and res["k"] == 52:
        warn.append("Menos de tres años de datos semanales: las estimaciones son poco precisas.")
    return {"general": gen, "assets": per, "pairs": red_pairs, "rec": rec, "warn": warn}