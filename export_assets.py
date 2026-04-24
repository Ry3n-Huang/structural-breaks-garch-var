"""
Export key figures and tables from the same analysis pipeline as `topic3_analysis.ipynb`.

Run from the project root (or anywhere): `python export_assets.py`

Outputs:
  - figures/*.png  — high-resolution PNGs (default 300 DPI)
  - tables/*.csv     — result tables

This script copies the notebook's logic verbatim (no deliberate changes to estimation).
Minor numerical differences vs. a notebook run are possible across Python/arch/statsmodels
versions or BLAS libraries; the notebook is the reference if results diverge.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import het_arch

# --- paths (script lives in project root) ---
BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
TABLE_DIR = BASE_DIR / "tables"

# Match notebook
plt.rcParams.update({"figure.dpi": 120, "font.size": 10})
FIG_DPI = 300
TEST_START = "2023-01-01"
REFIT_EVERY = 5
REP = ["SP500", "AAPL", "JPM", "XOM", "JNJ"]
ASSETS = ["SP500", "AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE"]
SECTORS = {
    "SP500": "Index",
    "AAPL": "Tech",
    "MSFT": "Tech",
    "JPM": "Fin",
    "BAC": "Fin",
    "XOM": "Energy",
    "CVX": "Energy",
    "JNJ": "Health",
    "PFE": "Health",
}

warnings.filterwarnings("ignore")


def _ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def _save_fig(name: str) -> None:
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    stocks = pd.read_csv(BASE_DIR / "crsp_stocks_daily.csv", parse_dates=["DlyCalDt"])
    sp500 = pd.read_csv(BASE_DIR / "crsp_sp500_daily.csv", parse_dates=["DlyCalDt"])

    stock_ret = stocks.pivot(index="DlyCalDt", columns="Ticker", values="DlyRet")
    stock_prc = stocks.pivot(index="DlyCalDt", columns="Ticker", values="DlyPrc").abs()
    sp_ret = sp500.set_index("DlyCalDt")["DlyTotRet"].rename("SP500")
    sp_prc = sp500.set_index("DlyCalDt")["DlyPrcInd"].rename("SP500")

    prices = stock_prc.join(sp_prc, how="inner")
    ret_simple = stock_ret.join(sp_ret, how="inner")

    log_ret = (np.log(1 + ret_simple) * 100).dropna()
    log_ret = log_ret[ASSETS]
    prices = prices[ASSETS]
    return prices, log_ret


def icss_detect(sq, min_seg=252):
    """
    ICSS algorithm (Inclan & Tiao 1994) with refinement step.
    Detects multiple variance change points in squared returns.
    min_seg=252 (~1 year) to focus on major regime shifts.
    Uses 1% critical value (1.628) for conservative detection.
    """
    CV = 1.628  # 1% critical value (more conservative)
    a = np.asarray(sq, dtype=float)
    T = len(a)

    def _find(data):
        n = len(data)
        if n < min_seg:
            return None
        C = np.cumsum(data)
        CT = C[-1]
        if CT <= 0:
            return None
        k = np.arange(1, n + 1)
        D = np.abs(C / CT - k / n) * np.sqrt(n / 2)
        idx = np.argmax(D)
        return idx if D[idx] > CV else None

    breaks = set()
    queue = [(0, T)]
    while queue:
        s, e = queue.pop(0)
        bp = _find(a[s:e])
        if bp is not None:
            ab = s + bp
            breaks.add(ab)
            if ab - s >= min_seg:
                queue.append((s, ab))
            if e - ab >= min_seg:
                queue.append((ab, e))

    if len(breaks) <= 1:
        return sorted(breaks)
    blist = sorted(breaks)
    confirmed = []
    boundaries = [0] + blist + [T]
    for j in range(1, len(boundaries) - 1):
        left = boundaries[j - 1]
        right = boundaries[j + 1]
        seg = a[left:right]
        bp = _find(seg)
        if bp is not None:
            confirmed.append(left + bp)
    return sorted(set(confirmed))


def var_series(res, alpha):
    """1-day VaR from fitted GARCH with Student-t."""
    mu = res.params["mu"]
    nu = res.params["nu"]
    sigma = res.conditional_volatility
    q = stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)
    return mu + sigma * q


def kupiec(ret, var, alpha):
    """Kupiec (1995) unconditional coverage test."""
    common = ret.index.intersection(var.index)
    r, v = ret.loc[common], var.loc[common]
    hit = r < v
    N, T = int(hit.sum()), len(hit)
    p_hat = N / T if T > 0 else 0
    if N == 0 or N == T:
        return N, T, p_hat, np.nan, np.nan
    LR = -2 * (
        N * np.log(alpha)
        + (T - N) * np.log(1 - alpha)
        - N * np.log(p_hat)
        - (T - N) * np.log(1 - p_hat)
    )
    pv = 1 - stats.chi2.cdf(LR, 1)
    return N, T, p_hat, LR, pv


def main() -> None:
    _ensure_dirs()

    prices, log_ret = load_data()

    sample = pd.DataFrame(
        {
            "start_date": [str(log_ret.index[0].date())],
            "end_date": [str(log_ret.index[-1].date())],
            "n_obs": [len(log_ret)],
            "n_assets": [len(ASSETS)],
        }
    )
    sample.to_csv(TABLE_DIR / "sample_info.csv", index=False)

    desc = pd.DataFrame(
        {
            "Mean": log_ret.mean(),
            "Std Dev": log_ret.std(),
            "Skewness": log_ret.skew(),
            "Excess Kurt": log_ret.kurtosis(),
            "Min": log_ret.min(),
            "Max": log_ret.max(),
        }
    )
    desc.index.name = "Asset"
    desc.round(4).to_csv(TABLE_DIR / "descriptive_statistics.csv")

    rows = []
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        jb = stats.jarque_bera(r)
        arch = het_arch(r - r.mean(), nlags=10)
        rows.append(
            {
                "Asset": asset,
                "JB Stat": round(jb[0], 1),
                "JB p-val": f"{jb[1]:.4f}",
                "ARCH-LM Stat": round(arch[0], 1),
                "ARCH-LM p-val": f"{arch[1]:.4f}",
            }
        )
    pd.DataFrame(rows).set_index("Asset").to_csv(TABLE_DIR / "jarque_bera_arch_lm.csv")

    # --- ICSS ---
    break_results: dict = {}
    summary_rows = []
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        bp = icss_detect(r.values**2)
        dates = [r.index[i] for i in bp]
        break_results[asset] = {"idx": bp, "dates": dates}
        tag = ", ".join(d.strftime("%Y-%m-%d") for d in dates) if dates else "none"
        summary_rows.append(
            {
                "Asset": asset,
                "Sector": SECTORS[asset],
                "n_breaks": len(dates),
                "break_dates": tag,
            }
        )
    pd.DataFrame(summary_rows).to_csv(TABLE_DIR / "icss_breaks_by_asset.csv", index=False)

    b_rows = []
    for asset in ASSETS:
        for d in break_results[asset]["dates"]:
            b_rows.append(
                {
                    "Asset": asset,
                    "Sector": SECTORS[asset],
                    "Break Date": d.strftime("%Y-%m-%d"),
                }
            )
    break_tbl = pd.DataFrame(b_rows)
    if len(break_tbl):
        break_tbl.sort_values("Break Date").reset_index(drop=True).to_csv(
            TABLE_DIR / "icss_breaks_all.csv", index=False
        )

    # --- GARCH / GJR ---
    garch_res: dict = {}
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        bp = break_results[asset]["idx"]
        last_bp = bp[-1] if bp else None
        garch_res[asset] = {}
        for label, o in [("GARCH", 0), ("GJR", 1)]:
            am = arch_model(
                r, mean="Constant", vol="Garch", p=1, o=o, q=1, dist="t"
            )
            garch_res[asset][f"{label}_full"] = am.fit(disp="off")
            if last_bp is not None and len(r) - last_bp >= 100:
                r_post = r.iloc[last_bp:]
                am2 = arch_model(
                    r_post, mean="Constant", vol="Garch", p=1, o=o, q=1, dist="t"
                )
                garch_res[asset][f"{label}_break"] = am2.fit(disp="off")

    rows = []
    for asset in ASSETS:
        for key, res in garch_res[asset].items():
            _label, sample = key.rsplit("_", 1)
            p = res.params
            has_g = "gamma[1]" in p.index
            alpha1 = p["alpha[1]"]
            beta1 = p["beta[1]"]
            gamma1 = p["gamma[1]"] if has_g else 0.0
            rows.append(
                {
                    "Asset": asset,
                    "Model": "GJR-GARCH" if has_g else "GARCH",
                    "Sample": "Full" if sample == "full" else "Post-break",
                    "omega": p["omega"],
                    "alpha": alpha1,
                    "gamma": gamma1 if has_g else np.nan,
                    "beta": beta1,
                    "Persist": alpha1 + beta1 + 0.5 * gamma1,
                    "nu": p["nu"],
                    "Nobs": int(res.nobs),
                }
            )
    param_df = pd.DataFrame(rows).round(4)
    param_df.to_csv(TABLE_DIR / "garch_parameter_estimates.csv", index=False)

    # --- Figures: prices, returns+vol, ACF, rolling var breaks, cond vol GJR, VaR, MSE, OOS, timeline ---
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for i, asset in enumerate(ASSETS):
        ax = axes[i // 3, i % 3]
        ax.plot(prices.index, prices[asset], lw=0.6)
        ax.set_title(f"{asset} ({SECTORS[asset]})", fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Daily Prices (2015–2025)", fontsize=13)
    _save_fig("01_daily_prices.png")

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for i, asset in enumerate(ASSETS):
        ax = axes[i // 3, i % 3]
        ax.plot(log_ret.index, log_ret[asset], lw=0.25, alpha=0.6, color="steelblue")
        roll = log_ret[asset].rolling(60).std()
        ax2 = ax.twinx()
        ax2.plot(log_ret.index, roll, color="red", lw=0.7, alpha=0.7)
        ax2.tick_params(axis="y", labelcolor="red", labelsize=7)
        ax.set_title(f"{asset}", fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Log Returns (%) and 60-day Rolling Volatility (red)", fontsize=13)
    _save_fig("02_log_returns_and_60d_rolling_vol.png")

    fig, axes = plt.subplots(5, 2, figsize=(12, 14))
    for i, asset in enumerate(REP):
        r = log_ret[asset].dropna()
        plot_acf(
            r, ax=axes[i, 0], lags=30, title=f"{asset} — Returns", zero=False
        )
        plot_acf(
            r**2,
            ax=axes[i, 1],
            lags=30,
            title=f"{asset} — Squared Ret",
            zero=False,
        )
    _save_fig("03_acf_returns_and_squared_returns.png")

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    for i, asset in enumerate(ASSETS):
        ax = axes[i // 3, i % 3]
        rv = log_ret[asset].rolling(60).var()
        ax.plot(rv.index, rv, lw=0.6, color="steelblue")
        for d in break_results[asset]["dates"]:
            ax.axvline(d, color="red", ls="--", lw=0.9)
        ax.set_title(f"{asset} ({SECTORS[asset]})", fontsize=10)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(
        "60-day Rolling Variance with Structural Breaks (red dashed)", fontsize=13
    )
    _save_fig("04_rolling_variance_with_icss_breaks.png")

    fig, axes = plt.subplots(len(REP), 1, figsize=(14, 3 * len(REP)))
    for i, asset in enumerate(REP):
        ax = axes[i]
        cv = garch_res[asset]["GJR_full"].conditional_volatility
        ax.plot(cv.index, cv, lw=0.6, label="Full sample")
        if "GJR_break" in garch_res[asset]:
            cvb = garch_res[asset]["GJR_break"].conditional_volatility
            ax.plot(cvb.index, cvb, lw=0.6, label="Post-break")
        for d in break_results[asset]["dates"]:
            ax.axvline(d, color="gray", ls=":", lw=0.6)
        ax.set_title(
            f"{asset} — GJR-GARCH(1,1)-t  Conditional Volatility (%)", fontsize=10
        )
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save_fig("05_gjr_conditional_volatility_full_vs_postbreak.png")

    # VaR
    var_rows = []
    var_models = {}
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        r_test = r.loc[TEST_START:]
        if len(r_test) < 50:
            continue
        res_naive = garch_res[asset]["GJR_full"]
        bp_dates = break_results[asset]["dates"]
        bp_before = [d for d in bp_dates if d < pd.Timestamp(TEST_START)]
        res_ba = None
        if bp_before:
            last_bp = bp_before[-1]
            r_regime = r.loc[last_bp:]
            am_ba = arch_model(
                r_regime, mean="Constant", vol="Garch", p=1, o=1, q=1, dist="t"
            )
            res_ba = am_ba.fit(disp="off")
        var_models[asset] = {"naive": res_naive, "break": res_ba}
        for alpha in [0.01, 0.05, 0.10]:
            v_n = var_series(res_naive, alpha)
            N, T, rate, LR, pv = kupiec(r_test, v_n, alpha)
            var_rows.append(
                dict(
                    Asset=asset,
                    Level=f"{alpha:.0%}",
                    Model="Naive",
                    Violations=N,
                    Days=T,
                    Rate=round(rate, 4),
                    Kupiec_LR=round(LR, 2) if np.isfinite(LR) else "-",
                    p_value=round(pv, 4) if np.isfinite(pv) else "-",
                )
            )
            if res_ba is not None:
                v_b = var_series(res_ba, alpha)
                N2, T2, rate2, LR2, pv2 = kupiec(r_test, v_b, alpha)
                var_rows.append(
                    dict(
                        Asset=asset,
                        Level=f"{alpha:.0%}",
                        Model="Break-aware",
                        Violations=N2,
                        Days=T2,
                        Rate=round(rate2, 4),
                        Kupiec_LR=round(LR2, 2) if np.isfinite(LR2) else "-",
                        p_value=round(pv2, 4) if np.isfinite(pv2) else "-",
                    )
                )
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(TABLE_DIR / "var_kupiec_backtest_2023_onward.csv", index=False)

    fig, axes = plt.subplots(len(REP), 1, figsize=(14, 3.2 * len(REP)))
    for i, asset in enumerate(REP):
        ax = axes[i]
        r = log_ret[asset].dropna()
        r_test = r.loc[TEST_START:]
        res_n = var_models[asset]["naive"]
        v10 = var_series(res_n, 0.10)
        v5 = var_series(res_n, 0.05)
        v1 = var_series(res_n, 0.01)
        v10t = v10.reindex(r_test.index).dropna()
        v5t = v5.reindex(r_test.index).dropna()
        v1t = v1.reindex(r_test.index).dropna()
        rt = r_test.reindex(v5t.index)
        ax.plot(rt.index, rt, lw=0.3, alpha=0.5, color="gray")
        ax.plot(v10t.index, v10t, lw=0.7, color="green", label="10% VaR")
        ax.plot(v5t.index, v5t, lw=0.7, color="orange", label="5% VaR")
        ax.plot(v1t.index, v1t, lw=0.7, color="red", label="1% VaR")
        hit10 = rt[rt < v10t]
        hit5 = rt[rt < v5t]
        hit1 = rt[rt < v1t]
        ax.scatter(hit10.index, hit10, s=3, color="green", zorder=5)
        ax.scatter(hit5.index, hit5, s=4, color="orange", zorder=5)
        ax.scatter(hit1.index, hit1, s=6, color="red", zorder=5)
        ax.set_title(
            f"{asset} — Returns vs Naive VaR (Test: {TEST_START}+)", fontsize=10
        )
        ax.legend(fontsize=8, loc="lower left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save_fig("06_var_violations_naive_2023_onward.png")

    # MSE
    mse_rows = []
    seg_results = {}
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        bp = break_results[asset]["idx"]
        target = r.values**2
        res_full = garch_res[asset]["GJR_full"]
        h_full = res_full.conditional_volatility.values**2
        mse_full = np.mean((target - h_full) ** 2)
        if not bp:
            mse_rows.append(
                {
                    "Asset": asset,
                    "Sector": SECTORS[asset],
                    "Breaks": 0,
                    "MSE (Full-sample)": mse_full,
                    "MSE (Break-aware)": mse_full,
                    "Reduction (%)": 0.0,
                }
            )
            continue
        boundaries = [0] + list(bp) + [len(r)]
        h_segments = []
        for j in range(len(boundaries) - 1):
            start, end = boundaries[j], boundaries[j + 1]
            seg = r.iloc[start:end]
            if len(seg) < 100:
                h_seg = pd.Series(h_full[start:end], index=seg.index)
            else:
                am = arch_model(
                    seg, mean="Constant", vol="Garch", p=1, o=1, q=1, dist="t"
                )
                res_seg = am.fit(disp="off")
                h_seg = res_seg.conditional_volatility**2
            h_segments.append(h_seg)
        h_break = pd.concat(h_segments)
        seg_results[asset] = h_break
        mse_break = np.mean((target - h_break.values) ** 2)
        reduction = (mse_full - mse_break) / mse_full * 100
        mse_rows.append(
            {
                "Asset": asset,
                "Sector": SECTORS[asset],
                "Breaks": len(bp),
                "MSE (Full-sample)": mse_full,
                "MSE (Break-aware)": mse_break,
                "Reduction (%)": round(reduction, 1),
            }
        )
    mse_df = pd.DataFrame(mse_rows)
    mse_df["MSE (Full-sample)"] = mse_df["MSE (Full-sample)"].round(4)
    mse_df["MSE (Break-aware)"] = mse_df["MSE (Break-aware)"].round(4)
    mse_df.to_csv(TABLE_DIR / "in_sample_mse_full_vs_breakaware.csv", index=False)

    plot_df = mse_df[mse_df["Breaks"] > 0].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(plot_df))
    w = 0.35
    ax.bar(
        x - w / 2,
        plot_df["MSE (Full-sample)"],
        w,
        label="Full-sample (naive)",
        color="salmon",
    )
    ax.bar(
        x + w / 2,
        plot_df["MSE (Break-aware)"],
        w,
        label="Break-aware (segmented)",
        color="steelblue",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Asset"], fontsize=10)
    ax.set_ylabel("MSE")
    ax.set_title(
        "Variance Forecast MSE: Full-sample vs Break-aware Model", fontsize=12
    )
    ax.legend(fontsize=10)
    for idx, (_, row) in enumerate(plot_df.iterrows()):
        pct = row["Reduction (%)"]
        y_pos = max(row["MSE (Full-sample)"], row["MSE (Break-aware)"]) * 1.05
        color = "green" if pct > 0 else "red"
        label = f"↓{pct:.1f}%" if pct > 0 else f"↑{abs(pct):.1f}%"
        ax.text(idx, y_pos, label, ha="center", fontsize=9, fontweight="bold", color=color)
    _save_fig("07_in_sample_mse_bars.png")

    dm_insample = []
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        target = r.values**2
        h_full = garch_res[asset]["GJR_full"].conditional_volatility.values**2
        if asset not in seg_results:
            continue
        h_seg = seg_results[asset].values
        e_full = (target - h_full) ** 2
        e_seg = (target - h_seg) ** 2
        d = e_full - e_seg
        Tn = len(d)
        d_bar = np.mean(d)
        dm_stat = d_bar / np.sqrt(np.var(d, ddof=1) / Tn)
        dm_pval = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        sig = (
            "***"
            if dm_pval < 0.01
            else "**"
            if dm_pval < 0.05
            else "*"
            if dm_pval < 0.10
            else ""
        )
        dm_insample.append(
            {
                "Asset": asset,
                "MSE Reduction (%)": mse_df.loc[
                    mse_df["Asset"] == asset, "Reduction (%)"
                ].values[0],
                "DM Stat": round(dm_stat, 3),
                "p-value": round(dm_pval, 4),
                "Sig": sig,
            }
        )
    pd.DataFrame(dm_insample).to_csv(
        TABLE_DIR / "diebold_mariano_in_sample_mse.csv", index=False
    )

    fig, axes = plt.subplots(len(REP), 1, figsize=(14, 3 * len(REP)))
    for i, asset in enumerate(REP):
        ax = axes[i]
        cv_full = garch_res[asset]["GJR_full"].conditional_volatility
        ax.plot(cv_full.index, cv_full, lw=0.6, label="Full sample", alpha=0.7)
        if asset in seg_results:
            cv_seg = np.sqrt(seg_results[asset])
            ax.plot(
                cv_seg.index, cv_seg, lw=0.6, label="Break-aware (segmented)", alpha=0.7
            )
        for d in break_results[asset]["dates"]:
            ax.axvline(d, color="red", ls="--", lw=0.8, alpha=0.5)
        ax.set_title(
            f"{asset} — Conditional Volatility: Full vs Segmented (%)", fontsize=10
        )
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _save_fig("08_conditional_volatility_full_vs_segmented.png")

    # OOS
    oos_rows = []
    oos_forecasts = {}
    for asset in ASSETS:
        r = log_ret[asset].dropna()
        test_mask = r.index >= TEST_START
        test_idx = r.index[test_mask]
        if len(test_idx) < 50:
            continue
        T_test = len(test_idx)
        h_naive = np.zeros(T_test)
        h_break = np.zeros(T_test)
        params_naive = None
        params_break = None
        h_prev_n = None
        h_prev_b = None
        for i, dt in enumerate(test_idx):
            if i % REFIT_EVERY == 0:
                r_train = r.loc[:dt].iloc[:-1]
                am_n = arch_model(
                    r_train, mean="Constant", vol="Garch", p=1, o=1, q=1, dist="t"
                )
                res_n = am_n.fit(disp="off")
                params_naive = res_n.params
                h_prev_n = res_n.conditional_volatility.iloc[-1] ** 2
                bp_rt = icss_detect(r_train.values**2)
                if bp_rt:
                    last_bp_idx = bp_rt[-1]
                    r_regime = r_train.iloc[last_bp_idx:]
                    if len(r_regime) >= 100:
                        am_b = arch_model(
                            r_regime,
                            mean="Constant",
                            vol="Garch",
                            p=1,
                            o=1,
                            q=1,
                            dist="t",
                        )
                        res_b = am_b.fit(disp="off")
                        params_break = res_b.params
                        h_prev_b = res_b.conditional_volatility.iloc[-1] ** 2
                    else:
                        params_break = params_naive
                        h_prev_b = h_prev_n
                else:
                    params_break = params_naive
                    h_prev_b = h_prev_n
            if i == 0:
                r_prev = r.loc[:dt].iloc[-2]
            else:
                r_prev = r.loc[test_idx[i - 1]]
            shock = r_prev**2
            lev = shock * (r_prev < 0)
            h_naive[i] = (
                params_naive["omega"]
                + params_naive["alpha[1]"] * shock
                + params_naive.get("gamma[1]", 0) * lev
                + params_naive["beta[1]"] * h_prev_n
            )
            h_naive[i] = max(h_naive[i], 1e-8)
            h_prev_n = h_naive[i]
            h_break[i] = (
                params_break["omega"]
                + params_break["alpha[1]"] * shock
                + params_break.get("gamma[1]", 0) * lev
                + params_break["beta[1]"] * h_prev_b
            )
            h_break[i] = max(h_break[i], 1e-8)
            h_prev_b = h_break[i]
        target = r.loc[test_idx].values**2
        mse_naive = np.mean((target - h_naive) ** 2)
        mse_break = np.mean((target - h_break) ** 2)
        e_naive = (target - h_naive) ** 2
        e_break = (target - h_break) ** 2
        d = e_naive - e_break
        d_bar = np.mean(d)
        dm_stat = d_bar / np.sqrt(np.var(d, ddof=1) / len(d))
        dm_pval = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
        sig = (
            "***"
            if dm_pval < 0.01
            else "**"
            if dm_pval < 0.05
            else "*"
            if dm_pval < 0.10
            else ""
        )
        h_n_series = pd.Series(h_naive, index=test_idx)
        h_b_series = pd.Series(h_break, index=test_idx)
        oos_forecasts[asset] = {
            "naive": h_n_series,
            "break": h_b_series,
            "target": pd.Series(target, index=test_idx),
        }
        same_model = np.allclose(h_naive, h_break)
        reduction = (mse_naive - mse_break) / mse_naive * 100 if not same_model else 0.0
        oos_rows.append(
            {
                "Asset": asset,
                "Sector": SECTORS[asset],
                "Test Days": T_test,
                "Refits": T_test // REFIT_EVERY + 1,
                "MSE (Naive)": round(mse_naive, 4),
                "MSE (Break-aware)": round(mse_break, 4),
                "Reduction (%)": round(reduction, 1),
                "DM Stat": round(dm_stat, 3),
                "DM p-val": round(dm_pval, 4),
                "Sig": sig,
            }
        )
    oos_df = pd.DataFrame(oos_rows)
    oos_df.to_csv(
        TABLE_DIR / "out_of_sample_expanding_window_2023_onward.csv", index=False
    )

    oos_plot = oos_df[
        oos_df["MSE (Naive)"] != oos_df["MSE (Break-aware)"]
    ].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(oos_plot))
    w = 0.35
    ax.bar(
        x - w / 2,
        oos_plot["MSE (Naive)"],
        w,
        label="Naive (full training)",
        color="salmon",
    )
    ax.bar(
        x + w / 2,
        oos_plot["MSE (Break-aware)"],
        w,
        label="Break-aware (post-break training)",
        color="steelblue",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(oos_plot["Asset"], fontsize=10)
    ax.set_ylabel("MSE")
    ax.set_title("Out-of-Sample Variance Forecast MSE (2023 onward)", fontsize=12)
    ax.legend(fontsize=10)
    for idx, (_, row) in enumerate(oos_plot.iterrows()):
        pct = row["Reduction (%)"]
        y_pos = max(row["MSE (Naive)"], row["MSE (Break-aware)"]) * 1.05
        color = "green" if pct > 0 else "red"
        label = f"↓{pct:.1f}%" if pct > 0 else f"↑{abs(pct):.1f}%"
        ax.text(idx, y_pos, label, ha="center", fontsize=9, fontweight="bold", color=color)
    _save_fig("09_out_of_sample_mse_bars_2023_onward.png")

    fig, axes = plt.subplots(len(REP), 1, figsize=(14, 3.2 * len(REP)))
    for i, asset in enumerate(REP):
        ax = axes[i]
        if asset not in oos_forecasts:
            continue
        data = oos_forecasts[asset]
        realized = data["target"]
        h_n = data["naive"]
        h_b = data["break"]
        ax.plot(
            realized.index,
            realized,
            lw=0.3,
            alpha=0.4,
            color="gray",
            label="Realized $r_t^2$",
        )
        ax.plot(h_n.index, h_n, lw=0.7, color="salmon", label="Naive forecast")
        if not h_b.equals(h_n):
            ax.plot(
                h_b.index, h_b, lw=0.7, color="steelblue", label="Break-aware forecast"
            )
        ax.set_title(
            f"{asset} — One-Step-Ahead Variance Forecast (Out-of-Sample, 2023+)",
            fontsize=10,
        )
        ax.legend(fontsize=8)
        ax.set_ylabel("$r_t^2$ / $h_t$")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _save_fig("10_oos_variance_forecast_vs_realized_2023_onward.png")

    fig, ax = plt.subplots(figsize=(14, 4.5))
    for i, asset in enumerate(ASSETS):
        for d in break_results[asset]["dates"]:
            ax.plot(d, i, "D", color="crimson", markersize=7)
    ax.set_yticks(range(len(ASSETS)))
    ax.set_yticklabels(ASSETS)
    ax.set_title("Structural Break Dates Across Assets", fontsize=12)
    events = {
        "COVID-19": "2020-03-01",
        "Fed Rate Hikes": "2022-03-01",
        "SVB Crisis": "2023-03-01",
    }
    for lbl, dt in events.items():
        ax.axvline(pd.Timestamp(dt), color="dodgerblue", ls=":", lw=1)
        ax.text(
            pd.Timestamp(dt),
            len(ASSETS) - 0.3,
            lbl,
            fontsize=8,
            color="dodgerblue",
            ha="center",
        )
    ax.grid(axis="x", alpha=0.3)
    _save_fig("11_structural_break_timeline.png")

    # Cross-sector GJR comparison (notebook cell 38)
    crow = []
    for asset in ASSETS:
        for stype in ["full", "break"]:
            key = f"GJR_{stype}"
            if key not in garch_res[asset]:
                continue
            p = garch_res[asset][key].params
            crow.append(
                {
                    "Asset": asset,
                    "Sector": SECTORS[asset],
                    "Sample": "Full" if stype == "full" else "Post-break",
                    "Persist": p["alpha[1]"] + p["beta[1]"] + 0.5 * p["gamma[1]"],
                    "gamma": p["gamma[1]"],
                    "nu": p["nu"],
                }
            )
    comp = pd.DataFrame(crow)
    piv = comp.pivot_table(index=["Sector", "Asset"], columns="Sample", values="Persist")
    piv_g = comp.pivot_table(index=["Sector", "Asset"], columns="Sample", values="gamma")
    piv.round(4).to_csv(TABLE_DIR / "gjr_persistence_pivot.csv")
    piv_g.round(4).to_csv(TABLE_DIR / "gjr_leverage_gamma_pivot.csv")

    print("Wrote PNGs to:", FIG_DIR)
    print("Wrote CSVs to:", TABLE_DIR)


if __name__ == "__main__":
    main()
