"""
Build `finance ppt.pptx` from `figures/` and `tables/` (exported by `export_assets.py`).

Requires: pip install python-pptx

Does not re-estimate any model; numbers are read from the CSVs in `tables/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt
except ImportError as e:
    print("Install: python -m pip install python-pptx", file=sys.stderr)
    raise e

import pandas as pd

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
TAB = BASE / "tables"
OUT = BASE / "finance ppt.pptx"

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)


def _add_title_bar(slide, text: str) -> None:
    box = slide.shapes.add_textbox(
        Inches(0.4), Inches(0.2), Inches(12.4), Inches(0.65)
    )
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)


def _add_bullets(
    slide, left, top, width, height, lines: list[str], font_size: int = 14
) -> None:
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = RGBColor(0x2E, 0x2E, 0x2E)
        p.space_after = Pt(3)


def _add_figure(slide, relpath: str, left, top, width) -> bool:
    path = FIG / relpath
    if not path.is_file():
        return False
    slide.shapes.add_picture(str(path), left, top, width=width)
    return True


# Exported PNGs are large; cap width so slide text is visible below images.
SINGLE_FIG_W = Inches(6.7)
DUAL_FIG_W = Inches(5.35)
L_SINGLE = (SLIDE_W - SINGLE_FIG_W) / 2
L_DUAL_L = Inches(0.35)
L_DUAL_R = Inches(6.7)
TEXT_BELOW_1 = Inches(3.0)  # y-position for bullets when one wide chart above
TEXT_BELOW_2 = Inches(3.45)  # two charts row


def _fmt_p(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v == 0.0:
        return "0.0"
    if 0 < v < 0.0001:
        return f"{v:.2e}"
    return f"{v:.4g}"


def main() -> None:
    for d in (FIG, TAB):
        if not d.is_dir():
            raise SystemExit(
                f"Missing folder: {d}. Run `python export_assets.py` first."
            )

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]  # blank

    # --- load tables ---
    sample = pd.read_csv(TAB / "sample_info.csv")
    icss = pd.read_csv(TAB / "icss_breaks_by_asset.csv")
    mse = pd.read_csv(TAB / "in_sample_mse_full_vs_breakaware.csv")
    dm = pd.read_csv(TAB / "diebold_mariano_in_sample_mse.csv")
    oos = pd.read_csv(TAB / "out_of_sample_expanding_window_2023_onward.csv")
    var_ = pd.read_csv(TAB / "var_kupiec_backtest_2023_onward.csv")
    pers = pd.read_csv(TAB / "gjr_persistence_pivot.csv")
    lev = pd.read_csv(TAB / "gjr_leverage_gamma_pivot.csv")
    jb = pd.read_csv(TAB / "jarque_bera_arch_lm.csv", index_col=0)

    n0 = int(sample["n_obs"].iloc[0])
    d0, d1 = str(sample["start_date"].iloc[0]), str(sample["end_date"].iloc[0])
    nass = int(sample["n_assets"].iloc[0])
    bmin, bmax = int(icss["n_breaks"].min()), int(icss["n_breaks"].max())

    sp5n = var_[ (var_["Asset"] == "SP500") & (var_["Level"] == "5%") & (var_["Model"] == "Naive")].iloc[0]
    sp5b = var_[ (var_["Asset"] == "SP500") & (var_["Level"] == "5%") & (var_["Model"] == "Break-aware")].iloc[0]

    jnj5n = var_[ (var_["Asset"] == "JNJ") & (var_["Level"] == "5%") & (var_["Model"] == "Naive")].iloc[0]
    jnj5b = var_[ (var_["Asset"] == "JNJ") & (var_["Level"] == "5%") & (var_["Model"] == "Break-aware")].iloc[0]

    pfe5n = var_[ (var_["Asset"] == "PFE") & (var_["Level"] == "5%") & (var_["Model"] == "Naive")].iloc[0]
    pfe5b = var_[ (var_["Asset"] == "PFE") & (var_["Level"] == "5%") & (var_["Model"] == "Break-aware")].iloc[0]

    sig01 = dm[dm["p-value"] < 0.01]["Asset"].tolist()
    pfe_p = float(pers.loc[pers["Asset"] == "PFE", "Full"].iloc[0])
    pfe_pb = float(pers.loc[pers["Asset"] == "PFE", "Post-break"].iloc[0])
    xom_p = float(pers.loc[pers["Asset"] == "XOM", "Full"].iloc[0])
    xom_pb = float(pers.loc[pers["Asset"] == "XOM", "Post-break"].iloc[0])
    aapl_p = float(pers.loc[pers["Asset"] == "AAPL", "Full"].iloc[0])
    aapl_pb = float(pers.loc[pers["Asset"] == "AAPL", "Post-break"].iloc[0])
    pfe_g_f = float(lev.loc[lev["Asset"] == "PFE", "Full"].iloc[0])
    pfe_g_b = float(lev.loc[lev["Asset"] == "PFE", "Post-break"].iloc[0])

    jnj_row = mse[mse["Asset"] == "JNJ"].iloc[0]
    jnj_red = float(jnj_row["Reduction (%)"])
    oos_pfe = oos[oos["Asset"] == "PFE"].iloc[0]
    oos_xom = oos[oos["Asset"] == "XOM"].iloc[0]

    n_jb = len(jb)
    # --- Slide 1: Title ---
    s = prs.slides.add_slide(blank)
    tbox = s.shapes.add_textbox(
        Inches(0.7), Inches(2.2), Inches(11.8), Inches(1.4)
    )
    p = tbox.text_frame.paragraphs[0]
    p.text = "Time-Varying Volatility, Structural Breaks, and Value-at-Risk"
    p.font.size = Pt(28)
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER
    p2 = tbox.text_frame.add_paragraph()
    p2.text = "U.S. equities (CRSP): S&P 500 + eight stocks, 2015–2025"
    p2.font.size = Pt(18)
    p2.alignment = PP_ALIGN.CENTER
    p3 = tbox.text_frame.add_paragraph()
    p3.text = "GR5261 / GU4261 — Statistical Methods in Finance (Topic 3)"
    p3.font.size = Pt(16)
    p3.alignment = PP_ALIGN.CENTER

    # --- Slide 2: Motivation & data ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "Motivation and data")
    _add_figure(
        s, "02_log_returns_and_60d_rolling_vol.png", L_SINGLE, Inches(0.88), SINGLE_FIG_W
    )
    lines2 = [
        f"Panel: {nass} return series, daily, {d0}–{d1} (n = {n0} trading days); log returns in percent (CRSP).",
        f"Stylized facts: Jarque–Bera rejects normality for all {n_jb} series; ARCH(10) LM rejects for all (see tables/jarque_bera_arch_lm.csv).",
        "Question: do variance breaks matter for GARCH-style modeling and 1d VaR?",
    ]
    _add_bullets(
        s, Inches(0.5), TEXT_BELOW_1, Inches(12.2), Inches(3.8), lines2, 13
    )

    # --- Slide 3: Methodology ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "Methodology")
    lines3 = [
        "ICSS (Inclán & Tiao, 1994) on squared returns: critical 1.628, min. segment 252 days, refinement pass.",
        "GARCH(1,1) and GJR-GARCH(1,1) with Student-t: full sample; post–last break; and segmented in-sample MSE (one GJR per segment when n ≥ 100).",
        "VaR: 1% / 5% / 10% from fitted GJR; test window from 2023-01-01 (752 days) — Kupiec (1995) unconditional coverage.",
        "Out of sample: expanding window from 2023-01-01, refit every 5 days, ICSS re-run on data ≤ t (no look-ahead); Diebold–Mariano vs naive.",
    ]
    _add_bullets(s, Inches(0.5), Inches(0.95), Inches(12.2), Inches(6.2), lines3, 15)

    # --- Slide 4: Breaks ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "Structural break detection (ICSS)")
    _add_figure(
        s, "11_structural_break_timeline.png", L_SINGLE, Inches(0.88), SINGLE_FIG_W
    )
    lines4 = [
        f"Detected breaks per series: {bmin}–{bmax} (see icss_breaks_by_asset.csv).",
        "Many breaks cluster around 2020-02, 2022, and 2023 (timeline figure; also many vertical lines in 04_…).",
    ]
    _add_bullets(
        s, Inches(0.5), TEXT_BELOW_1, Inches(12.2), Inches(3.0), lines4, 14
    )

    # --- Slide 5: GJR ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "GJR-GARCH: persistence and fit")
    _add_figure(
        s, "05_gjr_conditional_volatility_full_vs_postbreak.png", L_SINGLE, Inches(0.88), SINGLE_FIG_W
    )
    lines5 = [
        f"Persistence (α+β+γ/2), full → post-break (gjr_persistence_pivot.csv): e.g. PFE {pfe_p:.4f} → {pfe_pb:.4f}; XOM {xom_p:.4f} → {xom_pb:.4f}; AAPL {aapl_p:.4f} → {aapl_pb:.4f}.",
        f"GJR γ (gjr_leverage_gamma_pivot.csv): PFE {pfe_g_f:.4f} → {pfe_g_b:.4f} (negative post-break).",
        "Full vs segmented conditional volatility: 08_conditional_volatility_full_vs_segmented.png (representative series).",
    ]
    _add_bullets(
        s, Inches(0.5), Inches(3.05), Inches(12.2), Inches(3.2), lines5, 12
    )

    # --- Slide 6: VaR ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "VaR and Kupiec (test from 2023-01-01, 752 days)")
    _add_figure(
        s, "06_var_violations_naive_2023_onward.png", L_SINGLE, Inches(0.88), SINGLE_FIG_W
    )
    lines6 = [
        f"SP500, 5%: naive {int(sp5n['Violations'])} viol., rate {float(sp5n['Rate']):.4f}, Kupiec p = {_fmt_p(sp5n['p_value'])}; break-aware {int(sp5b['Violations'])}, rate {float(sp5b['Rate']):.4f}, p = {_fmt_p(sp5b['p_value'])}.",
        f"JNJ, 5%: p {_fmt_p(jnj5n['p_value'])} → {_fmt_p(jnj5b['p_value'])}. PFE, 5%: p {_fmt_p(pfe5n['p_value'])} → {_fmt_p(pfe5b['p_value'])} (var_kupiec_backtest_2023_onward.csv).",
    ]
    _add_bullets(
        s, Inches(0.5), Inches(3.05), Inches(12.2), Inches(3.4), lines6, 12
    )

    # --- Slide 7: MSE / OOS ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "MSE: in-sample (DM) and out-of-sample (2023+)")
    _add_figure(
        s, "07_in_sample_mse_bars.png", L_DUAL_L, Inches(0.88), DUAL_FIG_W
    )
    _add_figure(
        s, "09_out_of_sample_mse_bars_2023_onward.png", L_DUAL_R, Inches(0.88), DUAL_FIG_W
    )
    sig_str = ", ".join(sig01) if sig01 else "—"
    lines7 = [
        f"In-sample: lower MSE for break-aware in 8/9 assets; largest reduction JNJ = {jnj_red:.1f}% (in_sample_mse_…). DM p<0.01: {sig_str} (diebold_mariano_…).",
        f"OOS: PFE reduction {float(oos_pfe['Reduction (%)']):.1f}%, DM p = {_fmt_p(oos_pfe['DM p-val'])}; XOM {float(oos_xom['Reduction (%)']):.1f}%, p = {_fmt_p(oos_xom['DM p-val'])} (out_of_sample_…; * in CSV at 10% level).",
    ]
    _add_bullets(
        s, Inches(0.4), TEXT_BELOW_2, Inches(12.5), Inches(3.6), lines7, 12
    )

    # --- Slide 8: Conclusion ---
    s = prs.slides.add_slide(blank)
    _add_title_bar(s, "Conclusion")
    lines8 = [
        f"ICSS shows {bmin}–{bmax} breaks per name; GJR persistence and γ shift in post-break subsamples (tables).",
        "In-sample: segmented GJR often lowers MSE; Diebold–Mariano strongly rejects equal accuracy vs full sample for several names at 1%.",
        "Out-of-sample: no DM p<0.05; marginal results for PFE and Xom at 10% (oos table) — short windows raise estimation noise.",
        "VaR: break-aware can improve Kupiec plausibility (e.g. SP500 5% row in var table).",
        "Implication: use breaks for diagnostics; apply break-aware variance modeling selectively when shifts are large.",
    ]
    _add_bullets(s, Inches(0.5), Inches(0.95), Inches(12.2), Inches(6.0), lines8, 15)

    prs.save(str(OUT))
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
