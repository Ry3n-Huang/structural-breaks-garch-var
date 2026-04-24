# GR5261/GU4261 — Slides outline (8 slides)

**Time-varying volatility, structural breaks, and Value-at-Risk: U.S. equities (CRSP, 2015–2025).**  
*Figures: `figures/*.png` · Tables: `tables/*.csv` (values below match current exports).*

---

### Slide 1 — Title
- **Time-Varying Volatility, Structural Breaks, and Value-at-Risk**  
- **An empirical study of U.S. equities** (S&P 500 index + 8 stocks across Tech, Financials, Energy, Healthcare)  
- GR5261/GU4261 — Statistical Methods in Finance (Topic 3)  
- *No figure.*

---

### Slide 2 — Motivation & data
- **Motivation:** Volatility is not time-invariant; ignoring breaks can bias GARCH parameters and risk measures.  
- **Data (see `sample_info.csv`):** Daily CRSP, **2,766** trading days, **2015-01-02** to **2025-12-31**, **9** return series; log returns in **percent**.  
- **Stylized facts (see `descriptive_statistics.csv`, `jarque_bera_arch_lm.csv`):** non-normality (Jarque–Bera rejected for all) and ARCH effects (ARCH-LM rejected for all).  
- **Figure:** `01_daily_prices.png` or `02_log_returns_and_60d_rolling_vol.png` (prices and/or returns with rolling vol).

---

### Slide 3 — Methodology
- **Break detection:** Inclán–Tiao (1994) **ICSS** on **squared** returns; critical value 1.628 (1%); minimum segment 252 days; refinement pass.  
- **Volatility models:** **GARCH(1,1)** and **GJR-GARCH(1,1)** with **Student**-*t* innovations; **full sample** vs **post–last break** and **break-aware (segmented)** where applicable.  
- **Evaluation:** In-sample MSE of \(r_t^2\) vs \(h_t\); **Diebold–Mariano** tests; out-of-sample expanding window from **2023-01-01** with real-time ICSS; **1d VaR** with **Kupiec (1995)** coverage on 752 test days.  
- *Text-only slide (optional small workflow diagram in delivery).*

---

### Slide 4 — Structural break detection
- **ICSS (see `icss_breaks_by_asset.csv`):** **7–11** change points per series (e.g. **BAC** 7, **JNJ** 7, **PFE** 8, **SP500** 10, **JPM** 10, **XOM**/**CVX** 11).  
- Breaks line up with major episodes (e.g. **2020-02-21** appears across many series; see timeline figure).  
- **Figure:** `11_structural_break_timeline.png`  
- *Optional: `04_rolling_variance_with_icss_breaks.png` (appendix or backup).*

---

### Slide 5 — GARCH & GJR-GARCH: persistence & fit
- **GJR-GARCH** persistence **α + β + γ/2** often **lower post-break** than full sample (see `gjr_persistence_pivot.csv`), e.g. **PFE** 0.995 → **0.703**, **XOM** 0.999 → **0.840**, **SP500** 0.979 → **0.939**; **AAPL** 0.973 → **0.992** (exception, higher post-break).  
- Leverage **γ** for **PFE** turns **negative** post-break (**-0.0815** vs **0.0549**), see `gjr_leverage_gamma_pivot.csv`.  
- **Figure:** `05_gjr_conditional_volatility_full_vs_postbreak.png` and/or `08_conditional_volatility_full_vs_segmented.png`  

---

### Slide 6 — Value-at-Risk & Kupiec (test from 2023-01-01, 752 days)
- **Setup:** 1% / 5% / 10% one-day VaR; **naive** = GJR on full sample; **break-aware** = GJR on sample from last break before 2023.  
- **Example (see `var_kupiec_backtest_2023_onward.csv`):** **SP500** 5% — naive **51** violations, rate **0.0678**, Kupiec **p = 0.033**; break-aware **44** violations, rate **0.0585**, **p = 0.297**.  
- **JNJ** 5%: naive p = **0.174**, break-aware p = **0.947**; **PFE** 5%: **0.174** → **0.660**.  
- **Figure:** `06_var_violations_naive_2023_onward.png`  

---

### Slide 7 — In-sample MSE, DM tests & out-of-sample MSE
- **In-sample (see `in_sample_mse_full_vs_breakaware.csv`, `diebold_mariano_in_sample_mse.csv`):** MSE **falls** for **8/9** series (largest **JNJ** **−10.0%**); **DM p &lt; 0.01** for **MSFT, BAC, XOM, CVX, PFE** (*** in export).  
- **Out-of-sample 2023+** (see `out_of_sample_expanding_window_2023_onward.csv`, refit every 5 days, real-time ICSS): no **p &lt; 0.05**; marginal **PFE** (DM **p = 0.0584**, *), **XOM** worse under break-aware (DM **p = 0.0664**, *).  
- **Figures:** `07_in_sample_mse_bars.png`, `09_out_of_sample_mse_bars_2023_onward.png` (and optionally `10_oos_variance_forecast_vs_realized_2023_onward.png`).  

---

### Slide 8 — Conclusion
- **ICSS** finds many variance breaks; **GJR** parameters **shift across regimes** (persistence and leverage, including **PFE**).  
- **In-sample** variance fit often **improves** with break-aware/segmented GJR; **DM** significant for a **subset** of names.  
- **OOS** (strict no look-ahead): **limited** significant gains; **bias–variance** tradeoff when windows shorten.  
- **VaR:** break-aware can **realign** coverage vs naive (e.g. **SP500** 5%).  
- **Takeaway:** Use break detection for **diagnostics** and **selective** break-aware modeling where **regime change** is large.  
- *Key visuals for closing: `11_structural_break_timeline.png` reprise or a single summary table screenshot.*

---

*This outline is aligned with `topic3_analysis.ipynb` and the exported assets in `figures/` and `tables/`.*
