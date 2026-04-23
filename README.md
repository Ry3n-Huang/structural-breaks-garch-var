# Time-Varying Volatility, Structural Breaks, and Value-at-Risk

**GR5261/GU4261 Statistical Methods in Finance — Final Project (Topic 3)**

Columbia University, Spring 2026

## Overview

This project investigates whether detecting structural breaks in variance improves GARCH-based volatility modeling and Value-at-Risk estimation for U.S. equities.

**Data**: 9 assets (S&P 500 + 8 stocks across 4 sectors), daily CRSP data 2015–2025.

## Methods

| Method | Reference |
|--------|-----------|
| ICSS algorithm (variance change-point detection) | Inclán & Tiao (1994) |
| GJR-GARCH(1,1) with Student-*t* innovations | Glosten, Jagannathan & Runkle (1993) |
| Value-at-Risk backtesting | Kupiec (1995) |
| Forecast comparison | Diebold & Mariano (1995) |

## Key Findings

1. **Structural breaks are real**: ICSS detects 7–11 variance breaks per asset; GJR-GARCH persistence drops 4–29 pp post-break.
2. **In-sample improvement**: Break-aware (segment-specific) GARCH significantly reduces MSE for 5/9 assets (DM test, *p* < 0.01).
3. **Out-of-sample bias–variance trade-off**: With expanding-window forecasting and real-time ICSS (zero look-ahead), no asset shows significant improvement at the 5% level. Only PFE is marginally significant (*p* = 0.058).
4. **VaR calibration**: Break-aware passes Kupiec test in 27/27 asset–level combinations vs. 26/27 for the naive model.

## Files

| File | Description |
|------|-------------|
| `topic3_analysis.ipynb` | Main analysis notebook |
| `crsp_stocks_daily.csv` | CRSP daily stock data (8 stocks, 2015–2025) |
| `crsp_sp500_daily.csv` | CRSP S&P 500 index data (2015–2025) |
| `GR5261_GU4261 Final Project Instruction.pdf` | Project instructions |
| `project_instruction.pdf` | Topic-specific instructions |

## Requirements

```
numpy pandas matplotlib scipy statsmodels arch
```
