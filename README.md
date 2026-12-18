# Wavelets: causal signals for BTC volatility forecasting

> EN: Causal MODWT (db4) wavelet features for BTC realized-volatility forecasting at 10 s; XGBoost beats persistence out of sample (R² 0.27 vs −0.05). Includes a 24-experiment LSTM + attention + memory design across 9 horizons.

**Causal** wavelet decomposition of 10-second BTC returns, using only past information, to produce features for realized-volatility forecasting. The repository covers a clean, auditable reference model (MODWT + XGBoost) and a multi-horizon series of experiments using LSTM, attention, and memory of historical episodes.

**Question:** Does scale-specific energy from a causal wavelet contain information about future volatility beyond what persistence and the historical mean capture?

## Key result: `Wavelets.ipynb` (untouched test set, final 15%)

Target: log realized volatility over the **next minute** (six 10-second bars).

| Model | R² | RMSE | MAE | MAE improvement vs. persistence |
|---|---:|---:|---:|---:|
| **XGBoost with wavelet energy** | **0.266** | **0.983** | **0.598** | **+6.1%** |
| Wavelet XGBoost + UTC calendar | 0.277 | 0.976 | 0.602 | +5.4% |
| Causal persistence | −0.048 | 1.175 | 0.637 | — |
| Development-set mean | −0.103 | 1.205 | 0.816 | −28.2% |

```mermaid
xychart-beta
    title "R² en test: volatilidad realizada a 1 minuto"
    x-axis ["XGB wavelet", "XGB + calendario", "Persistencia", "Media"]
    y-axis "R²" -0.2 --> 0.3
    bar [0.266, 0.277, -0.048, -0.103]
```

- With three features (smoothed energy of the j1–j3 detail coefficients), the model explains 27% of the out-of-sample variance. Persistence and the mean both have negative R².
- Calendar features improve R² and slightly worsen MAE, so they do not improve every metric.
- **Wavelet volatility proxy** (`vpn_btc` branch): an OLS regression of RV on `log_vol_wlt` gives R² = 0.142 on 105,408 5-minute observations.

**Stack:** Python · PyWavelets · XGBoost · PyTorch · DuckDB · PyArrow · statsmodels · SHAP

## Data

- 1-second BTCUSDT (2023–2025), sampled at nominal 10-second intervals in the reference notebook. The convergence study uses 3.16 million `r2` observations.
- The reference notebook sorts and deduplicates the input, then samples every tenth row before computing signed log returns. This assumes a continuous one-second series. The one-sided wavelet filter uses zero-filled missing inputs and carries its state across gaps.

## Starting point: baseline volatility

In the [baseline volatility analysis](docs/volatilidad_base/README.md), 45% of 1-second returns are zero, kurtosis is 727, and GARCH persistence is ≈ 1 at 10 s. This motivates the use of 10-second bars and the requirement to beat persistence, a strong baseline when volatility is nearly integrated.

## Workflow

| Date (revision) | Stage | Decision |
|---|---|---|
| Dec 2025 → Jan 2026 | Truncated wavelets and volatility wavelets on BTC | Select db4, three levels, and the a3 approximation |
| Jan 2026 | `vpn_btc` branch: nonparametric wavelet volatility proxy at 10 and 15 s | Always use `shift(1)` to restrict features to past information |
| Feb 2026 | `FV2` branch: Fourier volatility across aggregated frequency levels | Combine the spectral channel from [fourier](https://github.com/Miguithub/fourier) with wavelets |
| Oct 2026 | **`Wavelets.ipynb`**: causal MODWT + XGBoost with a purged 70/15/15 split | Reference model (result above) |
| Oct 2026 | Asymptotic convergence (KS and overlap) for window-size selection | For `r2`, n = 50,000 reaches 0.92 similarity at the 95% threshold |
| Nov 2026 | **`notebooks/Wlt_Lstm_2325_v1.ipynb`** (LSTM+ with OOF signals) | Multi-horizon experiments |

### Reference implementation (`Wavelets.ipynb`)
1. Three-level db4 MODWT using one-sided convolution (dilated filters, 49-bar warm-up).
2. Features: smoothed energy of j1, j2, and j3, lagged by one bar.
3. Chronological 70/15/15 split with horizon-based purging. Validation is used only for early stopping (maximum 2,000 trees, depth 6, η = 0.05), and the test set is used once.

### LSTM+ experiments (`notebooks/Wlt_Lstm_2325_v1.ipynb`)
- **4 targets × 9 horizons** (10 s to 1 h): point and cumulative `r2`, and point and cumulative wavelet log volatility.
- **24 recorded experiments**: persistence, mean, AR-BIC, HAR, GARCH, EWMA, EMA, XGBoost, LSTM, multiscale LSTM, and 12 memory and attention variants (simple, cross, rich, and Dirichlet/Fejér kernel), plus ablations without wavelets, Fourier, or a global summary.
- Two Fourier feature families (1 s and 10 s) over the same 6-hour span, available only at block close.
- Three-fold walk-forward evaluation, robust scaling fitted on training data, memory restricted to episodes whose targets are already observable, and a UTC-day bootstrap comparison against persistence.
- See the technical guide in [`docs/README-Wlt-Lstm-2325-v1-OOF.md`](docs/README-Wlt-Lstm-2325-v1-OOF.md).

## Repository structure

| File | Purpose |
|---|---|
| `Wavelets.ipynb` | Causal MODWT + XGBoost: reference result |
| `Wavelets_VNP_BTC.ipynb` | Wavelet volatility proxy and regression on RV |
| `notebooks/Wlt_Lstm_2325_v1.ipynb` | LSTM+ experiments with OOF signals (latest version) |
| `notebooks/Wlt_Lstm_2325.ipynb` | Earlier LSTM+ version |
| `docs/volatilidad_base/` | Summary of the pre-experimental volatility analysis |

## Reproduction

1. Open `Wavelets.ipynb` in Colab. The notebook mounts Drive at `/content/drive`. Set `DATA_PATH` to a 1-second Parquet file containing `close` and either `time` or `close_time` (in milliseconds for `close_time`).
2. `pip install -r requirements.txt`.
3. Run the steps in order: 10-second bar preparation → MODWT → feature engineering → split → model → test.
4. For LSTM+, set `BTC_PARQUET_PATH` if needed, review `SOURCE`, `COL`, and `MASTER` in the configuration cell, and run **Control maestro**. The configured output folder is `resultados LSTM_10seg_2325_v1/`, organized by family, fold, experiment, and seed.

## Branches

| Branch | Contents |
|---|---|
| `main` | Reference implementation and LSTM+ experiments |
| `vpn_btc` | Nonparametric wavelet volatility proxy (10 and 15 s) |
| `FV2` | Fourier volatility across aggregated frequency levels |

## Limitations

- The XGBoost result covers one horizon (1 minute) and one chronological split. Stability across regimes is assessed in the LSTM+ walk-forward experiments.
- Wavelet energy is a proxy for variation. It does not measure price direction.
