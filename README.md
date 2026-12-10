# Wavelets: señales causales para pronosticar la volatilidad de BTC

> EN: Causal MODWT (db4) wavelet features for BTC realized-volatility forecasting at 10 s; XGBoost beats persistence out of sample (R² 0.27 vs −0.05). Includes a 24-experiment LSTM + attention + memory design across 9 horizons.

Descomposición wavelet **causal** (sin mirar el futuro) de los retornos de BTC a 10 s, usada como insumo para pronosticar la volatilidad realizada. El repositorio va de un modelo limpio y auditable (MODWT + XGBoost) a una campaña multihorizonte con LSTM, atención y memoria de episodios históricos.

**Pregunta:** ¿la energía por escala de una wavelet causal contiene información sobre la volatilidad futura que no capturan la persistencia ni la media histórica?

## Resultado clave: `Wavelets.ipynb` (test intacto, 15 % final)

Objetivo: log de la volatilidad realizada del **minuto siguiente** (6 barras de 10 s).

| Modelo | R² | RMSE | MAE | Mejora de MAE vs persistencia |
|---|---:|---:|---:|---:|
| **XGBoost con energía wavelet** | **0,266** | **0,983** | **0,598** | **+6,1 %** |
| XGBoost wavelet + calendario UTC | 0,277 | 0,976 | 0,602 | +5,4 % |
| Persistencia causal | −0,048 | 1,175 | 0,637 | — |
| Media de desarrollo | −0,103 | 1,205 | 0,816 | −28,2 % |

```mermaid
xychart-beta
    title "R² en test: volatilidad realizada a 1 minuto"
    x-axis ["XGB wavelet", "XGB + calendario", "Persistencia", "Media"]
    y-axis "R²" -0.2 --> 0.3
    bar [0.266, 0.277, -0.048, -0.103]
```

- Con tres features (energía suavizada de los detalles j1–j3), el modelo explica el 27 % de la varianza fuera de muestra, mientras que persistencia y media quedan por debajo de cero.
- El calendario mejora R² pero empeora levemente el MAE, así que no domina.
- **Proxy de volatilidad wavelet** (rama `vpn_btc`): en una regresión OLS de la RV sobre `log_vol_wlt`, R² = 0,142 con 105.408 observaciones a 5 min.

**Stack:** Python · PyWavelets · XGBoost · PyTorch · DuckDB · PyArrow · statsmodels · SHAP

## Datos

- BTCUSDT a 1 s (2023–2025), agregado a barras de 10 s. Para el estudio de convergencia, 3,16 M observaciones de `r2`.
- Retornos logarítmicos firmados; huecos sin relleno; la wavelet se reinicia tras segmentos inválidos.

## Punto de partida: volatilidad base

En la [volatilidad base](docs/volatilidad_base/README.md), los retornos a 1 s tienen 45 % de ceros y curtosis de 727, y la persistencia GARCH es ≈ 1 a 10 s. Por eso se trabaja con barras de 10 s y se exige superar a la persistencia, que es un baseline difícil cuando la volatilidad es casi integrada.

## Proceso

| Fecha (edición) | Etapa | Decisión |
|---|---|---|
| dic-2025 → ene-2026 | Wavelets truncadas y wavelets de volatilidad sobre BTC | Elegir db4, tres niveles y la aproximación a3 |
| ene-2026 | Rama `vpn_btc`: proxy de volatilidad no paramétrica por wavelet a 10 y 15 s | Trabajar siempre con `shift(1)`: features solo pasadas |
| feb-2026 | Rama `FV2`: volatilidad Fourier sobre niveles de frecuencia agregados | Combinar el canal espectral de [fourier](https://github.com/Miguithub/fourier) con wavelets |
| oct-2026 | **`Wavelets.ipynb`**: MODWT causal + XGBoost con split 70/15/15 purgado | Modelo de referencia (resultado de arriba) |
| oct-2026 | Convergencia asintótica (KS y overlap) para elegir el tamaño de ventana | Para `r2`, n = 50.000 alcanza una similitud de 0,92 con el umbral de 95 % |
| nov-2026 | **`notebooks/Wlt_Lstm_2325_v1.ipynb`** (LSTM+ con señales OOF) | Campaña multihorizonte |

### Modelo limpio (`Wavelets.ipynb`)
1. MODWT db4 de tres niveles por convolución unilateral (filtros dilatados, calentamiento de 49 barras).
2. Features: energía suavizada de j1, j2 y j3, rezagada una barra.
3. Split cronológico 70/15/15 con purga del horizonte. Validación solo para early stopping (2.000 árboles como máximo, profundidad 6, η = 0,05) y test usado una sola vez.

### Campaña LSTM+ (`notebooks/Wlt_Lstm_2325_v1.ipynb`)
- **4 objetivos × 9 horizontes** (10 s a 1 h): `r2` puntual y acumulada, log-volatilidad wavelet puntual y acumulada.
- **24 experimentos registrados**: persistencia, media, AR-BIC, HAR, GARCH, EWMA, EMA, XGBoost, LSTM, LSTM multiescala y 12 variantes con memoria y atención (simple, cruzada, rica y kernel de Dirichlet/Fejér), más ablaciones sin wavelet, sin Fourier y sin resumen global.
- Dos familias Fourier (1 s y 10 s) sobre la misma duración de 6 h, publicadas solo al cierre del bloque.
- Walk-forward en tres folds, escalado robusto ajustado en train, memoria que solo consulta episodios ya madurados y bootstrap por días UTC frente a persistencia.
- La guía técnica está en [`docs/README-Wlt-Lstm-2325-v1-OOF.md`](docs/README-Wlt-Lstm-2325-v1-OOF.md).

## Estructura

| Archivo | Función |
|---|---|
| `Wavelets.ipynb` | MODWT causal + XGBoost: resultado de referencia |
| `Wavelets_VNP_BTC.ipynb` | Proxy de volatilidad wavelet y regresión sobre RV |
| `notebooks/Wlt_Lstm_2325_v1.ipynb` | Campaña LSTM+ con señales OOF (versión más reciente) |
| `notebooks/Wlt_Lstm_2325.ipynb` | Versión anterior de LSTM+ |
| `docs/volatilidad_base/` | Resumen del análisis preexperimental de volatilidad |

## Reproducir

1. Abrir `Wavelets.ipynb` en Colab y apuntar a un Parquet de 1 s con `timestamp` y `close` (`BTC_PARQUET_PATH`).
2. `pip install -r requirements.txt`.
3. Ejecutar en orden: preparación de barras de 10 s → MODWT → features → split → modelo → test.
4. Para LSTM+: revisar `SOURCE`, `COL` y `MASTER` en la celda de configuración y lanzar el **Control maestro**. Las salidas quedan en `resultados LSTM_10seg_2325_v1/` por familia, fold, experimento y semilla.

## Ramas

| Rama | Contenido |
|---|---|
| `main` | Modelo limpio y campaña LSTM+ |
| `vpn_btc` | Proxy de volatilidad no paramétrica por wavelet (10 y 15 s) |
| `FV2` | Volatilidad Fourier sobre niveles de frecuencia agregados |

## Límites

- El resultado de XGBoost corresponde a un horizonte (1 minuto) y un único corte temporal. La estabilidad por régimen se evalúa en la campaña LSTM+ con walk-forward.
- La energía wavelet es un proxy de la variación y no de la dirección del precio.
