# Wavelets · LSTM+ con señales temporales OOF de XGBoost · v1

Esta versión estudia si una LSTM de doble atención mejora el pronóstico de variación de BTC cuando recibe pronósticos y diagnósticos recientes de XGBoost. La comparación central es entre la LSTM+ pura y diez variantes que cambian **dónde ingresa la señal y qué información contiene**. También incluye dos versiones de DeepAR y seis modelos de referencia. Este documento describe el diseño y la implementación; los valores de desempeño corresponden a cada corrida. [Notebook de esta versión](https://colab.research.google.com/drive/1SfE6Uo6hwj4_SJupUOdiVVjPfzbOyi5b) · [README del estudio anterior](../README.md)

## 1. Datos, objetivos y unidades

El notebook parte del Parquet de BTC a 1 s. Construye una grilla UTC de 10 s y emite un pronóstico en cada origen elegible. La entrada recurrente cubre las últimas 48 barras, equivalentes a ocho minutos. Se evalúan nueve horizontes: **10 s, 30 s, 1, 2, 3, 5, 10, 30 y 60 minutos**.

Sea $R_t$ la suma de los diez retornos logarítmicos de un segundo al cuadrado en la barra $t$. Sea $E_t$ la suma de las energías de los tres detalles wavelet db4, suavizadas mediante una media retrospectiva de tres barras. Para un horizonte de $h$ barras:

| Objetivo | Etiqueta futura |
|---|---|
| `r2_spot` | $R_{t+h}$ |
| `r2_acumulada` | Suma de $R_{t+j}$ para $j=1,\ldots,h$ |
| `log_vol_wlt_spot` | Medio logaritmo de $E_{t+h}$ |
| `log_vol_wlt_acumulada` | Medio logaritmo de la suma de $E_{t+j}$ para $j=1,\ldots,h$ |

El logaritmo usa un piso de $10^{-18}$. «Spot» designa la barra futura puntual. A 10 s las etiquetas puntual y acumulada coinciden dentro de cada familia. La variable de datos `r2` representa RV; la métrica `NSE_R2` mide desempeño predictivo.

**Canales disponibles al cierre.** El modelo usa retornos, RV y rezagos, medias de RV, wavelets unilaterales db4 de tres niveles, energías, volumen, filtros exponenciales por horizonte y calendario UTC. Las corridas `1s` y `10s` usan la misma ventana Fourier de seis horas: 21.600 incrementos de un segundo o 2.160 de diez segundos. El descriptor se publica al cierre del bloque. Las memorias ricas requieren cuatro bloques Fourier anteriores y spread observado.

## 2. Validación temporal y disponibilidad de las etiquetas

| Parámetro | Valor inicial | Efecto |
|---|---:|---|
| `TRAIN_T` | 30 × 8.640 barras | Tamaño fijo de la ventana móvil de entrenamiento exterior |
| `VAL_T` | 2 × 8.640 | Validación posterior para seleccionar la época del modelo neural |
| `EVAL_T` | 8.640 | Un día de calendario reservado para evaluar cada fold |
| `MASTER['folds']` | 20 | Veinte días de evaluación sucesivos al final de la grilla |
| `MASTER['strides']` | `[1]` | Un origen cada 10 s, sujeto a cobertura |
| `INNER_FOLDS` | 4 | Bloques OOF internos posteriores al bloque inicial de calentamiento |
| `ROLL` | 60 | Ventana de diagnóstico de 60 barras consecutivas, equivalente a 10 min |

Cada etiqueta debe madurar dentro de su partición. Por ello, las últimas 360 barras de cada partición quedan fuera del conjunto de orígenes. El contexto puede incluir historia ya conocida al comienzo de la partición. Los rangos son de calendario; el número efectivo de pronósticos depende además de la continuidad y de las variables disponibles. El conjunto exterior de evaluación se identifica con el nombre **`walkforward`**.

## 3. Cómo se generan las señales XGBoost sin anticipación

1. Se divide cronológicamente el entrenamiento exterior en cinco bloques de orígenes. El primero provee historia inicial. Cada uno de los cuatro siguientes recibe predicciones de boosters entrenados exclusivamente con historia previa.
2. Dentro de esa historia se reserva el tramo final para la parada temprana del booster. Se purgan las etiquetas que crucen el corte de ajuste y la frontera del bloque predicho. El escalador y la escala de la etiqueta se ajustan con la muestra interna de ajuste.
3. Para cada una de las 36 combinaciones de objetivo y horizonte se entrenan dos familias XGBoost, con profundidades **6 y 3**. Ambas usan árboles de histogramas, hasta 2.000 rondas, tasa 0,05, submuestreo de filas y columnas 0,9 y paciencia de 50 rondas. Primero se promedian las predicciones entre semillas dentro de cada familia. El voto de regresión es el promedio aritmético de ambas familias.
4. Un quinto ajuste temporal, con historia del entrenamiento exterior, produce las señales de validación y walk-forward. Los parámetros del booster quedan fijos mientras los residuos y diagnósticos se actualizan al observarse los resultados.
5. Para cada fuente —XGB1, XGB2 y voto— se calculan **pronóstico, residuo observado menos pronosticado, R² móvil y Durbin–Watson móvil**. A la hora de pronosticar, un diagnóstico de horizonte $h$ usa sólo errores de predicciones emitidas al menos $h$ barras atrás. El pronóstico actual sí está disponible de inmediato.
6. Las señales se convierten a puntuaciones z usando media y desviación móvil de las **barras anteriores**. Se limitan al rango [−8, 8]. Se reinicia el cálculo tras huecos. Después del calentamiento, los diagnósticos indefinidos de ventanas constantes se codifican con cero.

El registro `auditoria_oof.csv` contiene el último origen de ajuste, los extremos de la validación interna y los extremos del bloque predicho. Para verificar la purga, comprobar que el último origen de ajuste más 360 preceda al primer origen de validación interna, y que el último origen de esa validación más 360 preceda al primer pronóstico OOF.

## 4. Los 19 experimentos

**Referencias conservadas (6).** `persistencia` prolonga el último nivel; `garch` ajusta GARCH(1,1); `xgboost` mantiene el benchmark independiente de árboles; `multiescala` combina encoders a 10 s y 1 min; `mem_cruzada` recupera continuaciones históricas mediante claves Fourier; `rica_cruzada` añade cuatro rezagos Fourier, volumen, spread y asimetría a la clave. La cobertura adicional exigida por esta última puede reducir sus orígenes.

**LSTM+ pura e inyecciones (11).** La atención 1 pondera canales de entrada en cada barra. La atención 2 pondera los estados ocultos a lo largo de las 48 barras. En las variantes de compuertas la señal modifica la preactivación antes de la sigmoide. La salida produce trayectorias positivas para RV y energía, y obtiene las acumuladas sumando sus pasos. El control `puro` comparte los orígenes elegibles de la batería OOF.

| Variante | Lugar de inyección | Señal |
|---|---|---|
| `puro` | Control de doble atención | Sólo canales ordinarios |
| `1A`, `2A` | Atención 1 o 2, respectivamente | Residuos maduros del voto |
| `1B`, `2B` | Atención 1 o 2 | Pronósticos, R² y DW móviles del voto |
| `1C`, `2C` | Atención 1 o 2 | Las cuatro señales del voto |
| `3A` | Entrada y salida | XGB1 en entrada y XGB2 en salida |
| `3B` | Entrada | Sólo XGB1 |
| `3C` | Salida | Sólo XGB2 |
| `3D` | Olvido | Voto de ambos modelos |

En el grupo 3 cada fuente aporta sus cuatro señales para los 36 objetivos y horizontes. El diseño permite comparar, por ejemplo, `1A` con `2A` para estudiar el lugar de inyección, o `3A` con `3B` para evaluar el aporte adicional de la compuerta de salida.

**DeepAR (2).** `4A` usa el contexto ordinario. `4B` concatena al encoder las señales normalizadas del voto. Ambas redes ajustan una distribución gaussiana condicional en los logaritmos de RV y energía. El entrenamiento usa *teacher forcing*. En inferencia, cada trayectoria se condiciona en sus propias muestras y el pronóstico promedia las etiquetas de 32 trayectorias. La comparación `4B` frente a `4A` mide el aporte de las señales dentro de esta arquitectura.

**Ajuste neural inicial.** Las variantes nuevas usan 48 unidades, lotes de 128, hasta 12 épocas, AdamW, tasa 0,001, clipping por norma a 1 y paciencia de 3. LSTM+ usa dropout de 0,10 antes de la salida y una pérdida compuesta QLIKE. DeepAR optimiza la log-verosimilitud negativa. Cada experimento tiene una sección con sus parámetros y se habilita en `SWITCH`.

## 5. Ejecución, almacenamiento y costo

La celda inicial monta Drive e instala dependencias en Colab. La ruta predeterminada del Parquet está en `ROOT / 'BTC_1s_2023_2025.parquet'`; se puede indicar otro archivo mediante `BTC_PARQUET_PATH`. Revisar `COL` y, cuando la marca sea una época numérica, `TIME_UNIT`. La configuración usa DuckDB con cuatro hilos y límite de 8 GB, PyArrow para transferencias por bloques y archivos locales mapeados en disco. GPU acelera PyTorch y XGBoost cuando CUDA está disponible. El límite de DuckDB cubre su propio motor.

La celda final `WalkForwardEngine().run()` despacha los experimentos. Los switches controlan preparación de caché, ajuste, comparaciones, familias y guardado. La carpeta de cada corrida queda bajo `LSTM+/r2/resultados LSTM_10seg_2325_v1/` con marca UTC. Las señales OOF se calculan una sola vez por familia y fold, se comparten entre variantes y se eliminan del disco temporal al terminar ese fold. Ejecutar sólo `puro` o `4A` también activa la preparación OOF para reproducir el calendario común.

| Banco | Ajustes de boosters OOF por familia y fold | Dos familias × 20 folds |
|---|---:|---:|
| 26 semillas | 9.360 | 374.400 |
| 8 semillas | 2.880 | 115.200 |

El cálculo es $S\times2\times36\times5$ por familia y fold. A esto se suman el benchmark XGBoost independiente y los ajustes de las redes. Persistencia y GARCH se ajustan una vez por partición y sus archivos se reutilizan en el manifiesto para emparejar semillas.

### Cómo configurar ocho semillas

El notebook tiene **dos referencias ejecutables** al tamaño 26. Para conservar ocho miembros del banco original y facilitar comparaciones con corridas anteriores:

1. En **Configuración y switches maestros**, al definir `MASTER`, usar:

```python
seeds=np.random.default_rng(20261114).choice(2**30, 26, replace=False).tolist()[:8],
```

2. En **Control maestro**, dentro de `WalkForwardEngine.run()`, sustituir la comprobación de longitud por:

```python
if len(seeds) != 8 or len(set(seeds)) != 8:
    raise ValueError('Se requieren 8 semillas distintas')
```

El generador primero reproduce los 26 identificadores originales y luego toma los primeros ocho. Usar directamente `choice(2**30, 8, replace=False)` también produce ocho semillas reproducibles, pero puede cambiar sus identidades. El código toma el banco de `MASTER['seeds']` tanto para los boosters como para las variantes estocásticas. El orden de las semillas del ensamble se permuta en forma reproducible por iteración. Para aplicar el cambio en una sesión abierta, ejecutar nuevamente la configuración y recargar las definiciones y registros en orden antes del control maestro.

## 6. Qué se guarda y cómo leerlo

- **Configuración y cobertura.** `maestro.json` registra el banco, los switches y las ventanas. `estado.csv` indica ejecuciones completas u omitidas por cobertura. `manifest.csv` vincula cada modelo, semilla, familia y partición con su archivo. Cada fold guarda la auditoría OOF cuando se genera la batería.
- **Predicciones individuales.** En `<familia>/<fold>/<modelo>/seed_<semilla>/` se guardan `parametros.json`, los Parquet de `train`, `val` y `walkforward`, y sus CSV de métricas por objetivo y horizonte. Las métricas de entrenamiento de la LSTM+ evalúan el metaestimador sobre su propio ajuste, aun cuando las señales XGBoost que recibió provengan de OOF.
- **Métricas.** NSE/R² predictivo, RMSE, MAE, Durbin–Watson, QLIKE en escala de varianza y MARE estabilizado con sensibilidad al piso. En DW se usan diferencias de errores consecutivos de la misma cadencia y horizonte. A mayor horizonte hay más solapamiento entre etiquetas consecutivas.
- **Comparaciones.** La etapa final empareja los modelos por origen, familia/modelo, cadencia, horizonte y semilla usando los orígenes comunes en la evaluación. Guarda correlaciones de errores y pronósticos, coordenadas de embedding, desglose por régimen/sesión y diferencias de MSE con bootstrap de días frente a persistencia. Para cuantificar el beneficio de una inyección concreta, comparar además su desempeño con `puro` en los mismos casos. El bootstrap automático usa persistencia como referencia.
- **Alcance de esta versión.** El motor emite la evaluación exterior como `walkforward`. La rama heredada de TreeSHAP requiere una partición llamada `test`, por lo que este diseño de 20 folds no genera esos archivos automáticamente. La interpretación científica requiere resultados de corrida y tamaños efectivos por partición.
