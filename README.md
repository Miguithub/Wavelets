# Wavelets: señales causales y predicción de BTC

**Novedad de noviembre de 2026:** el código del estudio LSTM+ que antes sólo estaba enlazado desde Drive está disponible en [notebooks/Wlt_Lstm_2325_v1.ipynb](notebooks/Wlt_Lstm_2325_v1.ipynb). Consultar su [guía técnica OOF](docs/README-Wlt-Lstm-2325-v1-OOF.md). Se incluye también [la variante anterior](notebooks/Wlt_Lstm_2325.ipynb).

Para una revisión breve del proyecto, empezar por [Wavelets.ipynb](Wavelets.ipynb), centrado en MODWT causal, XGBoost y evaluación temporal. Para estudiar atención y señales auxiliares, pasar a LSTM+.

Las nuevas copias conservan código y texto, con salidas limpiadas. Los datos de BTC y las rutas de Drive se configuran en cada notebook; no están incluidos. Las nuevas importaciones se registran en [source_manifest.json](docs/source_manifest.json). [requirements.txt](requirements.txt) es un inventario de dependencias, no un entorno congelado y validado para todos los experimentos.

No se ejecutó un entrenamiento completo durante esta sincronización. Las métricas históricas del texto siguiente no son resultados nuevos de la versión OOF.

---

# Wavelets

## BTC · Pronóstico multihorizonte con wavelets causales, Fourier y LSTM

El notebook `Wlt+Lstm_2325.ipynb` estudia si la información espectral y la recuperación de episodios históricos mejoran el pronóstico de la variación de BTC frente a persistencia, modelos econométricos y XGBoost. En cada origen utiliza barras cerradas de 10 segundos y evalúa cuatro objetivos a nueve horizontes. Esta guía describe la implementación. Los resultados empíricos se generan al ejecutar una corrida y se interpretan junto con su configuración y cobertura. [Abrir el notebook en Colab](https://colab.research.google.com/drive/1mhw8cY4LIbd3vYxGbAuQ1-4GGYdU_cc4)

### 1. Qué se pronostica

Sea $t$ la última barra cerrada. Para cada barra se calcula $R_t$ como la suma de los diez retornos logarítmicos de un segundo al cuadrado. Esta es la variable que el notebook llama **RV** o **r2**. Sea $E_t$ la suma de las energías suavizadas de los tres detalles wavelet de la barra. Para un horizonte $h$ medido en barras, los cuatro objetivos son

| Columna | Definición | Lectura |
|---|---|---|
| `r2_spot` | $R_{t+h}$ | Variación realizada de la barra futura concreta |
| `r2_acumulada` | $\sum_{j=1}^{h} R_{t+j}$ | Variación realizada acumulada desde el origen |
| `log_vol_wlt_spot` | $\tfrac12\log(\max(E_{t+h},\varepsilon))$ | Logaritmo de la raíz de la energía wavelet puntual |
| `log_vol_wlt_acumulada` | $\tfrac12\log(\max(\sum_{j=1}^{h} E_{t+j},\varepsilon))$ | Logaritmo de la raíz de la energía acumulada |

El piso numérico es $\varepsilon=10^{-18}$. El término *spot* identifica aquí una barra puntual de 10 s. Ambas familias de objetivos son proxies observables. La varianza instantánea latente de BTC permanece sin observar.

| Horizonte | 10 s | 30 s | 1 min | 2 min | 3 min | 5 min | 10 min | 30 min | 1 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Barras futuras | 1 | 3 | 6 | 12 | 18 | 30 | 60 | 180 | 360 |

A 10 s, los objetivos puntual y acumulado de una misma familia coinciden por definición. A 2 min, por ejemplo, `r2_spot` usa sólo la barra 12 y `r2_acumulada` suma las barras 1 a 12.

### 2. Entrada, entorno y rutas

El código está preparado para Google Colab con Drive montado. Lee por defecto `/content/drive/MyDrive/Neural/BTC/LSTM+/BTC_1s_2023_2025.parquet`. La variable de entorno `BTC_PARQUET_PATH` permite usar otro archivo. La asignación `COL` identifica las columnas del Parquet.

| Dato | Nombre inicial | Uso |
|---|---|---|
| Tiempo | `timestamp` | Orden cronológico y alineación UTC. Si la época es numérica, definir `TIME_UNIT` como `s`, `ms`, `us` o `ns`. |
| Precio | `close` | Logretornos de 1 s, retornos firmados de 10 s y dos familias Fourier. |
| Volumen | `volume` | Suma de volumen por barra y medidas exponenciales por horizonte. |
| Microestructura | `spread` o `bid` y `ask` | Spread medio observado. Las memorias ricas requieren cobertura válida. |

DuckDB usa cuatro hilos, límite de 8 GB y disco local para temporales. PyArrow dispone de cuatro hilos de CPU y cuatro de E/S. El código comprueba las asignaciones de Arrow en puntos del procesamiento. Los datos se preparan en bloques de seis horas y las matrices de características se guardan en archivos mapeados en disco bajo `/content/btc_lstm_10s_v1`. El consumo total también incluye pandas, NumPy, PyTorch, XGBoost y las matrices de comparación. El límite de DuckDB y el control de Arrow cubren partes distintas del proceso.

La LSTM y XGBoost utilizan CUDA cuando está disponible y `MASTER['gpu']` está activo. DuckDB, el cálculo de características y los modelos econométricos trabajan en CPU. La celda inicial contiene la instalación de dependencias y el montaje de Drive.

### 3. Cómo se construyen las explicativas

**Tiempo y calidad.** El pipeline comprueba duplicados y marcas fuera de la grilla de segundos. Reindexa para detectar segundos faltantes. El cálculo de retornos necesita precios positivos y continuidad. Los filtros wavelet se reinician tras segmentos inválidos. Cada origen exige un prefijo utilizable y observaciones futuras para cubrir la hora completa. Esto también condiciona la muestra evaluada a horizontes cortos.

**Wavelet causal.** Se aplica MODWT db4 de tres niveles al retorno firmado de 10 s, con convolución unilateral y filtros dilatados. El calentamiento es de 49 barras. Se conservan los detalles `j1–j3`, la aproximación `a3`, los cuadrados de los coeficientes y sus medias retrospectivas de tres barras. La suma de los detalles suavizados produce `detail`; al incorporar la energía de aproximación se obtiene `total_energy`.

**RV, volumen y calendario.** La entrada incluye la RV de la barra cerrada, RV rezagada una barra y a cada $h$, medias de RV de una hora y un día, volumen en escala `log1p`, volumen suavizado y dos filtros de RV por horizonte. El calendario UTC codifica cíclicamente hora, día de la semana, día del mes y mes, e incluye un indicador de fin de semana.

**Dos familias Fourier.** Ambas resumen la misma duración de seis horas. La familia `1s` utiliza 21.600 incrementos nativos y la familia `10s` utiliza 2.160. La implementación adapta los cortes $N,M$ por bloque, estima coeficientes de varianza por convolución y reconstruye con pesos de Fejér. Publica los descriptores al cierre del bloque completo. Entre cierres, las predicciones sólo pueden consultar el último bloque publicado. El vector incluye la última estimación interior, su logaritmo con piso, estadísticas de trayectoria, partes real e imaginaria del primer coeficiente, magnitud, energías por banda y cortes elegidos. La estimación de varianza se expresa por barra de 10 s en ambas familias. [Método de Mancino, Mariotti y Toscano](https://arxiv.org/abs/2209.08967)

### 4. División temporal y controles de información

- **Partición final.** El primer 70 % de la grilla se destina a entrenamiento, el 15 % siguiente a validación y el último 15 % a test. Los porcentajes se aplican al tiempo disponible. El número de ejemplos efectivos depende de huecos, calentamiento y disponibilidad de cada canal.
- **Walk-forward.** Por defecto se usan tres evaluaciones sucesivas entre el 50 % y el 85 % de la grilla. Antes de cada evaluación se entrena con el historial anterior y se reserva su último 15 % para validar. Las ventanas de evaluación son disjuntas.
- **Orígenes.** La configuración inicial usa 48 barras de entrada y un origen cada 48 barras, ambos equivalentes a ocho minutos. Al agregar `6` a `strides` se emite también una predicción por minuto. En ambas cadencias se conserva el horizonte máximo de una hora. La secuencia puede usar contexto anterior al comienzo de la partición y toda su etiqueta futura debe terminar dentro de ella.
- **Escalado.** Los centros, escalas y unidades de salida se ajustan con una muestra de entrenamiento del fold. El escalador predeterminado es robusto; `standard` permite evaluar estandarización. El código limita a ±30 las características escaladas.
- **Memoria.** Los candidatos se espacian al menos una longitud de contexto más el horizonte máximo. La búsqueda consulta únicamente episodios cuya continuación completa terminó antes del contexto actual. En evaluación, el banco puede incorporar episodios de evaluación anteriores que ya maduraron. El protocolo corresponde a una memoria que se actualiza con el tiempo.

### 5. Modelos y experimentos

El registro contiene **24 experimentos**. Con los switches iniciales están activos 18. Los seis controles opcionales son `vecinos`, `sin_global`, `sin_wavelet`, `sin_fourier`, `cabezas_libres` y `separados`.

| Experimentos | Qué se compara |
|---|---|
| `persistencia`, `media` | Última RV o energía observada prolongada al futuro y media histórica de cada etiqueta. |
| `ar_bic`, `har`, `garch` | AR con órdenes candidatos 1, 2, 5 y 10 y selección por BIC; regresión HAR directa por etiqueta; GARCH(1,1) sobre raíces de RV y energía con signo del retorno. |
| `ewma`, `ema` | Suavizado específico de cada horizonte. EWMA usa semivida de $h$ barras y EMA usa *span* de $h$ barras. |
| `xgboost` | Un modelo de árboles potenciados por combinación de objetivo y horizonte, es decir, 36 ajustes por configuración. Profundidad 6, hasta 2.000 árboles, tasa 0,05 y parada temprana de 50 rondas con validación. |
| `lstm`, `multiescala` | Encoder de 10 s y variante de dos LSTM. La segunda rama recibe promedios de grupos de seis barras del mismo prefijo y aporta una representación a resolución de un minuto. |
| `mem_simple`, `mem_cruzada` | Descriptores de la trayectoria Fourier. La primera atención pondera por similitud explícita. La segunda incorpora afinidad aprendida entre el estado LSTM y las claves de los vecinos. |
| `rica_simple`, `rica_cruzada` | Añaden cuatro estimaciones Fourier previas, volumen, spread y asimetría de retornos. Los cuatro rezagos corresponden a bloques de seis horas. |
| `kernel_simple`, `kernel_cruzada`, `kernel_rica_simple`, `kernel_rica_cruzada` | Repiten los cuatro diseños de memoria y añaden una afinidad angular construida con núcleos de Dirichlet y Fejér. |
| `vecinos`, `sin_global`, `sin_wavelet`, `sin_fourier` | Promedio de continuaciones por similitud, ablación del resumen histórico global y ablaciones de los canales de la LSTM. |
| `cabezas_libres`, `separados` | Salidas puntuales y acumuladas con penalización de incoherencia, o redes ajustadas por separado para cada tarea. |

**Arquitectura neural.** La LSTM principal usa 48 unidades, una capa y dropout de 0,10 antes de la salida. Para RV y energía wavelet genera sendas trayectorias directas de 360 pasos. En cada trayectoria una masa total positiva se distribuye con softmax. La acumulada a $h$ es la suma de los primeros $h$ pasos, de modo que la coherencia se cumple por construcción. La pérdida predeterminada combina QLIKE para los pasos individuales y para las acumulaciones normalizadas por horizonte. Los switches de pérdida permiten explorar MSE y error logarítmico. El entrenamiento usa AdamW, tasa 0,001, lotes de 128, clipping por norma a 1, hasta 12 épocas y paciencia de 3. La validación selecciona los pesos que se evalúan.

**Claves, valores y fusión.** Cada clave representa el contexto del episodio histórico. Su valor contiene las 36 etiquetas de su continuación. La configuración inicial busca ocho vecinos entre un máximo de 256 candidatos distribuidos por el historial elegible. La atención combina similitud, temperatura y penalización por antigüedad. La rama global calcula la media de las continuaciones históricas elegibles. Una compuerta aprendida fusiona el resumen de memoria con el estado actual. Comparar una variante con núcleos contra su réplica con la misma clave y atención permite aislar el efecto de esa afinidad.

### 6. Cómo controlar una corrida

1. En **Configuración y switches maestros**, revisar `SOURCE`, `COL`, `TIME_UNIT`, los canales disponibles y la carpeta de salida.
2. En `MASTER`, elegir familias, cadencias, semillas y etapas. Los valores iniciales habilitan construcción de caché, ajuste, tres folds walk-forward, comparaciones, TreeSHAP, GPU y guardado. Las semillas iniciales son 42 y 73.
3. En `SWITCH`, activar los experimentos de interés. Cada sección registra su propia configuración. Cambiar unidades, pérdida, regularización o hiperparámetros de memoria en la sección del modelo que se desea comparar.
4. Ejecutar las definiciones en orden. La última celda, **Control maestro**, inicia la corrida. Cada combinación se identifica por familia Fourier, cadencia, fold, experimento y semilla.
5. Para reutilizar la caché local, establecer `build_cache=False` en un entorno que ya la conserve. Se verifica su firma contra el archivo fuente y la configuración. Para rehacer sólo comparaciones, indicar la carpeta de una corrida completa en `PREVIOUS_RUN`, activar `compare` y establecer `fit=False`.

La matriz inicial incluye múltiples ajustes por familia, semilla y fold. El registro de estado permite distinguir una configuración completada de otra omitida por cobertura insuficiente. Las variantes ricas necesitan observaciones válidas de spread y cuatro bloques previos utilizables. El umbral de ejecución es de 32 orígenes como mínimo en cada partición usada.

### 7. Resultados y métricas

Con `save=True`, cada corrida crea un subdirectorio con marca temporal UTC en `LSTM+/r2/resultados LSTM_10seg_2325_v1/`. Con guardado local se usa el directorio temporal de trabajo. La estructura principal es

```text
<corrida>/
  maestro.json
  estado.csv
  manifest.csv
  <familia>/paso_<cadencia>/<fold>/<experimento>/seed_<semilla>/
    parametros.json
    <particion>.parquet
    <particion>_metricas.csv
  comparaciones/<test o walkforward>/stride_<cadencia>_seed_<semilla>/
```

Los Parquet contienen el origen, tiempo UTC en segundos Unix, régimen, objetivo, horizonte en segundos, valor observado y pronóstico. Las métricas tienen una fila por objetivo y horizonte. Las tablas individuales cubren train, val, test y las evaluaciones walk-forward que correspondan al fold. Las comparaciones globales se restringen a test y walk-forward.

| Métrica | Interpretación |
|---|---|
| `NSE_R2` | $1-\sum(y-\hat y)^2/\sum(y-\bar y)^2$. Puede ser negativa. Queda indefinida si el objetivo es constante. |
| `RMSE`, `MAE` | Error cuadrático medio en raíz y error absoluto medio, expresados en la escala propia de cada etiqueta. |
| `Durbin_Watson` | Dependencia descriptiva de los errores. El numerador sólo incorpora diferencias consecutivas de la misma cadencia y horizonte. |
| `QLIKE` | $\log f+v/f$, con pronóstico de varianza positivo. Para las etiquetas log-wavelet se vuelve a la escala de energía mediante $\exp(2y)$. |
| `MARE` | Error relativo absoluto con piso derivado de train. También se informa la fracción afectada y la sensibilidad al multiplicar el piso por diez. |

**Comparación emparejada.** `comparacion_pareada.csv` compara sobre la intersección de orígenes de los modelos disponibles. `regimen_y_sesion.csv` desglosa el MAE por tres regímenes de RV y sesiones UTC de ocho horas. Los cortes de régimen proceden de los terciles de la RV horaria de entrenamiento. El número de casos puede bajar al incorporar una variante con menor cobertura.

**Errores, predicciones y embeddings.** Los archivos `cor_error_*` y `cor_pred_*` separan la correlación de errores de la correlación de pronósticos. Los archivos `embedding_*` representan cada modelo en dos componentes a partir de la matriz de correlación de sus predicciones e incluyen la fracción de variación explicada. El bootstrap estima diferencias de MSE respecto de persistencia mediante 300 remuestreos de días UTC completos. Un diferencial negativo favorece al modelo en esa muestra. La incertidumbre depende de cuántos días haya y de la persistencia entre días.

**Interpretabilidad.** XGBoost guarda la media del valor absoluto de TreeSHAP por característica, objetivo y horizonte sobre una muestra del test de hasta 1.000 orígenes. Para `r2_spot` a 120 s también guarda un gráfico *beeswarm*. Las atribuciones describen las predicciones de los árboles; una interpretación causal requeriría otro diseño.

### 8. Límites para leer el experimento

Las familias Fourier mantienen fija la duración y cambian la resolución de los retornos. Las comparaciones de memoria requieren controlar también la disponibilidad de microestructura. Un pronóstico emitido cada ocho minutos se solapa con otros para horizontes superiores a esa cadencia. Por eso interesan el tamaño efectivo, la cobertura temporal y la comparación emparejada además de la métrica puntual. La implementación registra configuraciones, predicciones y métricas; el rendimiento, el tiempo de cómputo y la memoria máxima deben establecerse con una corrida identificada.

## Verificación de esta publicación

[Informe estático por archivo](docs/validation.json). Valida estructura y sintaxis; no sustituye la ejecución con datos ni la evaluación de los modelos.
