# Goles esperados desde cero: Premier League 2015/16

Un modelo de goles esperados (xG) construido con una sola temporada de datos abiertos, evaluado contra el xG que publica StatsBomb para los mismos tiros.

**Pregunta.** ¿Cuánto se acerca un modelo hecho desde cero, con una temporada, al de un proveedor profesional?

**Respuesta corta.** Le gana a una regresión logística de distancia y ángulo, y pierde contra el modelo de StatsBomb. Las cifras exactas están en `publicado/metricas.json`.

## Resultado

Cifras de `publicado/metricas.json` y `publicado/analisis.json`. Conjunto de prueba: jornadas 29 a 38, 2.647 tiros y 263 goles (menos log loss y Brier es mejor; más AUC es mejor).

| Modelo | Log loss | Brier | AUC |
|---|---|---|---|
| Tasa base (sin variables) | 0,3241 | 0,0896 | 0,5000 |
| Logística: distancia y ángulo | 0,2879 | 0,0827 | 0,7535 |
| Este modelo (gradient boosting) | 0,2785 | 0,0786 | 0,7671 |
| StatsBomb | 0,2676 | 0,0759 | 0,7924 |

- **Le gana a la logística:** la diferencia de log loss es −0,0094 (IC del 95 % por remuestreo de partidos: −0,0176 a −0,0005), y el intervalo no toca el cero.
- **Pierde contra StatsBomb:** su log loss es 0,0109 mayor (IC del 95 %: 0,0046 a 0,0172).
- **Qué pesa:** barajar la geometría del tiro sube el log loss en 0,108; la posición de rivales y arquero, en 0,023; cuerpo y técnica, en 0,008; el contexto de la jugada casi nada (0,001, y el rango de las repeticiones llega a valores negativos).
- **Suerte o definición:** ninguno de los 20 equipos queda fuera del rango del 90 % de goles simulados, y solo 6 de 115 jugadores con al menos 30 tiros; por azar se esperaría cerca de uno de cada diez. El Arsenal hizo 61 goles con 68,6 de xG (−7,6), dentro de su rango (57 a 81).

Artículo: [ES](https://nicolasforero.pages.dev/escritos/xg-premier-league/) · [EN](https://nicolasforero.pages.dev/en/writing/xg-premier-league/).

## Diseño, fijado antes de mirar el conjunto de prueba

- Solo tiros que no son penales.
- Entrenamiento con las jornadas 1 a 28; prueba con las jornadas 29 a 38.
- Hiperparámetros fijos, sin búsqueda. El conjunto de prueba se usa una sola vez.
- Incertidumbre: remuestreo por partido (2.000 repeticiones) sobre la diferencia de log loss.
- Para las tablas por equipo y jugador, cada partido lo predice un modelo que no lo vio (validación cruzada en 5 grupos de partidos).


## Datos y atribución

Datos de [StatsBomb Open Data](https://github.com/statsbomb/open-data) (Premier League 2015/16), usados según su [acuerdo de uso](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf), que pide citar a StatsBomb como fuente. Gracias a StatsBomb por publicarlos. Este repositorio no redistribuye los datos: `src/descargar.py` los baja de su repositorio, y aquí solo se publican resultados agregados (por equipo, jugador y tramo).

## Análisis adicionales (`src/analisis.py`, en `publicado/analisis.json`)

- **Qué pesa:** en el conjunto de prueba se baraja un grupo de variables a la vez y se mide cuánto empeora el log loss.
- **Distancia:** xG medio de cada modelo y tasa de gol observada por tramos de distancia, en metros.
- **Suerte o definición:** si cada tiro fuera gol con la probabilidad del modelo, se simula 20.000 veces cuántos goles haría cada equipo y cada jugador con al menos 30 tiros, y se cuenta cuántos quedan fuera del rango del 90 %. Si el azar lo explicara todo, quedaría fuera cerca de uno de cada diez.

## Variables

Todas se conocen en el instante del remate: distancia y ángulo al arco, parte del cuerpo, técnica, tipo de jugada, si fue de primera, bajo presión o mano a mano, y la posición de rivales y arquero en el cuadro congelado (defensores dentro del cono de tiro, rival más cercano, distancia del arquero al arco). Quedan fuera el destino del balón y cualquier dato posterior.

## Correrlo

Requiere Python 3.13 y [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run pytest -q                 # geometría, extracción de variables y descarga (sin red)
uv run python -m src.descargar   # 380 partidos, 1,1 GB, desde el repositorio de StatsBomb; valida cada JSON y reintenta
uv run python -m src.tiros       # data/derived/tiros.parquet
uv run python -m src.modelo      # publicado/*.json
```

La semilla es fija (`SEMILLA = 2016`). La integración continua repite todo el pipeline y falla si `publicado/` cambia.

## Limitaciones

- Una temporada y 9.817 tiros: el modelo no ve suficientes remates raros.
- La diferencia entre goles y xG mezcla definición, arqueros rivales y azar. No mide por sí sola la habilidad de un jugador.
- No conozco la especificación del modelo de StatsBomb; solo comparo predicciones.

Datos y licencia: ver [DATA.md](DATA.md).
