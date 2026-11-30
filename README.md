# Goles esperados desde cero: Premier League 2015/16

Un modelo de goles esperados (xG) construido con una sola temporada de datos abiertos, evaluado contra el xG que publica StatsBomb para los mismos tiros.

**Pregunta.** ¿Cuánto se acerca un modelo hecho desde cero, con una temporada, al de un proveedor profesional?

**Respuesta corta.** Le gana a una regresión logística de distancia y ángulo, y pierde contra el modelo de StatsBomb. Las cifras exactas están en `publicado/metricas.json`.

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
uv run pytest -q                 # geometría y extracción de variables
uv run python -m src.descargar   # 380 partidos, 1,1 GB, desde el repositorio de StatsBomb
uv run python -m src.tiros       # data/derived/tiros.parquet
uv run python -m src.modelo      # publicado/*.json
```

La semilla es fija (`SEMILLA = 2016`). La integración continua repite todo el pipeline y falla si `publicado/` cambia.

## Limitaciones

- Una temporada y 9.817 tiros: el modelo no ve suficientes remates raros.
- La diferencia entre goles y xG mezcla definición, arqueros rivales y azar. No mide por sí sola la habilidad de un jugador.
- No conozco la especificación del modelo de StatsBomb; solo comparo predicciones.

Datos y licencia: ver [DATA.md](DATA.md).
