# Datos

| | |
| --- | --- |
| Fuente | StatsBomb Open Data |
| Repositorio | https://github.com/statsbomb/open-data |
| Competición | Premier League 2015/16 (`competition_id` 2, `season_id` 27), 380 partidos |
| Licencia | StatsBomb Public Data User Agreement (`LICENSE.pdf` en su repositorio) |

Condiciones que este proyecto respeta:

- **Uso para análisis e investigación.** Los resultados se pueden compartir públicamente.
- **Sin redistribución.** Este repositorio no incluye los datos: `src/descargar.py` los baja de la fuente y `data/` está en `.gitignore`.
- **Sin explotación comercial** de los datos ni del análisis derivado.
- **Crédito a StatsBomb** como fuente en todo lo que se publique.

La descarga revisa cada archivo antes de guardarlo (JSON válido, lista no vacía, `match_id` y `match_date` en los partidos, `type` en los eventos), lo escribe en un temporal que luego renombra y reintenta ante cortes de red. Un archivo truncado que quede en `data/raw` se vuelve a bajar.

Lo que sí se versiona, en `publicado/`, son resultados agregados del análisis: métricas, calibración y totales por equipo y jugador.
