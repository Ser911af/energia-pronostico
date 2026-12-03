# ¿Cuánta energía va a consumir Colombia mañana?

> **EN · Next-day electricity demand forecast for Colombia.** Every morning a GitHub Action pulls public data from XM (the grid operator) and Open-Meteo, forecasts tomorrow hour by hour, and scores every past forecast against the real numbers on a public page. Over the last year, gradient boosting cut the hourly error from **3.4 % to 2.0 %** versus "same hour last week", and on public holidays from **11 % to 2.4 %**.

**Página en vivo:** https://ser911af.github.io/energia-pronostico/ (se actualiza sola cada mañana)

**Decisión que apoya:** cuánta energía comprar o programar para mañana, hora a hora. Es el mismo problema que cuánto inventario pedir o cuánto personal programar: anticipar la demanda con los datos que de verdad se tienen a la mano.

![Errores](reports/errores.png)

## Cómo funciona
- **Datos:** demanda comercial del sistema de XM, hora a hora desde 2018 (API pública), y temperatura de Barranquilla, Medellín, Bogotá y Cali (Open-Meteo, sin API key). Los festivos de Colombia salen de la librería `holidays`.
- **Modelo:** gradient boosting y una red neuronal (MLP) que predicen la **razón** entre la demanda de cada hora y el promedio reciente. Así no se rompen con el crecimiento de la demanda: de 190 GWh por día en 2018 a 243 en 2026.
- **Job diario** (`.github/workflows/diario.yml`): a las 6:00 a. m. de Colombia actualiza los datos, pronostica mañana, guarda el pronóstico (nunca se reescribe) y compara los anteriores con lo que pasó.

## Lo que hubo que resolver
1. **XM publica cifras preliminares.** Los últimos días llegan incompletos (unos 57 GWh en lugar de 260) y se corrigen después. El job vuelve a descargar siempre los últimos 10 días y descarta los días incompletos. Sin eso, el pronóstico de mañana se iba hacia abajo sin razón.
2. **Solo se usa lo que de verdad se conoce.** Las cifras completas llegan unos 5 días tarde, así que para pronosticar el día T el modelo solo usa demanda hasta T-6. La prueba del último año sigue esa misma regla y reentrena cada mes.
3. **Los festivos.** Repetir la semana pasada falla justo ahí (11 % de error). El modelo sabe si mañana o el mismo día de la semana pasada fue festivo.

## Resultado (prueba: 2025-11-28 a 2026-11-27)

| | Repetir la semana pasada | Red neuronal | **Gradient boosting** |
|---|---|---|---|
| Error por hora (MAPE) | 3,4 % | 2,2 % | **2,0 %** |
| En festivos | 11,0 % | 3,2 % | **2,4 %** |
| Error en el total del día | 3,1 % | 1,9 % | **1,7 %** |

**Límite honesto:** en la prueba se usó la temperatura observada en lugar de la pronosticada, lo que favorece un poco al modelo. Por eso la página en vivo es la medida real: cada pronóstico queda registrado antes del día y se compara cuando XM publica la cifra completa.

## Cómo correrlo
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # en Mac: .venv/bin/python
.venv/Scripts/python src/datos.py        # descarga incremental
.venv/Scripts/python src/evaluar.py      # prueba del último año (~20 min)
.venv/Scripts/python src/pronosticar.py  # pronóstico de mañana y página en docs/
```

---
Datos: XM S.A. E.S.P. (demanda comercial) y Open-Meteo (CC BY 4.0).
Autor: Sergio Andrés López · [sergioandreslopez.com](https://sergioandreslopez.com) · Licencia MIT (el código).
