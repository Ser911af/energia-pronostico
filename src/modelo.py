"""Pronóstico hora a hora de la demanda de energía de Colombia para MAÑANA.

Escenario real: XM publica cifras preliminares a los ~3 días y completas a los ~5, así que para
pronosticar el día T solo se usa demanda completa hasta el día T-6. Todas las variables respetan esa regla.

Modelos comparados (último año como prueba):
  - "semana pasada": la misma hora del mismo día de la semana anterior (lo que haría alguien sin modelo)
  - gradient boosting
  - red neuronal (MLP)
El modelo predice la RAZÓN entre la demanda y el promedio de los últimos 7 días conocidos a esa hora,
así no se rompe con el crecimiento de la demanda año a año.
"""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")
ATRASO_DIAS = 6          # día T usa demanda hasta T-6 (XM publica cifras completas ~5 días después)
FESTIVOS = holidays.country_holidays("CO", years=range(2017, 2031))


def cargar():
    d = pd.read_csv(DATA / "demanda_horaria.csv", parse_dates=["fecha_hora"], index_col="fecha_hora")["demanda_mwh"]
    c = pd.read_csv(DATA / "temperatura_horaria.csv", parse_dates=["fecha_hora"], index_col="fecha_hora")
    return d, c


def es_festivo(fechas):
    return np.array([f in FESTIVOS for f in pd.DatetimeIndex(fechas).date], dtype=np.int8)


def variables(dem: pd.Series, clima: pd.DataFrame, horas: pd.DatetimeIndex) -> pd.DataFrame:
    """Variables para pronosticar las `horas` indicadas, usando solo demanda con ATRASO_DIAS de antigüedad."""
    dia = horas.normalize()
    X = pd.DataFrame(index=horas)
    X["hora"] = horas.hour
    X["dia_semana"] = horas.dayofweek
    X["mes"] = horas.month
    X["dia_anio"] = horas.dayofyear
    X["festivo"] = es_festivo(dia)
    X["festivo_semana_pasada"] = es_festivo(dia - pd.Timedelta(days=7))
    X["puente"] = ((X["dia_semana"] == 0) & (X["festivo"] == 1)).astype(np.int8)
    # Lags de la misma hora, todos con al menos ATRASO_DIAS de antigüedad
    for k in (ATRASO_DIAS, 7, 14, 21, 28, 364):
        X[f"dem_d-{k}"] = dem.reindex(horas - pd.Timedelta(days=k)).to_numpy()
    ultimos = [dem.reindex(horas - pd.Timedelta(days=k)).to_numpy() for k in range(ATRASO_DIAS, ATRASO_DIAS + 7)]
    X["ref_7d"] = np.nanmean(np.vstack(ultimos), axis=0)
    diaria = dem.resample("D").sum()
    X["dem_dia_ref"] = diaria.reindex(dia - pd.Timedelta(days=ATRASO_DIAS)).to_numpy()
    X["tendencia_28d"] = diaria.rolling(28).mean().reindex(dia - pd.Timedelta(days=ATRASO_DIAS)).to_numpy()
    for c in clima.columns:
        X[c] = clima[c].reindex(horas).to_numpy()
    X["temp_media"] = X[list(clima.columns)].mean(axis=1)
    # todo en razón al nivel reciente
    for c in [c for c in X.columns if c.startswith("dem_d-")] + ["tendencia_28d"]:
        X[c] = X[c] / X["ref_7d"]
    X["dem_dia_ref"] = X["dem_dia_ref"] / (24 * X["ref_7d"])
    return X


def entrenar(dem, clima, hasta):
    horas = dem.index[(dem.index >= "2018-02-01") & (dem.index < hasta)]
    X = variables(dem, clima, horas)
    y = dem.reindex(horas) / X["ref_7d"]
    ok = X.notna().all(axis=1) | X.drop(columns=["dem_d-364"]).notna().all(axis=1)
    gbm = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=600, max_leaf_nodes=31,
                                        min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    gbm.fit(X[ok], y[ok])
    Xm = X[ok].fillna(1.0)
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=200,
                                                       early_stopping=True, random_state=0))
    mlp.fit(Xm, y[ok])
    return gbm, mlp


def predecir(modelos, dem, clima, horas):
    gbm, mlp = modelos
    X = variables(dem, clima, horas)
    ref = X["ref_7d"]
    return pd.DataFrame({
        "gradient_boosting": gbm.predict(X) * ref,
        "red_neuronal": mlp.predict(X.fillna(1.0)) * ref,
        "semana_pasada": dem.reindex(horas - pd.Timedelta(days=7)).to_numpy(),
    }, index=horas)
