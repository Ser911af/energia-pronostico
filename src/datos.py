"""Descarga incremental: demanda horaria de XM (Colombia) y temperatura de Open-Meteo.

- XM (API pública servapibi.xm.com.co), métrica DemaCome = demanda comercial del sistema, kWh por hora.
  Publica con ~3 días de atraso. Pide de a 30 días.
- Open-Meteo: temperatura horaria de Barranquilla, Medellín, Bogotá y Cali (archivo histórico
  para el pasado y pronóstico para los próximos días). Sin API key.

Uso: python src/datos.py   (solo baja lo que falta)
"""
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

DATA = Path("data")
DEMANDA = DATA / "demanda_horaria.csv"
CLIMA = DATA / "temperatura_horaria.csv"
INICIO = date(2018, 1, 1)
CIUDADES = {"barranquilla": (10.96, -74.80), "medellin": (6.25, -75.56), "bogota": (4.71, -74.07), "cali": (3.45, -76.53)}
TZ = "America/Bogota"
ESPERAS = (10, 30)   # segundos entre intentos: 3 intentos en total


def pedir(metodo: str, url: str, **kw) -> requests.Response:
    """GET/POST con reintentos ante caídas cortas del servicio.

    Reintenta solo lo pasajero: timeout, conexión caída, 429 y 5xx. Un 4xx
    (petición mal hecha) falla de una, porque repetirla da lo mismo.
    El 2026-12-04 Open-Meteo no respondió en 120 s y el pronóstico del día
    se perdió; al día siguiente funcionó igual que siempre.
    """
    kw.setdefault("timeout", 60)
    for intento, espera in enumerate((*ESPERAS, None), start=1):
        try:
            r = requests.request(metodo, url, **kw)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
            error = f"HTTP {r.status_code}"
        except (requests.Timeout, requests.ConnectionError) as e:
            error = type(e).__name__
        if espera is None:
            raise RuntimeError(f"{url}: falló {intento} veces, la última por {error}")
        print(f"  {url}: {error}, reintento {intento} en {espera} s")
        time.sleep(espera)


def bajar_xm(desde: date, hasta: date) -> pd.DataFrame:
    filas = []
    d = desde
    while d <= hasta:
        h = min(d + timedelta(days=29), hasta)
        r = pedir("POST", "https://servapibi.xm.com.co/hourly",
                  json={"MetricId": "DemaCome", "StartDate": str(d), "EndDate": str(h), "Entity": "Sistema"})
        for item in r.json().get("Items", []):
            vals = item["HourlyEntities"][0]["Values"]
            for k in range(1, 25):
                v = vals.get(f"Hour{k:02d}")
                if v not in (None, ""):
                    filas.append({"fecha_hora": pd.Timestamp(item["Date"]) + pd.Timedelta(hours=k - 1),
                                  "demanda_mwh": float(v) / 1000})
        d = h + timedelta(days=1)
    return pd.DataFrame(filas)


def quitar_dias_incompletos(df: pd.DataFrame) -> pd.DataFrame:
    """Quita días finales con cifras preliminares (menos del 60 % de la mediana de los 14 días previos)."""
    diaria = df.set_index("fecha_hora").demanda_mwh.resample("D").agg(["sum", "count"])
    ref = diaria["sum"].shift(1).rolling(14, min_periods=7).median()
    malos = diaria.index[(diaria["count"] < 24) | (diaria["sum"] < 0.6 * ref)]
    malos = [d for d in malos if d >= diaria.index.max() - pd.Timedelta(days=15)]   # solo la cola reciente
    if malos:
        print("días preliminares descartados:", [str(d.date()) for d in malos])
    return df[~df.fecha_hora.dt.normalize().isin(malos)]


def actualizar_demanda() -> pd.DataFrame:
    viejo = pd.read_csv(DEMANDA, parse_dates=["fecha_hora"]) if DEMANDA.exists() else pd.DataFrame()
    # XM publica primero cifras preliminares y las corrige después: se re-bajan siempre los últimos 10 días
    desde = INICIO if viejo.empty else (viejo.fecha_hora.max() - pd.Timedelta(days=10)).date()
    nuevo = bajar_xm(desde, date.today())
    df = pd.concat([viejo, nuevo]).drop_duplicates("fecha_hora", keep="last").sort_values("fecha_hora")
    df = quitar_dias_incompletos(df)
    df.to_csv(DEMANDA, index=False)
    print(f"demanda: {len(df)} horas, hasta {df.fecha_hora.max()}")
    return df


def bajar_clima(url: str, params: dict) -> pd.DataFrame:
    cols = {}
    for ciudad, (lat, lon) in CIUDADES.items():
        r = pedir("GET", url, params={"latitude": lat, "longitude": lon, "hourly": "temperature_2m",
                                      "timezone": TZ, **params})
        j = r.json()["hourly"]
        cols[f"temp_{ciudad}"] = pd.Series(j["temperature_2m"], index=pd.to_datetime(j["time"]))
    out = pd.DataFrame(cols); out.index.name = "fecha_hora"
    return out


def actualizar_clima() -> pd.DataFrame:
    viejo = pd.read_csv(CLIMA, parse_dates=["fecha_hora"], index_col="fecha_hora") if CLIMA.exists() else pd.DataFrame()
    # el archivo histórico llega con ~5 días de atraso: se re-baja siempre la última semana
    desde = INICIO if viejo.empty else (viejo.dropna().index.max() - pd.Timedelta(days=10)).date()
    hist = bajar_clima("https://archive-api.open-meteo.com/v1/archive",
                       {"start_date": str(desde), "end_date": str(date.today() - timedelta(days=1))})
    prono = bajar_clima("https://api.open-meteo.com/v1/forecast", {"past_days": 7, "forecast_days": 3})
    # prioridad: observado (histórico) > pronóstico > lo que ya había; los vacíos no pisan datos
    df = hist.combine_first(prono)
    if not viejo.empty:
        df = df.combine_first(viejo)
    df = df.sort_index()
    df.to_csv(CLIMA)
    print(f"clima: {len(df)} horas, hasta {df.index.max()}")
    return df


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    actualizar_demanda()
    actualizar_clima()
