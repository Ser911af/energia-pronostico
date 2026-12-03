"""Prueba del último año: el modelo se entrena con todo lo anterior y pronostica cada día del año de prueba.

Para ser estrictos se reentrena cada mes (como haría el job diario en la práctica).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from modelo import ATRASO_DIAS, FESTIVOS, cargar, entrenar, predecir  # noqa: E402

R = Path("reports")


def main():
    R.mkdir(exist_ok=True)
    dem, clima = cargar()
    fin = dem.index.max().normalize()
    inicio = (fin - pd.DateOffset(years=1)).normalize() + pd.Timedelta(days=1)
    preds = []
    for mes_ini in pd.date_range(inicio, fin, freq="MS").insert(0, inicio).unique():
        mes_fin = min(mes_ini + pd.offsets.MonthBegin(1), fin + pd.Timedelta(days=1))
        # entrena solo con lo que se conocía al emitir el primer pronóstico del mes
        modelos = entrenar(dem, clima, hasta=mes_ini - pd.Timedelta(days=ATRASO_DIAS - 1))
        horas = pd.date_range(mes_ini, mes_fin - pd.Timedelta(hours=1), freq="h")
        preds.append(predecir(modelos, dem, clima, horas))
        print(f"{mes_ini.date()} listo", flush=True)
    P = pd.concat(preds)
    P = P[~P.index.duplicated()]
    P["real"] = dem.reindex(P.index)
    P = P.dropna()
    P.to_csv(R / "backtest_horario.csv")

    def mape(c, m=None):
        s = P if m is None else P[m]
        return round(float((abs(s[c] - s.real) / s.real).mean() * 100), 2)

    fest = np.array([d in FESTIVOS for d in P.index.date])
    modelos = ["semana_pasada", "gradient_boosting", "red_neuronal"]
    res = {
        "periodo_prueba": f"{P.index.min().date()} a {P.index.max().date()}",
        "error_horario_MAPE_%": {m: mape(m) for m in modelos},
        "error_en_festivos_MAPE_%": {m: mape(m, fest) for m in modelos},
        "error_diario_total_MAPE_%": {},
    }
    D = P.resample("D").sum()
    res["error_diario_total_MAPE_%"] = {m: round(float((abs(D[m] - D.real) / D.real).mean() * 100), 2) for m in modelos}
    (R / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
