"""Job diario: actualiza datos, pronostica MAÑANA hora a hora y mide los pronósticos pasados.

Salida en docs/ (se publica con GitHub Pages):
  - pronosticos.csv  historial de todos los pronósticos emitidos (nunca se reescriben)
  - index.html       página con el pronóstico de mañana y el error de los días ya verificados
  - grafica.png

Uso: python src/pronosticar.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import datos  # noqa: E402
from modelo import ATRASO_DIAS, cargar, entrenar, predecir  # noqa: E402

DOCS = Path("docs")
HIST = DOCS / "pronosticos.csv"
TZ = ZoneInfo("America/Bogota")


def main():
    DOCS.mkdir(exist_ok=True)
    datos.DATA.mkdir(exist_ok=True)
    datos.actualizar_demanda()
    datos.actualizar_clima()
    dem, clima = cargar()

    hoy = datetime.now(TZ).date()
    manana = pd.Timestamp(hoy) + pd.Timedelta(days=1)
    ultimo_dato = dem.index.max().normalize()
    # Si XM se atrasa más de lo normal, no se inventa: se avisa y no se pronostica
    atraso = (manana - ultimo_dato).days
    horas = pd.date_range(manana, manana + pd.Timedelta(hours=23), freq="h")

    hist = pd.read_csv(HIST, parse_dates=["fecha_hora", "emitido"]) if HIST.exists() else pd.DataFrame()
    if atraso <= ATRASO_DIAS and (hist.empty or manana not in set(hist.fecha_hora.dt.normalize())):
        modelos = entrenar(dem, clima, hasta=ultimo_dato + pd.Timedelta(days=1))
        P = predecir(modelos, dem, clima, horas).reset_index(names="fecha_hora")
        P["emitido"] = pd.Timestamp(hoy)
        hist = pd.concat([hist, P[["fecha_hora", "emitido", "gradient_boosting", "red_neuronal", "semana_pasada"]]])
        hist.to_csv(HIST, index=False)
    elif atraso > ATRASO_DIAS:
        print(f"XM va {atraso - 1} días atrasado (normal: {ATRASO_DIAS - 1}). No se pronostica hoy.")
    if hist.empty:
        return

    # Verificación: pronósticos de días que ya tienen dato real
    hist["real"] = dem.reindex(hist.fecha_hora).to_numpy()
    ver = hist.dropna(subset=["real"]).copy()
    ver["dia"] = ver.fecha_hora.dt.normalize()
    resumen = []
    for dia, g in ver.groupby("dia"):
        fila = {"dia": str(dia.date())}
        for m in ("gradient_boosting", "red_neuronal", "semana_pasada"):
            fila[m] = round(float((abs(g[m] - g.real) / g.real).mean() * 100), 2)
        resumen.append(fila)
    resumen = resumen[-30:]

    # Gráfica: mañana + últimos 7 días verificados
    fig, ax = plt.subplots(figsize=(11, 4))
    reciente = hist[hist.fecha_hora >= manana - pd.Timedelta(days=7)]
    real = dem[dem.index >= manana - pd.Timedelta(days=7)]
    ax.plot(real.index, real / 1000, color="black", lw=1.6, label="Real (XM)")
    ax.plot(reciente.fecha_hora, reciente.gradient_boosting / 1000, color="#1e4fd8", lw=1.4, label="Pronóstico (gradient boosting)")
    ax.plot(reciente.fecha_hora, reciente.semana_pasada / 1000, color="#999", lw=1, ls="--", label="Misma hora, semana pasada")
    ax.axvspan(manana, manana + pd.Timedelta(days=1), color="#ffe45c", alpha=0.25, label="Mañana")
    hueco_ini = dem.index.max() + pd.Timedelta(hours=1)
    if hueco_ini < manana:
        ax.axvspan(hueco_ini, manana, color="#dfe6ef", alpha=0.5)
        ax.text(hueco_ini + (manana - hueco_ini) / 2, ax.get_ylim()[0] + 0.05 * (ax.get_ylim()[1] - ax.get_ylim()[0]),
                "XM aún no publica\ncifras completas", ha="center", fontsize=8, color="#4f5d70")
    ax.set_ylabel("GWh por hora"); ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(DOCS / "grafica.png", dpi=120); plt.close(fig)

    manana_p = hist[hist.fecha_hora.dt.normalize() == manana]
    total = manana_p.gradient_boosting.sum() / 1000 if len(manana_p) else None
    pico = manana_p.loc[manana_p.gradient_boosting.idxmax()] if len(manana_p) else None
    estado = {"actualizado": datetime.now(TZ).strftime("%Y-%m-%d %H:%M"), "ultimo_dato_xm": str(ultimo_dato.date()),
              "manana": str(manana.date()), "total_gwh": round(total, 1) if total else None,
              "hora_pico": int(pico.fecha_hora.hour) if pico is not None else None,
              "verificados": resumen}
    (DOCS / "estado.json").write_text(json.dumps(estado, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_html(estado)
    print(json.dumps({k: v for k, v in estado.items() if k != "verificados"}, ensure_ascii=False))


def escribir_html(e):
    filas = "".join(
        f"<tr><td>{v['dia']}</td><td><b>{v['gradient_boosting']:.1f} %</b></td><td>{v['red_neuronal']:.1f} %</td>"
        f"<td>{v['semana_pasada']:.1f} %</td></tr>" for v in reversed(e["verificados"]))
    if e["verificados"]:
        n = len(e["verificados"])
        prom = {m: sum(v[m] for v in e["verificados"]) / n for m in ("gradient_boosting", "semana_pasada")}
        lineas = f"<p class='kpi'>Últimos {n} días verificados: error promedio <b>{prom['gradient_boosting']:.1f} %</b> frente a {prom['semana_pasada']:.1f} % de repetir la semana pasada.</p>"
    else:
        lineas = "<p class='kpi'>Todavía no hay días verificados: XM publica el dato real con unos 3 días de atraso.</p>"
    cabeza = (f"<p class='big'>{e['total_gwh']:.1f} GWh</p><p>Demanda total pronosticada para el <b>{e['manana']}</b>, "
              f"con el pico a las {e['hora_pico']}:00.</p>") if e["total_gwh"] else "<p>Hoy no se emitió pronóstico (XM más atrasado de lo normal).</p>"
    html = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pronóstico de demanda de energía · Colombia</title>
<style>
:root{{--ink:#0e1b2c;--muted:#4f5d70;--paper:#f7f9fc;--line:#dfe6ef;--cobalt:#1e4fd8}}
@media (prefers-color-scheme:dark){{:root{{--ink:#e8eef6;--muted:#a3b1c4;--paper:#0d1420;--line:#233044;--cobalt:#6f97ff}}}}
body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",sans-serif}}
main{{max-width:900px;margin:0 auto;padding:32px 16px}} h1{{font-size:26px;margin:0 0 4px}} .muted{{color:var(--muted);font-size:14px}}
.big{{font-size:44px;font-weight:700;margin:18px 0 0}} .kpi{{border-left:4px solid var(--cobalt);padding-left:12px}}
img{{width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:#fff}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border-bottom:1px solid var(--line);padding:6px;text-align:left}}
a{{color:var(--cobalt)}}
</style></head><body><main>
<h1>¿Cuánta energía va a consumir Colombia mañana?</h1>
<p class="muted">Se actualiza solo cada mañana · última actualización {e['actualizado']} (hora Colombia) · último dato real de XM: {e['ultimo_dato_xm']}</p>
{cabeza}
<img src="grafica.png" alt="Demanda real de los últimos días y pronóstico de mañana">
{lineas}
<h2>Pronósticos verificados</h2>
<p class="muted">Error porcentual absoluto medio por hora (MAPE). Cada pronóstico se emitió antes del día y nunca se reescribe.</p>
<table><tr><th>Día</th><th>Gradient boosting</th><th>Red neuronal</th><th>Semana pasada</th></tr>{filas}</table>
<p class="muted">Datos: demanda comercial del sistema de XM y temperatura de Open-Meteo. Proyecto de <a href="https://sergioandreslopez.com">Sergio Andrés López</a> · <a href="https://github.com/Ser911af/energia-pronostico">código</a>.</p>
</main></body></html>"""
    (DOCS / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
