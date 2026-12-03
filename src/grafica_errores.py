"""Gráfica para el caso: error del pronóstico de mañana, en días normales y en festivos."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

m = json.loads(Path("reports/metricas.json").read_text(encoding="utf-8"))
grupos = [("Todas las horas", m["error_horario_MAPE_%"]), ("Días festivos", m["error_en_festivos_MAPE_%"])]
series = [("semana_pasada", "Repetir la semana pasada", "#9aa5b1"), ("red_neuronal", "Red neuronal", "#8e9fd8"),
          ("gradient_boosting", "Gradient boosting", "#1e4fd8")]
x = np.arange(len(grupos)); w = 0.26
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (k, nombre, color) in enumerate(series):
    vals = [g[1][k] for g in grupos]
    b = ax.bar(x + (i - 1) * w, vals, w, label=nombre, color=color)
    ax.bar_label(b, labels=[f"{v:.1f} %" for v in vals], fontsize=9, padding=2)
ax.set_xticks(x, [g[0] for g in grupos]); ax.set_ylabel("Error medio por hora (MAPE)")
ax.set_title(f"Pronóstico de mañana, hora a hora · prueba {m['periodo_prueba']}", fontsize=10)
ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("reports/errores.png", dpi=140)
