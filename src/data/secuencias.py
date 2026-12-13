import re
from pathlib import Path

import numpy as np
import pandas as pd

T = 8


def numero_frame(ruta):
    return int(re.search(r"(\d+)$", Path(ruta).stem).group(1))


def a_secuencias(X, y, info, T=T):
    """Corta cada video en ventanas de T fotogramas seguidos.

    Si al final sobran T // 2 o más fotogramas se agrega una ventana con los últimos T.
    Si el video tiene menos de T, se repite el último fotograma.
    Cada ventana conserva la fila (id_video, tipo_ataque, ...) de su primer fotograma.
    """
    X = X.reshape(-1, 64, 64, 3)
    y = np.asarray(y)
    info = info.reset_index(drop=True).copy()
    info["n"] = info["ruta_frame"].map(numero_frame)
    secuencias, etiquetas, primeras = [], [], []
    for _, grupo in info.sort_values(["id_video", "n"]).groupby("id_video", sort=False):
        indices = grupo.index.to_numpy()
        inicios = list(range(0, max(len(indices) - T, 0) + 1, T))
        if len(indices) > T and len(indices) - (inicios[-1] + T) >= T // 2:
            inicios.append(len(indices) - T)
        for inicio in inicios:
            ventana = indices[inicio:inicio + T]
            ventana = np.concatenate([ventana, np.repeat(ventana[-1], T - len(ventana))])
            secuencias.append(X[ventana])
            etiquetas.append(y[ventana[0]])
            primeras.append(ventana[0])
    info_secuencias = info.drop(columns="n").iloc[primeras].reset_index(drop=True)
    return np.stack(secuencias), np.array(etiquetas), info_secuencias
