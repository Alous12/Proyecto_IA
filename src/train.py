import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data.dataset import cargar_datos
from src.data.secuencias import a_secuencias
from src.evaluate import evaluar_modelo, guardar_predicciones
from src.metrics import calcular_metricas, elegir_umbral

MODELOS = ["cnn", "cnn_gru", "cnn_lstm"]
MODELOS_RECURRENTES = ["cnn_gru", "cnn_lstm"]
HIPERPARAMETROS_POR_DEFECTO = {
    "modelo": "cnn", "lr": 1e-3, "lote": 128, "epocas": 20, "paciencia": 5, "balancear": True,
    "fuente": "lcc", "fuente_test": None, "test_todo": False, "tamano": 64, "color": "rgb",
    "semilla": config.SEMILLA, "verbose": True, "nombre": None,
}


def calcular_peso_real(y):
    n_reales = np.sum(y == config.ETIQUETA_REAL)
    return float(np.sum(y == config.ETIQUETA_ATAQUE) / n_reales) if n_reales > 0 else 1.0


def obtener_modelo(nombre):
    if nombre == "cnn":
        from src.models import cnn
        return cnn
    from src.models import cnn_rnn
    return cnn_rnn


def nombre_experimento(h):
    partes = [h["modelo"], str(h["tamano"]), h["color"]]
    if h["fuente_test"] != h["fuente"]:
        partes.append(f"test-{h['fuente_test']}")
    return "_".join(partes)


def cargar_conjuntos(h):
    datos = {s: cargar_datos(s, h["fuente"], h["tamano"], h["color"]) for s in ["train", "val"]}
    if h["fuente_test"] == h["fuente"]:
        datos["test"] = cargar_datos("test", h["fuente"], h["tamano"], h["color"])
        return a_secuencias_si_recurrente(datos, h)
    partes = [cargar_datos(s, h["fuente_test"], h["tamano"], h["color"], estadisticas_de=h["fuente"])
              for s in (config.SPLITS if h["test_todo"] else ["test"])]
    info = pd.concat([p[2] for p in partes], ignore_index=True)
    info["split"] = "test"
    datos["test"] = (np.concatenate([p[0] for p in partes]), np.concatenate([p[1] for p in partes]), info)
    return a_secuencias_si_recurrente(datos, h)


def a_secuencias_si_recurrente(datos, h):
    if h.get("modelo") not in MODELOS_RECURRENTES:
        return datos
    if h["fuente_test"] == "lcc_eval":
        raise SystemExit("lcc_eval trae imágenes sueltas, sin video: los modelos recurrentes no se evalúan ahí")
    return {s: a_secuencias(*d) for s, d in datos.items()}


def entrenar_modelo(h, X, y, X_val, y_val, peso_real):
    if h["modelo"] == "cnn":
        return obtener_modelo("cnn").entrenar(X, y, X_val, y_val, h["epocas"], h["lote"], peso_real,
                                              h["lr"], h["paciencia"], h["semilla"], h["verbose"])
    return obtener_modelo(h["modelo"]).entrenar(X, y, X_val, y_val, h["modelo"].split("_")[1], h["epocas"],
                                                h["lote"], peso_real, h["lr"], h["paciencia"],
                                                h["semilla"], h["verbose"])


def graficar_curva(historial, mejor_epoca, nombre, ruta):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(historial["epoca"], historial["error_train"], label="Entrenamiento")
    ax.plot(historial["epoca"], historial["error_val"], label="Validación")
    ax.axvline(mejor_epoca, color="gray", linestyle=":", label=f"mejor época = {mejor_epoca}")
    ax.set_xlabel("Época")
    ax.set_ylabel("Error (BCE)")
    ax.set_title(f"Curva de error - {nombre}")
    ax.legend()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def ejecutar(h):
    h = {**HIPERPARAMETROS_POR_DEFECTO, **h}
    h["fuente_test"] = h["fuente_test"] or h["fuente"]
    nombre = h["nombre"] or nombre_experimento(h)
    directorio = config.DIR_RESULTS / nombre
    directorio.mkdir(parents=True, exist_ok=True)
    print(f"\n### {nombre}")

    datos = cargar_conjuntos(h)
    X, y, _ = datos["train"]
    X_val, y_val, info_val = datos["val"]
    X_test, _, info_test = datos["test"]
    peso_real = calcular_peso_real(y) if h["balancear"] else 1.0

    inicio = time.time()
    params, historial, mejor_epoca = entrenar_modelo(h, X, y, X_val, y_val, peso_real)
    segundos = time.time() - inicio

    modelo = obtener_modelo(h["modelo"])
    prob_val = modelo.predecir_probabilidad(X_val, params)
    prob_test = modelo.predecir_probabilidad(X_test, params)
    params.save(directorio / "modelo.keras")
    pd.DataFrame(historial).to_csv(directorio / "historial.csv", index=False, float_format="%.6f")
    graficar_curva(historial, mejor_epoca, nombre, directorio / "curva_error.png")

    metricas_val = calcular_metricas(y_val, prob_val, elegir_umbral(y_val, prob_val), info_val["tipo_ataque"])
    i = historial["epoca"].index(mejor_epoca) if mejor_epoca in historial["epoca"] else -1
    resumen = {
        "nombre": nombre,
        **{k: h[k] for k in ["modelo", "lr", "lote", "epocas", "balancear", "fuente", "fuente_test"]},
        "peso_real": peso_real,
        "epocas_corridas": len(historial["epoca"]),
        "mejor_epoca": mejor_epoca,
        "error_train": historial["error_train"][i] if historial["epoca"] else float("nan"),
        "error_val": historial["error_val"][i] if historial["epoca"] else float("nan"),
        "val_acer": metricas_val["acer"],
        "val_auc": metricas_val["auc"],
        "segundos": round(segundos, 1),
    }
    with open(directorio / "hiperparametros.json", "w", encoding="utf-8") as f:
        json.dump({"hiperparametros": h, "resumen": resumen}, f, indent=2, ensure_ascii=False)

    guardar_predicciones(nombre, pd.concat([info_val, info_test], ignore_index=True),
                         np.concatenate([prob_val, prob_test]))
    metricas = evaluar_modelo(nombre)
    for nivel in ["por_frame", "por_video"]:
        for clave in ["apcer", "bpcer", "acer", "auc"]:
            resumen[f"test_{clave}_{nivel.replace('por_', '')}"] = metricas[nivel][clave]
    return resumen


def main():
    d = HIPERPARAMETROS_POR_DEFECTO
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=MODELOS, default=d["modelo"])
    parser.add_argument("--lr", type=float, default=d["lr"])
    parser.add_argument("--lote", type=int, default=d["lote"])
    parser.add_argument("--epocas", type=int, default=d["epocas"])
    parser.add_argument("--paciencia", type=int, default=d["paciencia"])
    parser.add_argument("--sin_balance", action="store_true")
    parser.add_argument("--fuente", choices=config.FUENTES, default=d["fuente"])
    parser.add_argument("--fuente_test", choices=config.FUENTES, default=None)
    parser.add_argument("--test_todo", action="store_true")
    parser.add_argument("--semilla", type=int, default=d["semilla"])
    parser.add_argument("--nombre", default=None)
    parser.add_argument("--silencioso", action="store_true")
    args = parser.parse_args()

    h = vars(args)
    h["balancear"] = not h.pop("sin_balance")
    h["verbose"] = not h.pop("silencioso")
    resumen = ejecutar(h)
    print(f"\nval ACER = {resumen['val_acer']:.3f}   tiempo = {resumen['segundos']} s")


if __name__ == "__main__":
    main()
