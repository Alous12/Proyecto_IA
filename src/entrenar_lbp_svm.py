import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config
from src.evaluate import evaluar_modelo, guardar_predicciones
from src.models import lbp_svm
from src.train import cargar_conjuntos


def nombre_experimento(fuente, fuente_test):
    nombre = "lbp_svm"
    if fuente_test != fuente:
        nombre += f"_test-{fuente_test}"
    return nombre


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fuente", choices=config.FUENTES, default="lcc")
    parser.add_argument("--fuente_test", choices=config.FUENTES, default=None)
    parser.add_argument("--test_todo", action="store_true")
    args = parser.parse_args()

    fuente_test = args.fuente_test or args.fuente
    h = {"fuente": args.fuente, "fuente_test": fuente_test, "test_todo": args.test_todo,
         "tamano": 64, "color": "rgb"}
    nombre = nombre_experimento(args.fuente, fuente_test)
    print(f"\n### {nombre}")

    # Solo se usa la columna ruta_frame y las etiquetas; los LBP se calculan desde las imagenes recortadas.
    datos = cargar_conjuntos(h)
    info = {split: d[2] for split, d in datos.items()}
    y_train = datos["train"][1]

    inicio = time.time()
    X_train = lbp_svm.caracteristicas(info["train"])
    X_val = lbp_svm.caracteristicas(info["val"])
    X_test = lbp_svm.caracteristicas(info["test"])
    modelo = lbp_svm.entrenar(X_train, y_train)
    segundos = time.time() - inicio

    prob_val = lbp_svm.predecir_probabilidad(X_val, modelo)
    prob_test = lbp_svm.predecir_probabilidad(X_test, modelo)

    guardar_predicciones(nombre, pd.concat([info["val"], info["test"]], ignore_index=True),
                         np.concatenate([prob_val, prob_test]))
    with open(config.DIR_RESULTS / nombre / "hiperparametros.json", "w", encoding="utf-8") as f:
        json.dump({"hiperparametros": {**h, "modelo": "lbp_svm", "P": lbp_svm.P, "R": lbp_svm.R,
                                       "kernel": "rbf", "class_weight": "balanced"},
                   "resumen": {"segundos": round(segundos, 1)}}, f, indent=2, ensure_ascii=False)
    evaluar_modelo(nombre)
    print(f"tiempo = {segundos:.1f} s")


if __name__ == "__main__":
    main()
