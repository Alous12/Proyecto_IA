import argparse

import cv2
import numpy as np
import pandas as pd

from src import config
from src.data.imagenes import guardar_imagen, leer_imagen

TAMANO_CELDA = 128


def cargar_celda(ruta):
    imagen = leer_imagen(config.RAIZ / ruta)
    return cv2.resize(imagen, (TAMANO_CELDA, TAMANO_CELDA), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--por_tipo", type=int, default=6)
    parser.add_argument("--salida", default=str(config.DIR_RESULTS / "figuras" / "mosaico_propio.png"))
    args = parser.parse_args()

    rostros = pd.read_csv(config.MANIFEST_ROSTROS, keep_default_na=False)
    rostros = rostros[rostros["fuente"] == "propio"]
    # Un recorte por persona y tipo, para ver variedad y no 6 fotogramas casi iguales.
    rostros = rostros.drop_duplicates(["tipo_ataque", "id_persona"])
    filas = []
    for tipo, (_, tipo_ataque) in config.TIPOS_PROPIO.items():
        rutas = rostros.loc[rostros["tipo_ataque"] == tipo_ataque, "ruta_frame"].head(args.por_tipo).tolist()
        if not rutas:
            continue
        celdas = [cargar_celda(r) for r in rutas]
        celdas += [np.zeros_like(celdas[0])] * (args.por_tipo - len(celdas))
        fila = cv2.hconcat(celdas)
        cv2.putText(fila, tipo, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        filas.append(fila)
    guardar_imagen(args.salida, cv2.vconcat(filas))
    print(f"mosaico guardado en {args.salida}")


if __name__ == "__main__":
    main()
