import argparse

import cv2
import pandas as pd
from tqdm import tqdm

from src import config
from src.data.imagenes import guardar_imagen, leer_imagen

BASE_FUENTE = {"lcc": config.DIR_LCC, "lcc_eval": config.DIR_LCC, "propio": config.DIR_FRAMES / "propio"}
DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detectar_rostro(imagen):
    escala = min(1.0, 640 / imagen.shape[1])
    pequena = cv2.resize(imagen, None, fx=escala, fy=escala) if escala < 1 else imagen
    gris = cv2.equalizeHist(cv2.cvtColor(pequena, cv2.COLOR_BGR2GRAY))
    lado_min = int(config.TAMANO_MIN_ROSTRO * min(gris.shape))
    rostros = DETECTOR.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(lado_min, lado_min))
    if len(rostros) == 0:
        return None
    return tuple(int(round(v / escala)) for v in max(rostros, key=lambda r: r[2] * r[3]))


def recortar_cuadrado(imagen, caja, margen):
    alto, ancho = imagen.shape[:2]
    x, y, w, h = caja
    lado = min(int(max(w, h) * (1 + 2 * margen)), alto, ancho)
    x0 = min(max(x + w // 2 - lado // 2, 0), ancho - lado)
    y0 = min(max(y + h // 2 - lado // 2, 0), alto - lado)
    return imagen[y0:y0 + lado, x0:x0 + lado]


def procesar_frame(ruta_frame, fuente):
    imagen = leer_imagen(config.RAIZ / ruta_frame)
    if imagen is None:
        return None
    if fuente == "propio":
        caja = detectar_rostro(imagen)
        if caja is None:
            return None
        imagen = recortar_cuadrado(imagen, caja, config.MARGEN_ROSTRO)
    return cv2.resize(imagen, (config.TAMANO_ROSTRO, config.TAMANO_ROSTRO), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fuente", choices=config.FUENTES + ["todas"], default="todas")
    parser.add_argument("--sobrescribir", action="store_true")
    args = parser.parse_args()

    frames = pd.read_csv(config.MANIFEST_FRAMES, keep_default_na=False)
    fuentes = config.FUENTES if args.fuente == "todas" else [args.fuente]
    a_procesar = frames[frames["fuente"].isin(fuentes)]

    filas, descartados, perdidos = [], 0, {}
    for fila in tqdm(a_procesar.itertuples(index=False), total=len(a_procesar), desc="recortando"):
        relativa = (config.RAIZ / fila.ruta_frame).relative_to(BASE_FUENTE[fila.fuente])
        ruta_salida = config.DIR_ROSTROS / fila.fuente / relativa.with_suffix(".png")
        if args.sobrescribir or not ruta_salida.exists():
            rostro = procesar_frame(fila.ruta_frame, fila.fuente)
            if rostro is None:
                descartados += 1
                perdidos[fila.id_video] = perdidos.get(fila.id_video, 0) + 1
                continue
            guardar_imagen(ruta_salida, rostro)
        filas.append({**fila._asdict(), "ruta_frame": config.ruta_relativa(ruta_salida)})

    nuevo = pd.DataFrame(filas, columns=config.COLUMNAS_MANIFEST)
    if config.MANIFEST_ROSTROS.exists():
        anterior = pd.read_csv(config.MANIFEST_ROSTROS, keep_default_na=False)
        nuevo = pd.concat([anterior[~anterior["fuente"].isin(fuentes)], nuevo], ignore_index=True)
    nuevo.to_csv(config.MANIFEST_ROSTROS, index=False)
    print(f"{len(nuevo)} rostros, {descartados} frames sin rostro descartados")
    totales = a_procesar.groupby("id_video").size()
    for id_video, n in sorted(perdidos.items()):
        if n / totales[id_video] > 0.2:
            print(f"AVISO: {id_video} perdio {n}/{totales[id_video]} frames ({n / totales[id_video]:.0%}); regrabar con mejor luz")


if __name__ == "__main__":
    main()
