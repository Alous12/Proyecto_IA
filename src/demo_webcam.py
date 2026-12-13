"""Demo en tiempo real: webcam -> rostro -> ventana de 8 fotogramas -> CNN + GRU -> REAL / ATAQUE.

    python -m src.demo_webcam
    python -m src.demo_webcam --video data/raw/propio/impreso/p01_1.mp4   # probar sin webcam

Las imágenes se procesan en memoria y no se guardan. El sistema solo avisa: nunca sanciona solo.
Salir con la tecla q.
"""
import argparse
import json
import time
from collections import deque

import cv2
import numpy as np

from src import config
from src.data.preparar_matrices import nombre_matrices
from src.data.recortar_rostro import detectar_rostro, recortar_cuadrado

INTERVALO = 0.4          # segundos entre fotogramas, parecido al espaciado de los de entrenamiento
VENTANA = 8
VENTANAS_PARA_ALERTA = 2  # ventanas seguidas por encima del umbral antes de avisar al docente
VERDE, ROJO, AMARILLO = (0, 200, 0), (0, 0, 255), (0, 200, 255)


def cargar_modelo(nombre_modelo, fuente="lcc"):
    import tensorflow as tf

    from src.models.cnn_rnn import compilar_inferencia

    directorio = config.DIR_RESULTS / nombre_modelo
    modelo = tf.keras.models.load_model(directorio / "modelo.keras")
    norm = np.load(config.DIR_MATRICES / nombre_matrices(fuente, 64, "rgb") / "normalizacion.npz")
    media = norm["media"].reshape(64, 64, 3).astype(np.float32)
    desviacion = norm["desviacion"].reshape(64, 64, 3).astype(np.float32)
    with open(directorio / "metricas.json", encoding="utf-8") as f:
        umbral = json.load(f)["por_frame"]["umbral"]  # en los recurrentes "por_frame" es por secuencia
    return compilar_inferencia(modelo), media, desviacion, umbral


def preparar_recorte(imagen, caja, media, desviacion):
    """Igual que el pipeline: recorte cuadrado -> 224 -> 64 (INTER_AREA) -> RGB -> /255 -> normalizar."""
    rostro = recortar_cuadrado(imagen, caja, config.MARGEN_ROSTRO)
    rostro = cv2.resize(rostro, (config.TAMANO_ROSTRO, config.TAMANO_ROSTRO), interpolation=cv2.INTER_AREA)
    rostro = cv2.resize(rostro, (64, 64), interpolation=cv2.INTER_AREA)
    rostro = cv2.cvtColor(rostro, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (rostro - media) / desviacion


def predecir(modelo, ventana):
    return float(np.ravel(modelo(np.stack(ventana)[None]))[0])


def dibujar(imagen, caja, texto, color):
    x, y, w, h = caja
    cv2.rectangle(imagen, (x, y), (x + w, y + h), color, 2)
    cv2.putText(imagen, texto, (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="cnn_gru_64_rgb", help="carpeta de results/ con modelo.keras")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--video", default=None, help="usar un archivo de video en vez de la webcam")
    args = parser.parse_args()

    modelo, media, desviacion, umbral = cargar_modelo(args.modelo)
    captura = cv2.VideoCapture(args.video if args.video else args.camara)
    if not captura.isOpened():
        raise SystemExit("no se pudo abrir la cámara (prueba --camara 1) ni el video")

    recortes = deque(maxlen=VENTANA)
    caja, texto, color, seguidas, ultimo = None, "Reuniendo fotogramas...", AMARILLO, 0, 0.0
    while True:
        correcto, imagen = captura.read()
        if not correcto:
            break
        # con un archivo de video se usa su propio reloj, porque se lee más rápido que en tiempo real
        ahora = captura.get(cv2.CAP_PROP_POS_MSEC) / 1000 if args.video else time.time()
        if ahora - ultimo >= INTERVALO:
            ultimo = ahora
            caja = detectar_rostro(imagen)
            if caja is None:
                recortes.clear()
                seguidas = 0
                texto, color = "Sin rostro", AMARILLO
            else:
                recortes.append(preparar_recorte(imagen, caja, media, desviacion))
                if len(recortes) == VENTANA:
                    prob = predecir(modelo, list(recortes))
                    es_ataque = prob >= umbral
                    seguidas = seguidas + 1 if es_ataque else 0
                    texto = f"{'ATAQUE' if es_ataque else 'REAL'} {prob:.2f}"
                    color = ROJO if es_ataque else VERDE
                else:
                    texto, color = f"Reuniendo fotogramas {len(recortes)}/{VENTANA}", AMARILLO
        if caja is not None:
            dibujar(imagen, caja, texto, color)
        else:
            cv2.putText(imagen, texto, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if seguidas >= VENTANAS_PARA_ALERTA:
            cv2.putText(imagen, "ALERTA: avisar al docente para que revise", (10, imagen.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, ROJO, 2)
        cv2.imshow("Deteccion de ataques de presentacion (q para salir)", imagen)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
