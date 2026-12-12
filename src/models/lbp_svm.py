import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.data.imagenes import leer_imagen

P, R = 8, 1


def histograma_lbp(ruta):
    imagen = cv2.resize(leer_imagen(config.RAIZ / ruta), (64, 64))
    histogramas = []
    for espacio in (cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2YCrCb):
        convertida = cv2.cvtColor(imagen, espacio)
        for canal in range(3):
            lbp = local_binary_pattern(convertida[:, :, canal], P, R, method="uniform")
            h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
            histogramas.append(h)
    return np.concatenate(histogramas)


def caracteristicas(info):
    return np.stack([histograma_lbp(r) for r in info["ruta_frame"]])


def entrenar(X, y):
    modelo = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                 probability=True, random_state=config.SEMILLA))
    return modelo.fit(X, y)


def predecir_probabilidad(X, modelo):
    return modelo.predict_proba(X)[:, 1]
