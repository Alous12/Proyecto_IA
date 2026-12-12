"""Ordena la version de LCC FASD de Kaggle que viene con todas las imagenes en una sola carpeta.

real_N.png y spoof_N.png son el conjunto de evaluacion. El resto es training + development
(el codigo los junta en la fuente "lcc", asi que van todos a LCC_FASD_training) y su clase
se lee de CLIENT_*.txt (real) e IMPOSTER_*.txt (spoof).
"""
import re
from collections import Counter

from src import config

PATRON_EVAL = re.compile(r"^(real|spoof)_\d+\.png$")
LISTAS = {"real": "CLIENT_*.txt", "spoof": "IMPOSTER_*.txt"}


def video_de(nombre):
    return nombre.rsplit("_", 1)[0]


def main():
    clases = {}
    for clase, patron in LISTAS.items():
        for lista in config.DIR_LCC.glob(patron):
            for linea in lista.read_text().split():
                clases[linea.rsplit("/", 1)[-1]] = clase
    if not clases:
        raise SystemExit(f"No se encontraron las listas CLIENT_*.txt / IMPOSTER_*.txt en {config.DIR_LCC}")
    # Las imagenes que no estan en ninguna lista toman la clase de los otros frames del mismo video.
    por_video = {video_de(nombre): clase for nombre, clase in clases.items()}

    movidas, sin_clase = Counter(), []
    for ruta in sorted(config.DIR_LCC.glob("*.png")):
        evaluacion = PATRON_EVAL.match(ruta.name)
        if evaluacion:
            carpeta, clase = "LCC_FASD_evaluation", evaluacion[1]
        else:
            carpeta, clase = "LCC_FASD_training", clases.get(ruta.name) or por_video.get(video_de(ruta.name))
        if clase is None:
            sin_clase.append(ruta.name)
            continue
        destino = config.DIR_LCC / carpeta / clase
        destino.mkdir(parents=True, exist_ok=True)
        ruta.rename(destino / ruta.name)
        movidas[f"{carpeta}/{clase}"] += 1

    for carpeta, cantidad in sorted(movidas.items()):
        print(f"{carpeta}: {cantidad}")
    if sin_clase:
        print(f"Sin clase (no se movieron): {sin_clase}")


if __name__ == "__main__":
    main()
