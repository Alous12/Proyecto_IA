"""Experimentos finales del artículo.

Modelos de red (CNN por fotograma, CNN + GRU, CNN + LSTM) x 3 semillas x protocolos:
  P1  intra-dataset: entrenar y probar en LCC
  P2  LCC -> lcc_eval (solo modelos por fotograma: son imágenes sueltas, sin video)
  P3  cross-dataset: entrenar en LCC y probar con todos los videos propios

La fila "CNN + promedio de 8 fotogramas" sale del nivel por_video de la CNN.
LBP + SVM lo corre María (src/entrenar_lbp_svm.py); si sus carpetas de resultados existen, se
incluyen en la tabla final.

Uso:
    python -m src.experimentos                      # todo lo que falte
    python -m src.experimentos --modelo cnn_gru --semilla 42 --protocolo P1
    python -m src.experimentos --solo_tabla         # solo reconstruir los CSV con lo ya corrido
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config
from src.data.preparar_matrices import nombre_matrices
from src.train import ejecutar

SEMILLAS = [42, 7, 123]
MODELOS = ["cnn", "cnn_gru", "cnn_lstm"]
PROTOCOLOS = {
    "P1": {"fuente_test": "lcc"},
    "P2": {"fuente_test": "lcc_eval"},
    "P3": {"fuente_test": "propio", "test_todo": True},
}
PROTOCOLOS_POR_MODELO = {"cnn": ["P1", "P2", "P3"], "cnn_gru": ["P1", "P3"], "cnn_lstm": ["P1", "P3"]}
NOMBRE_NIVEL = {"cnn": "fotograma", "cnn_gru": "secuencia", "cnn_lstm": "secuencia"}
# Carpetas de María: results/<nombre>/metricas.json, una por protocolo
LBP_SVM = {"P1": "lbp_svm", "P2": "lbp_svm_test-lcc_eval", "P3": "lbp_svm_test-propio"}
TIPOS_ATAQUE_PROPIO = ["impreso", "pantalla", "video"]
RUTA_FINAL = config.DIR_RESULTS / "comparacion_final.csv"
RUTA_RESUMEN = config.DIR_RESULTS / "comparacion_final_resumen.csv"
RUTA_TIEMPOS = config.DIR_RESULTS / "tiempos_cpu.csv"


def nombre_corrida(modelo, semilla, protocolo):
    return f"final_{modelo}_s{semilla}_{protocolo}"


def hay_datos_propios():
    return (config.DIR_MATRICES / nombre_matrices("propio", 64, "rgb", "lcc") / "test.npz").exists()


def correr(modelos, semillas, protocolos, rehacer):
    for modelo in modelos:
        for semilla in semillas:
            for protocolo in protocolos:
                if protocolo not in PROTOCOLOS_POR_MODELO[modelo]:
                    continue
                nombre = nombre_corrida(modelo, semilla, protocolo)
                if (config.DIR_RESULTS / nombre / "metricas.json").exists() and not rehacer:
                    print(f"[{nombre}] ya existe, se salta (usa --rehacer para repetirlo)")
                    continue
                if protocolo == "P3" and not hay_datos_propios():
                    print(f"[{nombre}] faltan las matrices de los videos propios "
                          f"({nombre_matrices('propio', 64, 'rgb', 'lcc')}); se salta")
                    continue
                h = {"modelo": modelo, "semilla": semilla, "nombre": nombre, "verbose": False,
                     **PROTOCOLOS[protocolo]}
                resumen = ejecutar(h)
                print(f"[{nombre}] test ACER {resumen['test_acer_frame']:.3f} (fotograma/secuencia), "
                      f"{resumen['test_acer_video']:.3f} (video), {resumen['segundos']} s")


def fila(modelo, protocolo, semilla, nivel, m):
    por_tipo = m.get("apcer_por_tipo", {})
    return {"modelo": modelo, "protocolo": protocolo, "semilla": semilla, "nivel": nivel,
            "APCER": m["apcer"], "BPCER": m["bpcer"], "ACER": m["acer"], "AUC": m["auc"],
            "umbral": m["umbral"], "n_reales": m["n_reales"], "n_ataques": m["n_ataques"],
            **{f"APCER_{t}": por_tipo.get(t, np.nan) for t in TIPOS_ATAQUE_PROPIO}}


def leer_metricas(nombre):
    ruta = config.DIR_RESULTS / nombre / "metricas.json"
    if not ruta.exists():
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def armar_tabla():
    filas = []
    for modelo in MODELOS:
        for protocolo in PROTOCOLOS_POR_MODELO[modelo]:
            for semilla in SEMILLAS:
                m = leer_metricas(nombre_corrida(modelo, semilla, protocolo))
                if m is None:
                    continue
                filas.append(fila(modelo, protocolo, semilla, NOMBRE_NIVEL[modelo], m["por_frame"]))
                if modelo == "cnn" and protocolo != "P2":
                    filas.append(fila("cnn_promedio8", protocolo, semilla, "video", m["por_video"]))
                elif modelo != "cnn":
                    filas.append(fila(modelo, protocolo, semilla, "video", m["por_video"]))
    for protocolo, nombre in LBP_SVM.items():
        m = leer_metricas(nombre)
        if m is not None:
            filas.append(fila("lbp_svm", protocolo, config.SEMILLA, "fotograma", m["por_frame"]))
            if protocolo != "P2":
                filas.append(fila("lbp_svm", protocolo, config.SEMILLA, "video", m["por_video"]))
    if not filas:
        print("no hay resultados todavía")
        return None
    tabla = pd.DataFrame(filas)
    tabla.to_csv(RUTA_FINAL, index=False, float_format="%.4f")

    metricas = ["APCER", "BPCER", "ACER", "AUC"] + [f"APCER_{t}" for t in TIPOS_ATAQUE_PROPIO]
    agrupado = tabla.groupby(["modelo", "protocolo", "nivel"], sort=False)[metricas].agg(["mean", "std"])
    agrupado.columns = [f"{m}_{e}" for m, e in agrupado.columns]
    agrupado.insert(0, "n_semillas", tabla.groupby(["modelo", "protocolo", "nivel"], sort=False)["semilla"].nunique())
    agrupado = agrupado.dropna(axis=1, how="all").reset_index()
    agrupado.to_csv(RUTA_RESUMEN, index=False, float_format="%.4f")
    print(agrupado[["modelo", "protocolo", "nivel", "n_semillas", "ACER_mean", "ACER_std",
                    "AUC_mean"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return tabla


def medir_tiempos(semilla=config.SEMILLA, repeticiones=100):
    """Milisegundos por secuencia de 8 fotogramas en CPU (solo la red, sin detectar el rostro)."""
    import tensorflow as tf

    from src.models.cnn_rnn import compilar_inferencia

    rng = np.random.default_rng(0)
    secuencia = rng.normal(size=(1, 8, 64, 64, 3)).astype(np.float32)
    filas = []
    for modelo in MODELOS:
        ruta = config.DIR_RESULTS / nombre_corrida(modelo, semilla, "P1") / "modelo.keras"
        if not ruta.exists():
            continue
        red = tf.keras.models.load_model(ruta)
        entrada = secuencia[0] if modelo == "cnn" else secuencia  # la CNN procesa los 8 fotogramas como lote
        # se mide el mismo camino compilado que usa la demo
        inferir = red.predict_on_batch if modelo == "cnn" else compilar_inferencia(red)
        for _ in range(5):
            inferir(entrada)
        inicio = time.perf_counter()
        for _ in range(repeticiones):
            inferir(entrada)
        ms = (time.perf_counter() - inicio) / repeticiones * 1000
        filas.append({"modelo": modelo, "ms_por_secuencia_de_8": round(ms, 2),
                      "parametros": int(red.count_params()), "repeticiones": repeticiones})
    if filas:
        tabla = pd.DataFrame(filas)
        tabla.to_csv(RUTA_TIEMPOS, index=False)
        print(tabla.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", nargs="+", choices=MODELOS, default=MODELOS)
    parser.add_argument("--semilla", nargs="+", type=int, default=SEMILLAS)
    parser.add_argument("--protocolo", nargs="+", choices=list(PROTOCOLOS), default=list(PROTOCOLOS))
    parser.add_argument("--rehacer", action="store_true")
    parser.add_argument("--solo_tabla", action="store_true")
    args = parser.parse_args()

    if not args.solo_tabla:
        correr(args.modelo, args.semilla, args.protocolo, args.rehacer)
    armar_tabla()
    medir_tiempos()


if __name__ == "__main__":
    main()
