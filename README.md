# Detección de fotos y videos mostrados a la webcam en exámenes en línea

Proyecto grupal de SIS-252 Inteligencia Artificial (UCB). Clasifica secuencias de la cámara web como
**real (0)** o **ataque (1)** (foto impresa, foto en pantalla o video en pantalla). El modelo propuesto es una
CNN + GRU en Keras que decide con 8 fotogramas; se compara con la CNN por fotograma, la CNN con promedio de
8 fotogramas, la variante CNN + LSTM y el baseline clásico LBP + SVM. La división train/val/test es por persona.

## Instalación

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Datos

LCC FASD (Kaggle) en `data/raw/lcc_fasd/LCC_FASD/LCC_FASD_{training,development,evaluation}/{real,spoof}/*.png`.
Si la descarga trae todas las imágenes en una sola carpeta (con `CLIENT_*.txt` e `IMPOSTER_*.txt`), descomprimirla en
`data/raw/lcc_fasd/` y correr `python -m src.data.organizar_lcc` para ordenarla.
Dataset propio: videos de estudiantes con la webcam de su laptop en `data/raw/propio/{real,impreso,pantalla,video}/<id_persona>_<n>.mp4`
(ej. `real/p01_1.mp4`). El id de persona es lo que está antes del último guion bajo y debe ser el mismo en las cuatro carpetas.
Cada persona graba 5 videos de ~10 s a ~50 cm de la webcam: 2 `real` (luz natural y luz de foco), 1 `impreso` (foto en hoja carta a color),
1 `pantalla` (la misma foto en el celular, brillo máximo) y 1 `video` (video de la persona reproducido en el celular).
Todos firmaron consentimiento; los videos **no** se suben a GitHub (están en Drive).

| Fuente | Origen | Splits |
|---|---|---|
| `lcc` | LCC training + development | train/val/test por persona (70/15/15) |
| `lcc_eval` | LCC evaluation | solo `test` (prueba externa) |
| `propio` | dataset propio | train/val/test por persona (70/15/15) |

## Preprocesamiento (en orden, desde la raíz del repo)

```powershell
python -m src.data.extraer_frames --fuente todas
python -m src.data.recortar_rostro
python -m src.data.dividir_por_persona
python -m src.data.preparar_matrices --fuente lcc
python -m src.data.preparar_matrices --fuente lcc_eval --estadisticas_de lcc
python -m src.data.preparar_matrices --fuente lcc --color rgb
python -m src.data.preparar_matrices --fuente lcc_eval --color rgb --estadisticas_de lcc
```

### Dataset propio (después de procesar LCC)

```powershell
python -m src.data.extraer_frames --fuente propio --n_frames 24
python -m src.data.recortar_rostro --fuente propio
python -m src.data.dividir_por_persona
python -m src.data.preparar_matrices --fuente propio --color rgb --estadisticas_de lcc
python -m src.data.revisar_rostros
```

`recortar_rostro` avisa de los videos que pierden más del 20 % de fotogramas (casi siempre por luz: regrabar).
`revisar_rostros` guarda `results/figuras/mosaico_propio.png` para revisar los recortes.

## Baseline LBP + SVM (textura de color, Boulkenafet et al.)

```powershell
python -m src.entrenar_lbp_svm
python -m src.entrenar_lbp_svm --fuente_test lcc_eval
python -m src.entrenar_lbp_svm --fuente_test propio --test_todo
```

## Entrenamiento y evaluación

```powershell
python -m src.train --modelo cnn_gru
python -m src.train --modelo cnn_gru --fuente_test propio --test_todo
python -m src.experimentos
python -m src.experimentos --solo_tabla
python -m src.evaluate --modelo final_cnn_gru_s42_P1
```

- `src.train --modelo {cnn,cnn_gru,cnn_lstm}` guarda en `results/<nombre>/` el `modelo.keras`, `historial.csv`,
  `curva_error.png`, `hiperparametros.json`, `predicciones.csv`, `metricas.json` y las gráficas.
- `--fuente_test lcc_eval` evalúa en la prueba externa (solo la CNN por fotograma: ahí no hay videos);
  `--fuente_test propio --test_todo` en todo el dataset propio.
- `src.experimentos` corre los experimentos del artículo (3 modelos × 3 semillas × protocolos P1, P2 y P3) y arma
  `results/comparacion_final.csv`, `results/comparacion_final_resumen.csv` y `results/tiempos_cpu.csv`.
- `src.evaluate --modelo <carpeta>` vuelve a calcular las métricas de una carpeta de `results/`.

## Demo con webcam

```powershell
python -m src.demo_webcam
python -m src.demo_webcam --video ruta\al\video.mp4
```

Usa `results/cnn_gru_64_rgb/modelo.keras` (no se sube a GitHub: se comparte por Drive). Sale con la tecla `q`.
- El umbral se elige en validación (APCER = BPCER) y se aplica en test, por frame y por video.
