# Detección de suplantación de identidad con fotografías en reconocimiento facial

Proyecto grupal de SIS-252 Inteligencia Artificial (UCB). Clasifica rostros de la cámara web como
**real (0)** o **ataque (1)** (foto impresa o en pantalla) con regresión logística y red feed-forward
programadas en NumPy, y una red convolucional (CNN) en Keras. La división train/val/test es por persona.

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
python -m src.train --modelo regresion_logistica --optimizador minibatch --lr 0.01 --epocas 60 --paciencia 15
python -m src.train --modelo mlp --capas 256 64 --dropout 0.3 --lote 32 --epocas 60 --paciencia 15
python -m src.train --modelo cnn
python -m src.train --modelo cnn --fuente_test lcc_eval
python -m src.experimentos
python -m src.evaluate --todos
```

- `src.train` guarda en `results/<nombre>/` los parámetros (`modelo.keras` en la CNN), `historial.csv`,
  `curva_error.png`, `hiperparametros.json`, `predicciones.csv`, `metricas.json` y las gráficas.
- `--fuente_test lcc_eval` evalúa en la prueba externa; `--fuente_test propio --test_todo` en todo el dataset propio.
- `src.experimentos` hace el barrido de hiperparámetros (`results/experimentos.csv`) y elige el mejor modelo
  de cada tipo por ACER en validación (`results/mejores_modelos.json`).
- `src.evaluate --todos` reevalúa todo `results/` y arma `results/comparacion_modelos.csv`.
- El umbral se elige en validación (APCER = BPCER) y se aplica en test, por frame y por video.
