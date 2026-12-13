import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (GRU, LSTM, Conv2D, Dense, Dropout, Flatten, Input,
                                     MaxPooling2D, TimeDistributed)
from tensorflow.keras.optimizers import Adam

from src import config


def construir(celda="gru", T=8, unidades=32, tasa_aprendizaje=0.001):
    cnn = Sequential([
        Input(shape=(64, 64, 3)),
        Conv2D(32, 3, activation="relu", strides=(2, 2), padding="same"),
        Conv2D(32, 3, activation="relu"),
        MaxPooling2D(2),
        Conv2D(32, 3, activation="relu"),
        MaxPooling2D(2),
        Flatten(),
        Dense(128, activation="relu"),
    ])
    Recurrente = GRU if celda == "gru" else LSTM
    modelo = Sequential([
        Input(shape=(T, 64, 64, 3)),
        TimeDistributed(cnn),
        Dropout(0.3),
        Recurrente(unidades),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    modelo.compile(optimizer=Adam(learning_rate=tasa_aprendizaje), loss="binary_crossentropy")
    return modelo


def entrenar(X, y, X_val, y_val, celda="gru", epocas=20, tam_lote=128, peso_real=1.0,
             tasa_aprendizaje=0.001, paciencia=5, semilla=config.SEMILLA, verbose=True):
    tf.keras.utils.set_random_seed(semilla)
    modelo = construir(celda, X.shape[1], tasa_aprendizaje=tasa_aprendizaje)
    parada = EarlyStopping(monitor="val_loss", patience=paciencia, restore_best_weights=True)
    history = modelo.fit(X, y, validation_data=(X_val, y_val), epochs=epocas, batch_size=tam_lote,
                         class_weight={0: peso_real, 1: 1.0}, callbacks=[parada],
                         verbose=2 if verbose else 0)
    perdidas = history.history
    historial = {"epoca": list(range(1, len(perdidas["loss"]) + 1)),
                 "error_train": perdidas["loss"], "error_val": perdidas["val_loss"]}
    return modelo, historial, int(np.argmin(perdidas["val_loss"])) + 1


def compilar_inferencia(modelo):
    """Mismo cálculo que el modelo, pero con los fotogramas en un solo lote por la CNN.

    En CPU, TimeDistributed tarda unas 100 veces más al predecir una secuencia suelta.
    """
    envoltorio, _, recurrente, _, salida = modelo.layers
    cnn = envoltorio.layer
    n_rasgos = cnn.layers[-1].units

    @tf.function(reduce_retracing=True)
    def inferir(x):
        rasgos = cnn(tf.reshape(x, (-1, 64, 64, 3)), training=False)
        rasgos = tf.reshape(rasgos, (tf.shape(x)[0], x.shape[1], n_rasgos))
        return salida(recurrente(rasgos, training=False))

    return inferir


def predecir_probabilidad(X, modelo):
    return modelo.predict(X, batch_size=64, verbose=0).ravel()
