"""
preprocessing.py — Normalización y transformación de la matriz de metabolitos.

Pasos:
1. PQN (Probabilistic Quotient Normalization): corrige diferencias de
   dilucion/concentracion global entre muestras. Se calcula un espectro
   de referencia (mediana por metabolito) y cada muestra se escala por
   la mediana de sus cocientes frente a esa referencia.
2. Log-transform: estabiliza la varianza y reduce el sesgo de cola larga
   tipico de datos de concentracion (confirmado: rango de ~8 ordenes de
   magnitud entre metabolitos, sin ceros ni negativos).

Diseno fit/transform explicito para evitar fuga de datos (data leakage):
el espectro de referencia PQN se calcula SOLO con el set de entrenamiento,
y esa misma referencia se aplica al set de prueba.
"""

import numpy as np
import pandas as pd


def compute_pqn_reference(X: pd.DataFrame) -> pd.Series:
    """
    Espectro de referencia para PQN: mediana de cada metabolito
    a traves de las muestras dadas (normalmente, solo train).
    """
    return X.median(axis=0)


def pqn_normalize(X: pd.DataFrame, reference: pd.Series) -> pd.DataFrame:
    """
    Probabilistic Quotient Normalization.

    Por cada muestra:
      1. Cociente entre cada metabolito y su valor de referencia.
      2. Factor de normalizacion = MEDIANA de esos cocientes
         (robusto a outliers, a diferencia de usar la media).
      3. Toda la fila se divide por ese factor.
    """
    quotients = X.divide(reference, axis=1)
    dilution_factor = quotients.median(axis=1)
    return X.divide(dilution_factor, axis=0)


def log_transform(X: pd.DataFrame) -> pd.DataFrame:
    """
    Logaritmo natural. Sin pseudocuento: se confirmo que la matriz
    no tiene ceros ni negativos (min global = 0.0001).
    """
    return np.log(X)


def preprocess_fit_transform(X_train: pd.DataFrame):
    """
    Ajusta PQN sobre train y aplica PQN + log-transform.
    Devuelve el DataFrame procesado y la referencia PQN
    (necesaria luego para procesar test sin fuga de datos).
    """
    reference = compute_pqn_reference(X_train)
    X_norm = pqn_normalize(X_train, reference)
    return log_transform(X_norm), reference


def preprocess_transform(X: pd.DataFrame, reference: pd.Series) -> pd.DataFrame:
    """
    Aplica PQN + log-transform a datos nuevos (ej. test set)
    usando una referencia ya calculada sobre train.
    """
    X_norm = pqn_normalize(X, reference)
    return log_transform(X_norm)


if __name__ == "__main__":
    from data import load_raw_dataset

    df = load_raw_dataset()
    metabolite_cols = df.columns.drop("label")
    X = df[metabolite_cols]

    X_processed, reference = preprocess_fit_transform(X)
    print("Shape procesado:", X_processed.shape)
    print(X_processed.describe().T[["mean", "std", "min", "50%", "max"]].head(5))
    