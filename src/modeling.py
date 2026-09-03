"""
modeling.py — Clasificacion Healthy Control vs T2DM con regularizacion
fuerte (Elastic Net) y validacion robusta ante el problema p >> n
(1101 metabolitos, 240 muestras de entrenamiento).

Estrategia de validacion:
1. Nested cross-validation: el CV interno ajusta hiperparametros
   (fuerza de regularizacion, mezcla L1/L2); el CV externo evalua
   el desempeno SIN que la eleccion de hiperparametros haya visto
   esos datos (evita optimismo artificial).
2. Permutation test: se reentrena el pipeline completo cientos de
   veces con las etiquetas mezcladas al azar, para verificar que el
   accuracy real no se explica por puro sobreajuste dado el numero
   de variables.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_val_score,
    permutation_test_score,
)


def build_pipeline() -> Pipeline:
    """
    Pipeline: estandarizacion + regresion logistica con Elastic Net.
    Elastic Net combina penalizacion L1 (selecciona metabolitos,
    lleva coeficientes irrelevantes a cero) y L2 (estabiliza cuando
    hay metabolitos correlacionados entre si, comun en paneles
    analiticos superpuestos como el nuestro).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            max_iter=5000,
            random_state=42,
        )),
    ])


PARAM_GRID = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10],       # inverso de fuerza de regularizacion
    "clf__l1_ratio": [0.1, 0.5, 0.7, 0.9, 1.0],  # mezcla L1/L2 (1.0 = Lasso puro)
}


def nested_cv_evaluate(X: pd.DataFrame, y: pd.Series, n_outer=5, n_inner=3, random_state=42):
    """
    Nested CV: outer loop evalua, inner loop ajusta hiperparametros.
    Devuelve los scores de accuracy de cada fold externo y los
    mejores hiperparametros elegidos en cada uno (util para ver
    si la eleccion es estable entre folds, o cambia mucho).
    """
    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=random_state)
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)

    pipeline = build_pipeline()
    grid = GridSearchCV(
        pipeline, PARAM_GRID,
        cv=inner_cv, scoring="accuracy", n_jobs=-1,
    )

    outer_scores = cross_val_score(grid, X, y, cv=outer_cv, scoring="accuracy", n_jobs=-1)
    return outer_scores


def run_permutation_test(X: pd.DataFrame, y: pd.Series, n_permutations=200, random_state=42):
    """
    Permutation test: compara el accuracy real contra la distribucion
    de accuracy obtenida con etiquetas barajadas al azar. El p-value
    resultante es la fraccion de permutaciones que igualan o superan
    el resultado real -- si es bajo (< 0.05), el resultado real no es
    explicable por azar/sobreajuste.

    NOTA: usa un pipeline con hiperparametros fijos (no GridSearchCV)
    porque anidar permutation_test_score con GridSearchCV es
    computacionalmente muy costoso; se usan valores razonables de C
    y l1_ratio como aproximacion. Los hiperparametros optimos exactos
    se determinan por separado con nested_cv_evaluate.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    pipeline = build_pipeline()
    pipeline.set_params(clf__C=1.0, clf__l1_ratio=0.5)

    score, permutation_scores, pvalue = permutation_test_score(
        pipeline, X, y,
        cv=cv, scoring="accuracy",
        n_permutations=n_permutations,
        random_state=random_state,
        n_jobs=-1,
    )
    return score, permutation_scores, pvalue

def find_perfect_separators(X: pd.DataFrame, y: pd.Series, top_n=15):
    """
    Diagnostico: identifica metabolitos individuales que separan
    casi perfectamente a los dos grupos por si solos (AUC cercano
    a 1.0). Un accuracy perfecto del modelo completo suele deberse
    a uno o pocos metabolitos "triviales" -- por ejemplo, un analito
    que fue parte del criterio diagnostico original (ej. glucosa),
    no un biomarcador nuevo.
    """
    from sklearn.metrics import roc_auc_score

    y_binary = (y == "T2DM").astype(int)
    aucs = {}
    for col in X.columns:
        try:
            auc = roc_auc_score(y_binary, X[col])
            aucs[col] = max(auc, 1 - auc)  # AUC simetrico (no importa direccion)
        except Exception:
            continue

    aucs_series = pd.Series(aucs).sort_values(ascending=False)
    print(f"Top {top_n} metabolitos con mayor poder separador individual (AUC):")
    print(aucs_series.head(top_n))
    return aucs_series

# Metabolitos que son parte del criterio diagnostico clinico de T2DM
# (fuga de datos directa: el modelo no debe "ver" el criterio usado
# para etiquetar a los pacientes).
DIAGNOSTIC_LEAKAGE_METABOLITES = ["D-Glucose"]


def remove_leakage(X: pd.DataFrame) -> pd.DataFrame:
    """Elimina metabolitos que constituyen fuga de datos por diseno."""
    cols_to_drop = [c for c in DIAGNOSTIC_LEAKAGE_METABOLITES if c in X.columns]
    return X.drop(columns=cols_to_drop)

if __name__ == "__main__":
    from data import load_raw_dataset
    from preprocessing import split_dataset, preprocess_fit_transform

    df = load_raw_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    X_train_processed, reference = preprocess_fit_transform(X_train)

    # Excluir fuga de datos diagnostica antes de cualquier analisis
    X_train_processed = remove_leakage(X_train_processed)
    print("Shape tras excluir glucosa:", X_train_processed.shape)
    print()

    print("Diagnostico: buscando metabolitos con separacion casi perfecta...")
    find_perfect_separators(X_train_processed, y_train)
    print()

    print("Corriendo nested cross-validation...")
    scores = nested_cv_evaluate(X_train_processed, y_train)

    print()
    print("Accuracy por fold externo:", np.round(scores, 3))
    print(f"Accuracy promedio: {scores.mean():.3f} (+/- {scores.std():.3f})")