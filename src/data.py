"""
data.py — Carga y consolidación de datos crudos del estudio ST003390
(Metabolomics Workbench): "In-depth profiling of biosignatures for
Type 2 diabetes mellitus cohort utilizing an integrated targeted LC-MS platform"

Formato de cada archivo fuente (MSdata_ST003390_AN0055XX.txt):
    Fila 1: "Samples" + ID de cada una de las 300 muestras (columnas)
    Fila 2: "Factors" + etiqueta "Phenotype:Healthy Control" / "Phenotype:T2DM"
    Fila 3+: un metabolito por fila, concentración por muestra (separador tab)

El estudio incluye 6 análisis complementarios (1 HILIC + 5 Reversed Phase)
que miden distintos paneles de metabolitos sobre las mismas 300 muestras.
Algunos metabolitos aparecen en más de un panel (solapamiento entre
métodos cromatográficos); en ese caso se conservan ambas mediciones,
distinguidas con un sufijo del ID de análisis.
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Paneles que cubren las 300 muestras (200 Healthy Control + 100 T2DM)
# — usados en la matriz principal de clasificación
ANALYSIS_FILES = [
    "MSdata_ST003390_AN005559.txt",  # HILIC
    "MSdata_ST003390_AN005560.txt",  # Reversed Phase
    "MSdata_ST003390_AN005561.txt",  # Reversed Phase
    "MSdata_ST003390_AN005564.txt",  # Reversed Phase
]

# Paneles exclusivos del grupo T2DM (n=100, sin controles) — quedan
# fuera de la matriz de clasificación por no ser comparables entre grupos.
# Documentados como fuente potencial de análisis dirigido complementario.
T2DM_ONLY_FILES = [
    "MSdata_ST003390_AN005562.txt",
    "MSdata_ST003390_AN005563.txt",
]


def _analysis_id(filename: str) -> str:
    """Extrae el ID de análisis del nombre de archivo, ej. 'AN005559'."""
    return filename.replace(".txt", "").split("_")[-1]


def _load_single_analysis(filename: str) -> pd.DataFrame:
    """
    Lee un archivo de análisis individual y devuelve una matriz
    muestras x metabolitos (ya transpuesta), con una columna 'label'
    indicando el fenotipo.
    """
    path = RAW_DIR / filename
    raw = pd.read_csv(path, sep="\t", header=None, index_col=0)
    raw.index = raw.index.str.strip()
    raw = raw[raw.index.notna()]  # descarta filas vacias al final del archivo

    samples_row = raw.loc["Samples"]
    factors_row = raw.loc["Factors"]
    metabolite_data = raw.drop(index=["Samples", "Factors"])

    metabolite_data.columns = samples_row.values
    metabolite_data = metabolite_data.apply(pd.to_numeric, errors="coerce")

    # Transponer: filas = muestras, columnas = metabolitos
    wide = metabolite_data.T

    labels = factors_row.str.replace("Phenotype:", "", regex=False)
    wide.insert(0, "label", labels.values)

    return wide


def load_raw_dataset() -> pd.DataFrame:
    """
    Carga y consolida los 6 paneles analíticos en una sola matriz:
    filas = 300 muestras, columnas = todos los metabolitos combinados + 'label'.

    Si un metabolito fue medido en más de un panel, se conservan ambas
    mediciones (sufijadas con el ID de análisis) en vez de descartar
    una arbitrariamente.
    """
    panels = [(_analysis_id(f), _load_single_analysis(f)) for f in ANALYSIS_FILES]

    base_id, base = panels[0]
    label = base["label"]
    base = base.drop(columns=["label"])
    seen_columns = set(base.columns)

    for aid, panel in panels[1:]:
        panel = panel.drop(columns=["label"])
        rename_map = {
            col: f"{col}__{aid}" for col in panel.columns if col in seen_columns
        }
        panel = panel.rename(columns=rename_map)
        seen_columns.update(panel.columns)
        base = base.join(panel, how="inner")

    base.insert(0, "label", label)
    return base


if __name__ == "__main__":
    df = load_raw_dataset()
    print("Shape:", df.shape)
    print(df["label"].value_counts())
    print(df.head())