# %%
import sys
sys.path.append("../src")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data import load_raw_dataset
from preprocessing import split_dataset, preprocess_fit_transform, preprocess_transform

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 20)

FIGURES_DIR = "reports/figures"

# %%
df = load_raw_dataset()
print("Shape:", df.shape)
print(df["label"].value_counts())

# %%
X_train, X_test, y_train, y_test = split_dataset(df)
X_train_processed, reference = preprocess_fit_transform(X_train)
X_test_processed = preprocess_transform(X_test, reference)

print("Train procesado:", X_train_processed.shape)
print("Test procesado:", X_test_processed.shape)

# %%
# %%
# Distribucion de metabolitos representativos (rango bajo, medio, alto),
# antes y despues de PQN + log — evidencia visual de por que la
# normalizacion es obligatoria dado el rango de ~8 ordenes de magnitud.
ejemplos = ["1-Methyladenosine", "1-Methylhistidine", "2-Oxoarginine"]
ejemplos = [m for m in ejemplos if m in X_train.columns]

fig, axes = plt.subplots(2, len(ejemplos), figsize=(5 * len(ejemplos), 8))

for i, metabolito in enumerate(ejemplos):
    axes[0, i].hist(X_train[metabolito], bins=25, color="steelblue")
    axes[0, i].set_title(f"{metabolito}\n(crudo)")

    axes[1, i].hist(X_train_processed[metabolito], bins=25, color="darkorange")
    axes[1, i].set_title(f"{metabolito}\n(PQN + log)")

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/01_distribucion_antes_despues.png", dpi=150)
print("Guardado: 01_distribucion_antes_despues.png (version mejorada)")
plt.close()   
# %%
# PCA sobre los datos procesados (train) — vision general de si los
# dos grupos (Healthy vs T2DM) muestran separacion en el espacio
# de metabolitos, y cuanta varianza explican los primeros componentes.
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# PCA es sensible a escala: aunque ya aplicamos log, cada metabolito
# puede tener varianza distinta -> estandarizamos (media 0, sd 1)
# antes de PCA. El scaler se ajusta SOLO con train (mismo principio
# que con la referencia PQN: evitar fuga de datos).
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_processed)

pca = PCA(n_components=10, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)

varianza_explicada = pca.explained_variance_ratio_ * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel izquierdo: dispersión PC1 vs PC2, coloreado por grupo
colors = {"Healthy Control": "steelblue", "T2DM": "firebrick"}
for grupo in y_train.unique():
    mask = (y_train == grupo).values
    axes[0].scatter(
        X_train_pca[mask, 0], X_train_pca[mask, 1],
        label=grupo, alpha=0.6, color=colors.get(grupo, "gray"),
    )
axes[0].set_xlabel(f"PC1 ({varianza_explicada[0]:.1f}% varianza)")
axes[0].set_ylabel(f"PC2 ({varianza_explicada[1]:.1f}% varianza)")
axes[0].set_title("PCA: Healthy Control vs T2DM")
axes[0].legend()

# Panel derecho: varianza explicada acumulada
axes[1].bar(range(1, 11), varianza_explicada)
axes[1].plot(range(1, 11), np.cumsum(varianza_explicada), color="black", marker="o")
axes[1].set_xlabel("Componente principal")
axes[1].set_ylabel("% Varianza explicada")
axes[1].set_title("Varianza explicada por componente")

plt.tight_layout()
plt.savefig(f"{FIGURES_DIR}/02_pca_healthy_vs_t2dm.png", dpi=150)
print("Guardado: 02_pca_healthy_vs_t2dm.png")
print(f"Varianza explicada PC1+PC2: {varianza_explicada[0] + varianza_explicada[1]:.1f}%")
plt.close()
