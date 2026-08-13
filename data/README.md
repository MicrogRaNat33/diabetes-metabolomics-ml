# Datos

Los datos crudos NO se versionan en este repositorio (ver .gitignore).

## Fuente
**Study ID:** ST003390
**Título:** In-depth profiling of biosignatures for Type 2 diabetes mellitus cohort utilizing an integrated targeted LC-MS platform
**Institución:** First Affiliated Hospital of Dalian Medical University, Laboratory of Integrative Medicine
**Investigador principal:** Shurong Ma (mashurong@dmu.edu.cn)
**Repositorio:** Metabolomics Workbench
**URL:** https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST003390
**Diseño:** Estudio observacional, caso-control. n=300 (200 controles sanos, 100 T2D de diagnóstico reciente sin tratamiento previo)
**Plataforma analítica:** LC-MS dirigido (targeted)
**Fecha de envío:** 2024-07-18

## Estructura de los archivos crudos
El estudio incluye 6 análisis complementarios (`AN005559` a `AN005564`),
cada uno midiendo un panel distinto de metabolitos sobre las mismas muestras:
1 HILIC + 5 Reversed Phase.

**4 paneles cubren las 300 muestras completas** (200 Healthy + 100 T2DM)
y se usan en la matriz principal de clasificación:
`AN005559`, `AN005560`, `AN005561`, `AN005564`.

**2 paneles (`AN005562`, `AN005563`) son exclusivos del grupo T2DM**
(n=100, sin controles) — se excluyen de la matriz de clasificación por
no ser comparables entre grupos. Quedan documentados como fuente
potencial de análisis dirigido complementario dentro del grupo T2DM,
no incluido en el modelo de clasificación principal.

Algunos metabolitos fueron detectados en más de un panel (solapamiento
entre métodos cromatográficos); en esos casos se conservan ambas
mediciones, distinguidas con un sufijo del ID de análisis
(ej. `Serotonina` y `Serotonina__AN005561`).

## Cómo obtenerlos
1. Ir a la ficha del estudio: [link de arriba]
2. Click en "Download named metabolite data"
3. Descargar los 6 archivos `MSdata_ST003390_AN0055XX.txt`
4. Guardarlos en `data/raw/` (no se versiona, ver .gitignore)

## Formato de cada archivo
- Fila 1 (`Samples`): ID de cada muestra (columnas)
- Fila 2 (`Factors`): fenotipo (`Healthy Control` / `T2DM`)
- Fila 3+: un metabolito por fila, separador tab

## Carga programática
Ver `src/data.py`, función `load_raw_dataset()`.