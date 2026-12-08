# Predicción de Desvinculación de Empleados · Nova BioPharma S.A.

Trabajo Práctico Integrador — **E72.1.02 Implementación de Modelos de Aprendizaje Automático** (ENAP · UBA).

**Integrantes:** Cosme Cesar Di Vagno, Leandro Bustamante y Silvina Haberman    
**Aplicación desplegada:** https://nova-attrition-app-6srkeffmvjehakjaisxbv7.streamlit.app/    
**Tablero ágil (GitHub Projects):** https://github.com/users/habermansilvina-source/projects/3/views/1

---

## Estructura del repositorio

```text
nova-attrition-app/
├── README.md                           # Guía de descarga de datos, reproducción y ejecución local
├── requirements.txt                    # Versiones exactas de librerías validadas para producción
├── app.py                              # Aplicación web en Streamlit (1 caso, lote CSV y bitácora)
├── app_config.json                     # Parámetros operativos desacoplados (umbral = 0,50, versión)
├── model/                              # Artefacto empaquetado en MLflow (v1.0.0, mlflow.pyfunc)
│   ├── MLmodel                         # Metadatos y firma del modelo serializado
│   ├── python_model.pkl                # Pipeline completo (preprocess_nova + RL balanceada)
│   └── conda.yaml / requirements.txt   # Entorno interno registrado por MLflow
├── notebooks/                          # Entorno experimental separado del entorno productivo
│   ├── Colab_Final.ipynb               # EDA, modelado, errores, equidad, monitoreo e interpretabilidad
│   └── Despliegue.ipynb                # Empaquetado aislado del artefacto v1.0.0 en MLflow
└── [Artefactos externos / generados en ejecución]
    ├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Dataset original (se descarga desde Kaggle)
    ├── plantilla_nova.csv                      # Plantilla CSV descargable desde la app (modo lote)
    └── bitacora_predicciones.csv               # Registro persistente de inferencias y latencia
```

---

## Datos

Se utiliza el dataset público **IBM HR Analytics Employee Attrition & Performance** (1.470 empleados, 35 variables; variable objetivo `Attrition`), descargado programáticamente en `notebooks/Colab_Final.ipynb` mediante `kagglehub`:

- **Dataset Kaggle:** `pavansubhasht/ibm-hr-analytics-attrition-dataset`
- **Archivo:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`

Antes del análisis exploratorio se separa un 10% estratificado (`n = 147`) como lote de producción simulado; el 90% restante (`n = 1.323`) se divide en entrenamiento (`70%`, `n = 1.029`) y evaluación offline (`20%`, `n = 294`).

---

## Cómo ejecutar cada parte

### Entrenamiento, evaluación, monitoreo e interpretabilidad (Notebook)

1. Abrir `notebooks/Colab_Final.ipynb` en Google Colab (o Jupyter local).
2. Tener en cuenta que las primeras celdas instalan automáticamente las dependencias y descargan el dataset desde Kaggle.
3. Para correr el notebook y visualizar todas las salidas (incluyendo el análisis de errores), seguir este procedimiento:
   1. Ejecutar los bloques de código desde el **1 hasta el 3.4**.
   2. Volver a ejecutar los bloques de código desde el **1 hasta el 3.1**.
   3. Ejecutar los bloques desde el **5 en adelante**.

> **Nota:** El Colaboratory de despliegue se encuentra por separado en `notebooks/Despliegue.ipynb`.

**Recorrido del notebook:** EDA y validaciones lógicas → Pipeline reproducible → `GridSearchCV` (Regresión Logística) y `BayesSearchCV` (LightGBM) → Análisis de errores (Responsible AI), beneficio económico y equidad (`Fairlearn`) → Monitoreo en producción (IC 95%, PSI, CSI, Wasserstein y Clasificador de Dominio) → Interpretabilidad global (importancia por permutación) y local (3 casos individuales).

### 2. Aplicación web en forma local (Streamlit)
Requiere Python 3.11+ (entorno de producción validado con Python 3.13 y `scikit-learn==1.6.1`).

```bash
git clone [https://github.com/habermansilvina-source/nova-attrition-app.git](https://github.com/habermansilvina-source/nova-attrition-app.git)
cd nova-attrition-app
pip install -r requirements.txt
streamlit run app.py
```

### 3. Uso de la aplicación
- **Un caso:** carga los 27 predictores en un formulario por secciones y devuelve la probabilidad estimada de desvinculación y si supera el umbral operativo (`50%`).
- **Lote (CSV):** incluye plantilla descargable, valida dominio y 6 reglas de coherencia lógica antes de inferir, y devuelve un CSV ordenado de mayor a menor probabilidad.
- **Bitácora:** muestra y permite descargar el historial de predicciones con timestamp UTC, versión del modelo (`1.0.0`), resumen de entrada, resultados y latencia en milisegundos.
