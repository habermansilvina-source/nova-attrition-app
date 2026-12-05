# Predicción de Desvinculación de Empleados · Nova BioPharma S.A.

Trabajo Práctico Integrador — **E72.1.02 Implementación de Modelos de Aprendizaje Automático** (ENAP · UBA).

**Integrantes:** Cosme Cesar Di Vagno, Leandro Bustamante y Silvina Haberman  
**Aplicación desplegada:** https://nova-attrition-app-6srkeffmvjehakjaisxbv7.streamlit.app/
**Tablero ágil (GitHub Projects):** https://github.com/habermansilvina-source/nova-attrition-app


---

## Estructura del repositorio

```text
nova-attrition-app/
├── app.py                      # Aplicación web en Streamlit (individual, lote CSV y bitácora)
├── app_config.json             # Parámetros operativos (columnas, dominios y umbral 0.50)
├── bitacora_predicciones.csv   # Registro persistente de inferencias (logging)
├── model/                      # Artefacto MLflow v1.0.0 (pipeline + Regresión Logística)
├── notebooks/
│   └── Colab_Final.ipynb       # EDA, preprocesamiento, modelado, equidad, monitoreo e interpretabilidad
├── data/
│   └── lote_produccion_nova.csv # Lote de prueba de producción (n = 147, opcional)
├── requirements.txt            # Dependencias de la aplicación web en producción
└── README.md
