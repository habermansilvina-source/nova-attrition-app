# Alerta Temprana de Desvinculación · Nova BioPharma

Aplicación web de despliegue para el Trabajo Práctico Integrador de **Implementación de modelos de aprendizaje automático** (ENAP – UBA, 2026).

## Problema de negocio y modelo seleccionado

- **Objetivo:** anticipar empleados con riesgo de desvinculación voluntaria para focalizar acciones preventivas de retención y evitar la pérdida de conocimiento técnico.
- **Modelo publicado:** Regresión Logística regularizada (`L2`, `C=0.1`, `class_weight="balanced"`) empaquetada junto con todo su pipeline de limpieza, imputación, ingeniería de atributos y escalado mediante **MLflow** (`model/`).
- **Criterio de selección:** mayor Recall (`65.96%`) y PR-AUC (`0.6735`) en Test con menor sobreajuste frente a LightGBM.

## Ficha del modelo

| Campo | Valor |
|---|---|
| Versión | `1.0.0` |
| Fecha de entrenamiento | 2026-11-29 |
| ROC-AUC (Test) | 0.7915 |
| PR-AUC (Test) | 0.6735 |
| Recall (Test) | 0.6596 |
| Precision (Test) | 0.3298 |
| Python | 3.13.18 |

## Estructura del repositorio

```text
nova-attrition-app/
├── app.py                        # Aplicación Streamlit (individual, lotes y bitácora)
├── app_config.json               # Configuración del formulario y ficha del modelo
├── bitacora_predicciones.csv     # Registro de predicciones (fecha, versión, entrada, salida, latencia)
├── requirements.txt              # Dependencias con versiones fijas
├── README.md                     # Documentación de uso y despliegue
├── model/                        # Paquete MLflow (MLmodel, model.pkl, firma, ejemplo)
└── datos_produccion/             # Lote reservado (10%) para Etapa 5 (Monitoreo)
```

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usar **Python 3.13** (la misma versión con la que se generó `model/model.pkl`).

## Despliegue en Streamlit Community Cloud

1. Subir el contenido de esta carpeta a la raíz de un repositorio público de GitHub.
2. En [share.streamlit.io](https://share.streamlit.io) elegir *Create app* -> seleccionar el repositorio, rama `main` y archivo principal `app.py`.
3. En *Advanced settings*, seleccionar **Python 3.13** y presionar *Deploy*.
