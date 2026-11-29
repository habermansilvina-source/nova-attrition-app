"""Aplicación web para predicción de riesgo de desvinculación · Nova BioPharma."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).parent
ARCHIVO_BITACORA = CARPETA / "bitacora_predicciones.csv"
COLUMNAS_BITACORA = [
    "fecha_hora_utc",
    "version_modelo",
    "modo",
    "cantidad_casos",
    "resumen_entrada",
    "prediccion",
    "tiempo_ejecucion_ms",
]

st.set_page_config(
    page_title="Alerta Temprana de Desvinculación · Nova BioPharma",
    page_icon="🧬",
    layout="wide",
)

ETIQUETAS = {
    "Age": "Edad (años)",
    "Gender": "Género",
    "MaritalStatus": "Estado civil",
    "DistanceFromHome": "Distancia al trabajo (millas)",
    "Education": "Nivel educativo",
    "EducationField": "Área de formación",
    "Department": "Departamento",
    "JobRole": "Rol / Puesto",
    "JobLevel": "Nivel jerárquico",
    "BusinessTravel": "Frecuencia de viajes",
    "OverTime": "Realiza horas extras",
    "MonthlyIncome": "Salario mensual bruto (USD)",
    "PercentSalaryHike": "Último aumento salarial (%)",
    "StockOptionLevel": "Nivel de opciones sobre acciones",
    "TotalWorkingYears": "Años totales de experiencia laboral",
    "NumCompaniesWorked": "Empresas anteriores",
    "YearsAtCompany": "Antigüedad en Nova BioPharma (años)",
    "YearsInCurrentRole": "Años en el rol actual",
    "YearsSinceLastPromotion": "Años desde el último ascenso",
    "YearsWithCurrManager": "Años con el líder actual",
    "TrainingTimesLastYear": "Capacitaciones el último año",
    "JobSatisfaction": "Satisfacción con el puesto",
    "EnvironmentSatisfaction": "Satisfacción con el ambiente laboral",
    "RelationshipSatisfaction": "Satisfacción con relaciones laborales",
    "JobInvolvement": "Nivel de compromiso (involvement)",
    "WorkLifeBalance": "Equilibrio vida personal / laboral",
    "PerformanceRating": "Evaluación de desempeño",
}

ESCALAS_ORDINALES = {
    "Education": {1: "1 - Secundario", 2: "2 - Terciario", 3: "3 - Grado", 4: "4 - Maestría", 5: "5 - Doctorado"},
    "JobLevel": {1: "1 - Inicial", 2: "2 - Semi-senior", 3: "3 - Senior", 4: "4 - Gerencia", 5: "5 - Dirección"},
    "StockOptionLevel": {0: "0 - Sin acciones", 1: "1 - Nivel 1", 2: "2 - Nivel 2", 3: "3 - Nivel 3"},
    "PerformanceRating": {1: "1 - Bajo", 2: "2 - Bueno", 3: "3 - Excelente", 4: "4 - Sobresaliente"},
    "WorkLifeBalance": {1: "1 - Malo", 2: "2 - Bueno", 3: "3 - Muy bueno", 4: "4 - Excelente"},
    "JobSatisfaction": {1: "1 - Baja", 2: "2 - Media", 3: "3 - Alta", 4: "4 - Muy alta"},
    "EnvironmentSatisfaction": {1: "1 - Baja", 2: "2 - Media", 3: "3 - Alta", 4: "4 - Muy alta"},
    "RelationshipSatisfaction": {1: "1 - Baja", 2: "2 - Media", 3: "3 - Alta", 4: "4 - Muy alta"},
    "JobInvolvement": {1: "1 - Bajo", 2: "2 - Medio", 3: "3 - Alto", 4: "4 - Muy alto"},
}

SECCIONES_FORMULARIO = [
    (
        "1. Perfil personal y formación",
        ["Age", "Gender", "MaritalStatus", "DistanceFromHome", "Education", "EducationField"],
    ),
    (
        "2. Puesto, carga laboral y compensación",
        [
            "Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
            "MonthlyIncome", "PercentSalaryHike", "StockOptionLevel",
        ],
    ),
    (
        "3. Trayectoria y antigüedad",
        [
            "TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany",
            "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
            "TrainingTimesLastYear",
        ],
    ),
    (
        "4. Clima, satisfacción y desempeño",
        [
            "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
            "JobInvolvement", "WorkLifeBalance", "PerformanceRating",
        ],
    ),
]


@st.cache_resource
def cargar_modelo():
    return mlflow.pyfunc.load_model(str(CARPETA / "model"))


@st.cache_data
def cargar_config():
    with open(CARPETA / "app_config.json", encoding="utf-8") as f:
        return json.load(f)


def inicializar_bitacora():
    if not ARCHIVO_BITACORA.exists():
        pd.DataFrame(columns=COLUMNAS_BITACORA).to_csv(ARCHIVO_BITACORA, index=False)


def registrar_en_bitacora(version, modo, cantidad, resumen_entrada, prediccion, tiempo_ms):
    inicializar_bitacora()
    fila = pd.DataFrame([{
        "fecha_hora_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "version_modelo": version,
        "modo": modo,
        "cantidad_casos": int(cantidad),
        "resumen_entrada": resumen_entrada,
        "prediccion": prediccion,
        "tiempo_ejecucion_ms": round(float(tiempo_ms), 2),
    }])
    fila.to_csv(ARCHIVO_BITACORA, mode="a", header=False, index=False)


def clasificar_riesgo(prob, umbral_medio, umbral_alto):
    if prob >= umbral_alto:
        return "Alto"
    if prob >= umbral_medio:
        return "Medio"
    return "Bajo"


def preparar_tipos(df_in: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df_out = df_in[cfg["columnas"]].copy()
    for col in list(cfg["numericas"].keys()) + list(cfg["ordinales"].keys()):
        df_out[col] = pd.to_numeric(df_out[col], errors="raise").astype("int64")
    for col in cfg["categoricas"].keys():
        df_out[col] = df_out[col].astype(str)
    return df_out


modelo = cargar_modelo()
cfg = cargar_config()
inicializar_bitacora()

COLUMNAS = cfg["columnas"]
UMBRAL = cfg["umbral_decision"]
UMBRAL_ALTO = cfg["umbral_riesgo_alto"]

# ---------------------------------------------------------------- Barra lateral
with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Organización:** {cfg['organizacion']}")
    st.write(f"**Versión:** `{cfg['version_modelo']}`")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write(f"**Umbral de alerta:** {UMBRAL:.0%} (Riesgo alto ≥ {UMBRAL_ALTO:.0%})")
    st.write("**Métricas en Test (offline):**")
    st.json(cfg["metricas_prueba"])
    st.caption(
        "Prioridad de negocio: maximizar Recall para evitar la pérdida de talento técnico "
        "y usar la probabilidad para graduar la intervención de RR. HH."
    )

st.title("🧬 Alerta Temprana de Desvinculación · Nova BioPharma")
st.write(
    "Estima la probabilidad individual o por lote de que un colaborador se desvincule voluntariamente, "
    "para priorizar acciones preventivas de retención."
)

tab_caso, tab_lote, tab_bitacora = st.tabs(["Un caso", "Lote (CSV)", "Bitácora"])

# ---------------------------------------------------------------- Pestaña 1: Un caso
with tab_caso:
    with st.form("formulario_individual"):
        caso = {}
        for titulo_sec, cols_sec in SECCIONES_FORMULARIO:
            st.subheader(titulo_sec)
            c1, c2, c3 = st.columns(3)
            columnas_ui = [c1, c2, c3]
            for idx, col in enumerate(cols_sec):
                destino = columnas_ui[idx % 3]
                etiqueta = ETIQUETAS.get(col, col)
                if col in cfg["categoricas"]:
                    info = cfg["categoricas"][col]
                    caso[col] = destino.selectbox(
                        etiqueta,
                        info["opciones"],
                        index=info["opciones"].index(info["default"]),
                        key=f"in_{col}",
                    )
                elif col in cfg["ordinales"]:
                    info = cfg["ordinales"][col]
                    mapa = ESCALAS_ORDINALES.get(col, {})
                    caso[col] = destino.selectbox(
                        etiqueta,
                        info["opciones"],
                        index=info["opciones"].index(info["default"]),
                        format_func=lambda v, m=mapa: m.get(v, str(v)),
                        key=f"in_{col}",
                    )
                else:
                    info = cfg["numericas"][col]
                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=info["min"],
                        max_value=info["max"],
                        value=info["default"],
                        step=1,
                        key=f"in_{col}",
                    )

        enviado = st.form_submit_button("Predecir riesgo", type="primary", key="btn_predecir")

    if enviado:
        entrada = preparar_tipos(pd.DataFrame([caso]), cfg)

        t0 = time.perf_counter()
        probas = np.asarray(modelo.predict(entrada))
        tiempo_ms = (time.perf_counter() - t0) * 1000

        prob = float(probas[0, 1])
        pred_clase = "Yes" if prob >= UMBRAL else "No"
        riesgo = clasificar_riesgo(prob, UMBRAL, UMBRAL_ALTO)

        resumen = (
            f"Dept={caso['Department']} | Rol={caso['JobRole']} | Edad={caso['Age']} | "
            f"Ingreso=${caso['MonthlyIncome']} | OverTime={caso['OverTime']} | "
            f"Antig={caso['YearsAtCompany']}a"
        )
        etiqueta_log = f"{pred_clase} (prob={prob:.3f}, riesgo={riesgo})"
        registrar_en_bitacora(cfg["version_modelo"], "individual", 1, resumen, etiqueta_log, tiempo_ms)

        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Probabilidad de desvinculación", f"{prob:.1%}")
        col_m2.metric("Nivel de riesgo", riesgo)
        col_m3.metric("Tiempo de inferencia", f"{tiempo_ms:.1f} ms")

        if riesgo == "Alto":
            st.error(
                f"**Alerta Alta ({prob:.1%}):** Alta probabilidad de desvinculación. "
                "Recomendación: entrevista prioritaria con RR. HH. y revisión de compensación / carga horaria."
            )
        elif riesgo == "Medio":
            st.warning(
                f"**Alerta Media ({prob:.1%}):** Riesgo moderado de desvinculación. "
                "Recomendación: charla preventiva de desarrollo, clima laboral y esquema de viajes/horas extras."
            )
        else:
            st.success(
                f"**Riesgo Bajo ({prob:.1%}):** Perfil estable bajo el umbral operativo ({UMBRAL:.0%})."
            )

        with st.expander("Ver registro enviado al modelo"):
            st.dataframe(entrada, hide_index=True)

# ---------------------------------------------------------------- Pestaña 2: Lote (CSV)
with tab_lote:
    st.write(
        "Subí un archivo CSV con los 27 predictores del modelo (puede incluir opcionalmente "
        "`EmployeeNumber` para conservar el legajo en el archivo de salida)."
    )

    plantilla_dict = {"EmployeeNumber": 9999}
    for c in COLUMNAS:
        if c in cfg["categoricas"]:
            plantilla_dict[c] = cfg["categoricas"][c]["default"]
        elif c in cfg["ordinales"]:
            plantilla_dict[c] = cfg["ordinales"][c]["default"]
        else:
            plantilla_dict[c] = cfg["numericas"][c]["default"]

    plantilla = pd.DataFrame([plantilla_dict])
    st.download_button(
        "Descargar plantilla CSV",
        plantilla.to_csv(index=False),
        file_name="plantilla_nova.csv",
        mime="text/csv",
    )

    archivo = st.file_uploader("Subir archivo CSV para predicción por lotes", type="csv")
    if archivo is not None:
        lote_original = pd.read_csv(archivo)
        faltantes = [c for c in COLUMNAS if c not in lote_original.columns]
        if faltantes:
            st.error(f"Faltan columnas requeridas: {', '.join(faltantes)}")
        else:
            try:
                entrada_lote = preparar_tipos(lote_original, cfg)
                t0 = time.perf_counter()
                probas_lote = np.asarray(modelo.predict(entrada_lote))[:, 1]
                tiempo_ms = (time.perf_counter() - t0) * 1000
            except Exception as error:
                st.error(f"El modelo rechazó los datos del lote: {error}")
            else:
                resultado_lote = lote_original.copy()
                resultado_lote["prob_desvinculacion"] = np.round(probas_lote, 4)
                resultado_lote["prediccion_num"] = (probas_lote >= UMBRAL).astype(int)
                resultado_lote["prediccion"] = np.where(resultado_lote["prediccion_num"] == 1, "Yes", "No")
                resultado_lote["nivel_riesgo"] = [
                    clasificar_riesgo(p, UMBRAL, UMBRAL_ALTO) for p in probas_lote
                ]

                n_casos = len(resultado_lote)
                n_alertas = int((resultado_lote["prediccion_num"] == 1).sum())
                n_altas = int((resultado_lote["nivel_riesgo"] == "Alto").sum())

                resumen_lote = (
                    f"Archivo={archivo.name} | N={n_casos} | "
                    f"OverTime=Yes: {(entrada_lote['OverTime'] == 'Yes').mean():.1%} | "
                    f"Edad med={entrada_lote['Age'].median():.0f} | "
                    f"Ingreso med=${entrada_lote['MonthlyIncome'].median():.0f}"
                )
                pred_lote_log = (
                    f"{n_alertas}/{n_casos} alertas ({n_alertas/n_casos:.1%}) | "
                    f"Riesgo Alto={n_altas} | Prob media={probas_lote.mean():.3f}"
                )
                registrar_en_bitacora(
                    cfg["version_modelo"], "lote", n_casos, resumen_lote, pred_lote_log, tiempo_ms
                )

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Empleados evaluados", f"{n_casos:,}")
                k2.metric("Alertas (Yes)", f"{n_alertas} ({n_alertas/n_casos:.1%})")
                k3.metric("Riesgo Alto", f"{n_altas}")
                k4.metric("Tiempo del lote", f"{tiempo_ms:.1f} ms")

                st.bar_chart(resultado_lote["nivel_riesgo"].value_counts().reindex(["Bajo", "Medio", "Alto"], fill_value=0))
                st.dataframe(resultado_lote.head(100), hide_index=True)

                st.download_button(
                    "Descargar predicciones CSV",
                    resultado_lote.to_csv(index=False),
                    file_name="predicciones_nova.csv",
                    mime="text/csv",
                )

# ---------------------------------------------------------------- Pestaña 3: Bitácora
with tab_bitacora:
    st.subheader("Bitácora de predicciones")
    st.caption(
        "Registra fecha/hora, versión del modelo, resumen de datos de entrada, predicción y tiempo de ejecución."
    )
    df_bitacora = pd.read_csv(ARCHIVO_BITACORA)
    if df_bitacora.empty:
        st.info("Todavía no hay predicciones registradas en esta sesión.")
    else:
        b1, b2 = st.columns(2)
        b1.metric("Eventos registrados", len(df_bitacora))
        b2.metric("Tiempo promedio de inferencia", f"{df_bitacora['tiempo_ejecucion_ms'].mean():.2f} ms")
        st.dataframe(df_bitacora.iloc[::-1], hide_index=True, use_container_width=True)
        st.download_button(
            "Descargar bitácora CSV",
            df_bitacora.to_csv(index=False),
            file_name="bitacora_predicciones.csv",
            mime="text/csv",
        )
