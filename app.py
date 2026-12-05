"""Aplicación web para predicción de probabilidad de desvinculación · Nova BioPharma."""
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
    page_title="Predicción de Desvinculación · Nova BioPharma",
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

# Dominio válido del dataset IBM HR (combinado con app_config.json para coherencia entre pestañas)
RANGOS_DOMINIO = {
    "Age": (18, 60),
    "DistanceFromHome": (1, 29),
    "MonthlyIncome": (1000, 20000),
    "NumCompaniesWorked": (0, 9),
    "PercentSalaryHike": (11, 25),
    "TotalWorkingYears": (0, 40),
    "TrainingTimesLastYear": (0, 6),
    "YearsAtCompany": (0, 40),
    "YearsInCurrentRole": (0, 18),
    "YearsSinceLastPromotion": (0, 15),
    "YearsWithCurrManager": (0, 17),
}

# Coherencia estructura organizacional (verificada sobre el dataset IBM HR)
ROLES_POR_DEPARTAMENTO = {
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Human Resources": ["Human Resources", "Manager"],
    "Research & Development": [
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Research Director",
        "Manager",
    ],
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


def obtener_rango_numerico(col: str, cfg: dict):
    info = cfg["numericas"][col]
    min_dom, max_dom = RANGOS_DOMINIO.get(col, (info["min"], info["max"]))
    return min(info["min"], min_dom), max(info["max"], max_dom)


def obtener_rol_default(cfg: dict) -> str:
    """Garantiza que el JobRole precargado sea coherente con el Department por defecto."""
    dept_default = cfg["categoricas"]["Department"]["default"]
    rol_default = cfg["categoricas"]["JobRole"]["default"]
    roles_validos = ROLES_POR_DEPARTAMENTO.get(dept_default, cfg["categoricas"]["JobRole"]["opciones"])
    return rol_default if rol_default in roles_validos else roles_validos[0]


def validar_coherencia_fila(fila: dict, registro_num, fila_csv=None, cols_invalidas=None) -> list:
    """Valida reglas de coherencia lógica evaluando cada par de columnas si ambas son válidas."""
    cols_invalidas = cols_invalidas or set()
    errores = []

    def valido(*cols):
        return all(c not in cols_invalidas for c in cols)

    def armar_error(columna, valor, regla):
        item = {"Registro #": registro_num}
        if fila_csv is not None:
            item["Fila CSV (Excel)"] = fila_csv
        item.update({
            "Tipo": "Coherencia lógica",
            "Columna": columna,
            "Valor recibido": valor,
            "Regla": regla,
        })
        return item

    if valido("Age", "TotalWorkingYears"):
        age = int(fila["Age"])
        twy = int(fila["TotalWorkingYears"])
        if twy > age - 18:
            errores.append(armar_error(
                "TotalWorkingYears / Age",
                f"Exp={twy}, Edad={age}",
                "La experiencia total no puede superar Edad - 18",
            ))

    if valido("YearsAtCompany", "TotalWorkingYears"):
        yac = int(fila["YearsAtCompany"])
        twy = int(fila["TotalWorkingYears"])
        if yac > twy:
            errores.append(armar_error(
                "YearsAtCompany / TotalWorkingYears",
                f"Empresa={yac}, Exp={twy}",
                "La antigüedad en la empresa no puede superar la experiencia total",
            ))

    if valido("YearsInCurrentRole", "YearsAtCompany"):
        ycr = int(fila["YearsInCurrentRole"])
        yac = int(fila["YearsAtCompany"])
        if ycr > yac:
            errores.append(armar_error(
                "YearsInCurrentRole / YearsAtCompany",
                f"Rol={ycr}, Empresa={yac}",
                "Los años en el rol actual no pueden superar la antigüedad en la empresa",
            ))

    if valido("YearsWithCurrManager", "YearsAtCompany"):
        ywcm = int(fila["YearsWithCurrManager"])
        yac = int(fila["YearsAtCompany"])
        if ywcm > yac:
            errores.append(armar_error(
                "YearsWithCurrManager / YearsAtCompany",
                f"Líder={ywcm}, Empresa={yac}",
                "Los años con el líder actual no pueden superar la antigüedad en la empresa",
            ))

    if valido("YearsSinceLastPromotion", "YearsAtCompany"):
        yslp = int(fila["YearsSinceLastPromotion"])
        yac = int(fila["YearsAtCompany"])
        if yslp > yac:
            errores.append(armar_error(
                "YearsSinceLastPromotion / YearsAtCompany",
                f"Ascenso={yslp}, Empresa={yac}",
                "Los años desde el último ascenso no pueden superar la antigüedad en la empresa",
            ))

    if valido("Department", "JobRole"):
        dept = str(fila["Department"]).strip()
        role = str(fila["JobRole"]).strip()
        roles_validos = ROLES_POR_DEPARTAMENTO.get(dept)
        if roles_validos is not None and role not in roles_validos:
            errores.append(armar_error(
                "JobRole / Department",
                f"{role} en {dept}",
                f"Roles válidos para {dept}: {', '.join(roles_validos)}",
            ))

    return errores


def validar_lote(df_in: pd.DataFrame, cfg: dict) -> list:
    """Valida fila por fila el dominio y la coherencia lógica, devolviendo errores ordenados."""
    errores = []
    if df_in.empty:
        errores.append({
            "Registro #": "-",
            "Fila CSV (Excel)": "-",
            "Tipo": "Dominio",
            "Columna": "-",
            "Valor recibido": "(archivo vacío)",
            "Regla": "El CSV debe contener al menos un empleado",
        })
        return errores

    for registro_num, idx in enumerate(df_in.index, start=1):
        fila_csv = registro_num + 1  # Fila 1 = encabezados en CSV/Excel
        fila = df_in.loc[idx]
        cols_invalidas = set()

        # 1. Variables numéricas continuas
        for col in cfg["numericas"].keys():
            min_val, max_val = obtener_rango_numerico(col, cfg)
            val_raw = fila[col]
            val_num = pd.to_numeric(val_raw, errors="coerce")

            if pd.isna(val_raw) or (isinstance(val_raw, str) and val_raw.strip() == ""):
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": "Vacío / NaN",
                    "Regla": f"Entero obligatorio entre {min_val} y {max_val}",
                })
            elif pd.isna(val_num) or not np.isfinite(val_num) or float(val_num) != int(val_num):
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": str(val_raw),
                    "Regla": f"Debe ser entero entre {min_val} y {max_val}",
                })
            elif int(val_num) < min_val or int(val_num) > max_val:
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": str(int(val_num)),
                    "Regla": f"Entero entre {min_val} y {max_val}",
                })

        # 2. Variables ordinales
        for col, info in cfg["ordinales"].items():
            permitidos = set(info["opciones"])
            permitidos_str = ", ".join(str(x) for x in info["opciones"])
            val_raw = fila[col]
            val_num = pd.to_numeric(val_raw, errors="coerce")

            if pd.isna(val_raw) or (isinstance(val_raw, str) and val_raw.strip() == ""):
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": "Vacío / NaN",
                    "Regla": f"Valores permitidos: {permitidos_str}",
                })
            elif pd.isna(val_num) or not np.isfinite(val_num) or float(val_num) != int(val_num):
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": str(val_raw),
                    "Regla": f"Entero en: {permitidos_str}",
                })
            elif int(val_num) not in permitidos:
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": str(int(val_num)),
                    "Regla": f"Valores permitidos: {permitidos_str}",
                })

        # 3. Variables categóricas
        for col, info in cfg["categoricas"].items():
            permitidos = set(info["opciones"])
            permitidos_str = ", ".join(info["opciones"])
            val_raw = fila[col]

            if pd.isna(val_raw) or str(val_raw).strip() == "":
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": "Vacío / NaN",
                    "Regla": f"Categorías válidas: {permitidos_str}",
                })
            elif str(val_raw).strip() not in permitidos:
                cols_invalidas.add(col)
                errores.append({
                    "Registro #": registro_num,
                    "Fila CSV (Excel)": fila_csv,
                    "Tipo": "Dominio",
                    "Columna": col,
                    "Valor recibido": str(val_raw),
                    "Regla": f"Categorías válidas: {permitidos_str}",
                })

        # 4. Coherencia lógica para cada par de columnas válidas en esta fila
        errores.extend(validar_coherencia_fila(fila.to_dict(), registro_num, fila_csv, cols_invalidas))

    return errores


def preparar_tipos(df_in: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df_out = df_in[cfg["columnas"]].copy()
    for col in list(cfg["numericas"].keys()) + list(cfg["ordinales"].keys()):
        df_out[col] = pd.to_numeric(df_out[col], errors="raise").astype("int64")
    for col in cfg["categoricas"].keys():
        df_out[col] = df_out[col].astype(str).str.strip()
    return df_out


modelo = cargar_modelo()
cfg = cargar_config()
inicializar_bitacora()

COLUMNAS = cfg["columnas"]
UMBRAL = cfg["umbral_decision"]
ROL_DEFAULT = obtener_rol_default(cfg)

# ---------------------------------------------------------------- Barra lateral
with st.sidebar:
    st.header("Ficha del modelo")
    st.write(f"**Organización:** {cfg['organizacion']}")
    st.write(f"**Versión:** `{cfg['version_modelo']}`")
    st.write(f"**Entrenado:** {cfg['fecha_entrenamiento']}")
    st.write(f"**Algoritmo:** {cfg['algoritmo']}")
    st.write(f"**Umbral de clasificación:** {UMBRAL:.0%}")
    st.write("**Métricas en Test (offline):**")
    st.json(cfg["metricas_prueba"])
    st.caption(
        "Alcance predictivo: estima la probabilidad individual de desvinculación para "
        "apoyar la priorización y evaluación contextual por parte de RR. HH."
    )

st.title("🧬 Predicción de Desvinculación · Nova BioPharma")
st.write(
    "Estima la probabilidad individual o por lote de que un colaborador se desvincule voluntariamente, "
    "para apoyar la priorización de evaluaciones preventivas por parte de Recursos Humanos."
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
                    valor_def = ROL_DEFAULT if col == "JobRole" else info["default"]
                    caso[col] = destino.selectbox(
                        etiqueta,
                        info["opciones"],
                        index=info["opciones"].index(valor_def),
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
                    min_val, max_val = obtener_rango_numerico(col, cfg)
                    caso[col] = destino.number_input(
                        etiqueta,
                        min_value=min_val,
                        max_value=max_val,
                        value=info["default"],
                        step=1,
                        key=f"in_{col}",
                    )

        enviado = st.form_submit_button("Calcular probabilidad", type="primary", key="btn_predecir")

    if enviado:
        errores_caso = validar_coherencia_fila(caso, "Formulario")
        if errores_caso:
            st.error(
                f"Datos inconsistentes: se detectaron {len(errores_caso)} error(es) de coherencia "
                "lógica. Corregí los campos señalados antes de predecir."
            )
            st.dataframe(pd.DataFrame(errores_caso), hide_index=True, use_container_width=True)
        else:
            entrada = preparar_tipos(pd.DataFrame([caso]), cfg)

            t0 = time.perf_counter()
            probas = np.asarray(modelo.predict(entrada))
            tiempo_ms = (time.perf_counter() - t0) * 1000

            prob = float(probas[0, 1])
            pred_clase = "Yes" if prob >= UMBRAL else "No"

            resumen = (
                f"Dept={caso['Department']} | Rol={caso['JobRole']} | Edad={caso['Age']} | "
                f"Ingreso=${caso['MonthlyIncome']} | OverTime={caso['OverTime']} | "
                f"Antig={caso['YearsAtCompany']}a"
            )
            etiqueta_log = f"{pred_clase} (prob={prob:.3f})"
            registrar_en_bitacora(cfg["version_modelo"], "individual", 1, resumen, etiqueta_log, tiempo_ms)

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Probabilidad de desvinculación", f"{prob:.1%}")
            col_m2.metric(
                f"Clasificación (umbral {UMBRAL:.0%})",
                "Attrition pred: Yes" if pred_clase == "Yes" else "Attrition pred: No",
            )
            col_m3.metric("Tiempo de inferencia", f"{tiempo_ms:.1f} ms")

            if pred_clase == "Yes":
                st.warning(
                    f"**Alerta activa ({prob:.1%}):** la probabilidad estimada supera el umbral de "
                    f"clasificación ({UMBRAL:.0%}). Se sugiere priorizar el caso para evaluación "
                    "contextual por parte de RR. HH."
                )
            else:
                st.success(
                    f"**Sin alerta ({prob:.1%}):** la probabilidad estimada se ubica por debajo "
                    f"del umbral de clasificación ({UMBRAL:.0%})."
                )

            with st.expander("Ver registro enviado al modelo"):
                st.dataframe(entrada, hide_index=True)

# ---------------------------------------------------------------- Pestaña 2: Lote (CSV)
with tab_lote:
    st.write(
        "Subí un archivo CSV con los 27 predictores del modelo (puede incluir opcionalmente "
        "`EmployeeNumber` para conservar el legajo en el archivo de salida). "
        "Antes de predecir se validan el dominio de cada campo y la coherencia lógica entre columnas."
    )

    plantilla_dict = {"EmployeeNumber": 9999}
    for c in COLUMNAS:
        if c == "JobRole":
            plantilla_dict[c] = ROL_DEFAULT
        elif c in cfg["categoricas"]:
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
        try:
            lote_original = pd.read_csv(archivo)
        except Exception as error:
            st.error(f"No se pudo leer el archivo CSV: {error}")
        else:
            faltantes = [c for c in COLUMNAS if c not in lote_original.columns]
            if faltantes:
                st.error(
                    f"Lote rechazado: faltan columnas requeridas ({len(faltantes)}): "
                    f"{', '.join(faltantes)}"
                )
            else:
                errores_lote = validar_lote(lote_original, cfg)
                if errores_lote:
                    st.error(
                        f"Lote rechazado: se detectaron {len(errores_lote)} error(es) de dominio "
                        "o coherencia lógica. Corregí el CSV y volvé a intentarlo."
                    )
                    st.dataframe(
                        pd.DataFrame(errores_lote),
                        hide_index=True,
                        use_container_width=True,
                    )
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
                        resultado_lote["prediccion"] = np.where(
                            resultado_lote["prediccion_num"] == 1, "Yes", "No"
                        )
                        resultado_lote = resultado_lote.sort_values(
                            "prob_desvinculacion", ascending=False
                        ).reset_index(drop=True)

                        n_casos = len(resultado_lote)
                        n_alertas = int((resultado_lote["prediccion_num"] == 1).sum())

                        resumen_lote = (
                            f"Archivo={archivo.name} | N={n_casos} | "
                            f"OverTime=Yes: {(entrada_lote['OverTime'] == 'Yes').mean():.1%} | "
                            f"Edad med={entrada_lote['Age'].median():.0f} | "
                            f"Ingreso med=${entrada_lote['MonthlyIncome'].median():.0f}"
                        )
                        pred_lote_log = (
                            f"{n_alertas}/{n_casos} alertas ({n_alertas/n_casos:.1%}) | "
                            f"Prob media={probas_lote.mean():.3f} | Prob max={probas_lote.max():.3f}"
                        )
                        registrar_en_bitacora(
                            cfg["version_modelo"], "lote", n_casos, resumen_lote, pred_lote_log, tiempo_ms
                        )

                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("Empleados evaluados", f"{n_casos:,}")
                        k2.metric(f"Alertas (p ≥ {UMBRAL:.0%})", f"{n_alertas} ({n_alertas/n_casos:.1%})")
                        k3.metric("Probabilidad media", f"{probas_lote.mean():.1%}")
                        k4.metric("Tiempo del lote", f"{tiempo_ms:.1f} ms")

                        etiquetas_bins = [
                            "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
                            "50-60%", "60-70%", "70-80%", "80-90%", "90-100%",
                        ]
                        dist_prob = (
                            pd.cut(
                                probas_lote * 100,
                                bins=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100.0001],
                                labels=etiquetas_bins,
                                right=False,
                            )
                            .value_counts()
                            .reindex(etiquetas_bins, fill_value=0)
                        )
                        st.caption("Distribución de probabilidades estimadas de desvinculación (cantidad de empleados)")
                        st.bar_chart(dist_prob)

                        st.caption("Resultados ordenados de mayor a menor probabilidad estimada (primeros 100 registros):")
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
