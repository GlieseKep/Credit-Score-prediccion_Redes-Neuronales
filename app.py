"""App web para predecir el Credit Score de un cliente con dos modelos:
Regresión Logística (modelo tradicional del RDA1) y Red Neuronal (Keras, Proyecto 3).

Ejecutar con:  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import utils

st.set_page_config(page_title="Predicción de Credit Score", page_icon="💳", layout="wide")

# Secciones del formulario: (título, columnas)
SECCIONES = [
    ("👤 Datos personales", ["Age", "Occupation"]),
    ("💰 Ingresos", ["Annual_Income", "Monthly_Inhand_Salary", "Monthly_Balance",
                    "Amount_invested_monthly"]),
    ("🏦 Cuentas y créditos", ["Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate",
                              "Num_of_Loan", "Num_Credit_Inquiries", "Credit_Mix",
                              "Credit_History_Age"]),
    ("🧾 Comportamiento de pago", ["Delay_from_due_date", "Num_of_Delayed_Payment",
                                  "Changed_Credit_Limit", "Outstanding_Debt",
                                  "Credit_Utilization_Ratio", "Total_EMI_per_month",
                                  "Payment_of_Min_Amount", "Payment_Behaviour"]),
]
PRESTAMOS = [f"Last_Loan_{i}" for i in range(1, 10)]

# Columnas de probabilidad de la tabla del CSV: nombre interno -> título visible
COLUMNAS_PROBABILIDAD = {
    "Probabilidad_RL": "Probabilidad RL",
    "Probabilidad_Red": "Probabilidad Red",
    **{f"RL_{c}": f"RL: P({c})" for c in utils.CLASES},
    **{f"Red_{c}": f"Red: P({c})" for c in utils.CLASES},
}

# El panel de resultado se queda visible al bajar por el formulario
st.markdown(
    """<style>
    [data-testid="stColumn"]:has(.st-key-panel_resultado) { align-self: stretch; }
    [data-testid="stLayoutWrapper"]:has(> .st-key-panel_resultado) { position: sticky; top: 4rem; }
    </style>""",
    unsafe_allow_html=True,
)


def inicializar_estado():
    """Guarda en session_state el valor de cada campo (así se pueden rellenar desde código)."""
    for col, valor in utils.valores_por_defecto().items():
        st.session_state.setdefault(col, valor)


def rellenar_ejemplo():
    """Copia en el formulario un cliente al azar del dataset (para la demo)."""
    fila = utils.cargar_datos().sample(1).iloc[0]
    valores = {}
    for col in utils.valores_por_defecto():
        es_entero = col in utils.NUMERICAS and utils.NUMERICAS[col][4]
        valor = fila[col]
        if col in utils.NUMERICAS:
            valor = int(valor) if es_entero else float(valor)
        valores[col] = st.session_state[col] = valor
    st.session_state["ejemplo"] = {"valores": valores, "real": fila["Credit_Score"]}


def rellenar_aleatorio():
    """Rellena el formulario con un cliente generado al azar (no existe en el dataset)."""
    for col, valor in utils.generar_aleatorio().items():
        st.session_state[col] = valor
    st.session_state["ejemplo"] = None          # no hay valor real con el que comparar


def campo(col):
    """Dibuja el control adecuado para una variable y devuelve su valor.

    Los números usan los límites lógicos de LIMITES_FORMULARIO (más amplios que el dataset).
    """
    if col in utils.NUMERICAS:
        etiqueta, _, _, _, entero = utils.NUMERICAS[col]
        minimo, maximo = utils.LIMITES_FORMULARIO[col]
        if entero:
            return st.number_input(etiqueta, min_value=minimo, max_value=maximo, step=1, key=col)
        return st.number_input(etiqueta,
                               min_value=None if minimo is None else float(minimo),
                               max_value=None if maximo is None else float(maximo),
                               step=1.0, format="%.2f", key=col)
    etiqueta, opciones = utils.CATEGORICAS[col]
    return st.selectbox(etiqueta, opciones, key=col)


def tarjeta(modelo, clase, detalle):
    """Tarjeta con la clase predicha por un modelo."""
    color = utils.COLORES[clase]
    st.markdown(
        f"""<div style="border-left:8px solid {color};padding:12px 16px;border-radius:8px;
        background:{color}1a;margin-bottom:12px;min-height:118px">
        <div style="font-size:0.9rem;opacity:.8">{modelo}</div>
        <div style="font-size:1.8rem;font-weight:700;color:{color};line-height:1.25">{clase}</div>
        <div style="font-size:0.95rem">{utils.ETIQUETAS_CLASE[clase]}</div>
        <div style="font-size:0.9rem;margin-top:4px">{detalle}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def grafico_probabilidades(fila, prefijo):
    """Barras con la probabilidad que un modelo asigna a cada clase.

    `prefijo` es "RL_" (Regresión Logística) o "Red_" (red neuronal).
    """
    datos = pd.DataFrame({"Clase": utils.CLASES,
                          "Probabilidad": [fila[prefijo + c] for c in utils.CLASES]})
    grafico = (
        alt.Chart(datos)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Clase:N", sort=utils.CLASES, title=None),
            color=alt.Color("Clase:N", legend=None,
                            scale=alt.Scale(domain=utils.CLASES,
                                            range=[utils.COLORES[c] for c in utils.CLASES])),
            tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".1%")],
        )
        .properties(height=140)
    )
    etiquetas = grafico.mark_text(align="left", dx=4).encode(
        text=alt.Text("Probabilidad:Q", format=".1%"), color=alt.value("currentColor"))
    st.altair_chart(grafico + etiquetas, width="stretch")


def mostrar_resultado(fila, real=None):
    """Resultados lado a lado: clase y probabilidad de cada modelo, y si coinciden."""
    c1, c2 = st.columns(2)
    with c1:
        tarjeta(utils.NOMBRE_RL, fila["Prediccion_RL"],
                f"Probabilidad: <b>{fila['Probabilidad_RL']:.1%}</b>")
    with c2:
        tarjeta(utils.NOMBRE_RED, fila["Prediccion_Red"],
                f"Probabilidad: <b>{fila['Probabilidad_Red']:.1%}</b>")

    if fila["Coinciden"]:
        st.success(f"✅ Ambos modelos coinciden: **{fila['Prediccion_RL']}**")
    else:
        st.warning(f"⚠️ Los modelos no coinciden: Regresión Logística → **{fila['Prediccion_RL']}**, "
                   f"Red Neuronal → **{fila['Prediccion_Red']}**")

    if real:
        st.caption(f"Valor real de este cliente en el dataset: **{real}** · "
                   f"Regresión Logística {'✅' if fila['Prediccion_RL'] == real else '❌'} · "
                   f"Red Neuronal {'✅' if fila['Prediccion_Red'] == real else '❌'}")

    # Probabilidades de cada clase, un gráfico por modelo (mismo orden que las tarjetas)
    st.markdown("**Probabilidades por clase**")
    g1, g2 = st.columns(2)
    with g1:
        st.caption(f"{utils.NOMBRE_RL} (`predict_proba()`)")
        grafico_probabilidades(fila, "RL_")
    with g2:
        st.caption(f"{utils.NOMBRE_RED} (`predict()`, softmax)")
        grafico_probabilidades(fila, "Red_")


def tabla_metricas(metricas):
    """Tabla de métricas de prueba de ambos modelos, leída de metricas.json."""
    filas = {nombre: {"Accuracy": m["accuracy"], "Precision": m["precision"],
                      "Recall": m["recall"], "F1": m["f1"]}
             for nombre, m in metricas["modelos"].items()}
    return pd.DataFrame(filas).T


# ---------------------------------------------------------------- página
st.title("💳 Predicción de Credit Score")
st.write(
    "Ingresa los datos financieros de un cliente y **dos modelos** entrenados con el dataset "
    "*Credit Score Classification* de Kaggle estimarán si su puntaje de crédito es **Good**, "
    "**Standard** o **Poor**: una **Regresión Logística** (modelo tradicional) y una "
    "**Red Neuronal** entrenada con Keras."
)

try:
    with st.spinner("Cargando modelos (TensorFlow tarda unos segundos la primera vez)…"):
        modelos = utils.cargar_modelos()
        metricas = utils.cargar_metricas()
except FileNotFoundError as e:
    st.error(f"Faltan archivos del modelo: `{e}`. Colócalos en la misma carpeta que `app.py` "
             "(se generan al ejecutar el notebook del Proyecto 3) y recarga la página.")
    st.stop()
except Exception as e:
    st.error(f"No se pudieron cargar los modelos: {e}\n\nVerifica que las librerías instaladas "
             "coincidan con `requirements.txt` (en especial `scikit-learn`, `tensorflow` y `keras`).")
    st.stop()

datos_ejemplo = utils.cargar_datos()
inicializar_estado()

tab_form, tab_metricas, tab_lote = st.tabs(
    ["📝 Formulario", "📊 Métricas de los modelos", "📂 Cargar registros (CSV)"])

# ---------------------------------------------------------------- pestaña 1: formulario
with tab_form:
    col_form, col_res = st.columns([3, 2], gap="large")

    with col_form:
        b1, b2 = st.columns(2)
        b1.button("🎲 Cliente aleatorio del dataset", on_click=rellenar_ejemplo,
                  disabled=datos_ejemplo is None, width="stretch",
                  help="Copia un cliente real del dataset; al predecir se muestra su valor real.")
        b2.button("🎰 Generar cliente aleatorio", on_click=rellenar_aleatorio, width="stretch",
                  help="Crea un cliente nuevo con valores al azar dentro de los rangos del "
                       "entrenamiento (no existe en el dataset, así que no tiene valor real).")
        with st.form("formulario"):
            for titulo, columnas in SECCIONES:
                st.subheader(titulo)
                c1, c2 = st.columns(2)
                for i, col in enumerate(columnas):
                    with (c1 if i % 2 == 0 else c2):
                        campo(col)
            with st.expander("📋 Historial de préstamos (1 = más reciente, 9 = más antiguo)"):
                c1, c2, c3 = st.columns(3)
                for i, col in enumerate(PRESTAMOS):
                    with (c1, c2, c3)[i % 3]:
                        campo(col)
            # Un solo botón: predice con los dos modelos a la vez
            enviado = st.form_submit_button("🔮 Predecir con ambos modelos", type="primary",
                                            width="stretch")

    if enviado:
        entradas = {col: st.session_state[col] for col in utils.valores_por_defecto()}
        st.session_state["resultado"] = utils.predecir(modelos, entradas).iloc[0]
        # El valor real solo se muestra si el formulario sigue igual al ejemplo cargado
        ejemplo = st.session_state.get("ejemplo")
        st.session_state["real"] = ejemplo["real"] if ejemplo and ejemplo["valores"] == entradas else None
        # Valores fuera del rango que vieron los modelos al entrenar
        st.session_state["avisos"] = utils.fuera_de_rango(entradas)

    with col_res, st.container(key="panel_resultado"):
        st.subheader("Resultado")
        if "resultado" in st.session_state:
            avisos = st.session_state.get("avisos")
            if avisos:
                st.warning("Algunos valores están fuera del rango con el que se entrenaron los "
                           "modelos; la predicción puede ser menos fiable:\n\n- " + "\n- ".join(avisos))
            mostrar_resultado(st.session_state["resultado"], st.session_state.get("real"))
        else:
            st.info("Completa el formulario y pulsa **Predecir con ambos modelos** para ver el resultado.")

        st.markdown("**Métricas en el conjunto de prueba**")
        st.dataframe(tabla_metricas(metricas).style.format("{:.3f}"), width="stretch")
        st.caption("Precision, recall y F1 con promedio macro. Leídas de `metricas.json`.")

# ---------------------------------------------------------------- pestaña 2: métricas
with tab_metricas:
    st.write(
        f"{metricas['descripcion']} Valores leídos de `metricas.json`, exportado desde el "
        f"notebook ({metricas['n_test']:,} registros de prueba; 0 a 1, 1 = lo deseado)."
    )
    tabla = tabla_metricas(metricas)
    st.dataframe(tabla.style.format("{:.3f}").highlight_max(axis=0, color="#2f9e4433"),
                 width="stretch")

    # Gráfico de barras agrupadas: una barra por modelo en cada métrica
    largo = tabla.reset_index(names="Modelo").melt(id_vars="Modelo", var_name="Métrica",
                                                   value_name="Valor")
    grafico = (
        alt.Chart(largo)
        .mark_bar()
        .encode(
            x=alt.X("Métrica:N", title=None, sort=list(tabla.columns), axis=alt.Axis(labelAngle=0)),
            xOffset="Modelo:N",
            y=alt.Y("Valor:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Modelo:N", scale=alt.Scale(range=["#f08cb4", "#1c3f94"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Modelo", "Métrica", alt.Tooltip("Valor:Q", format=".3f")],
        )
        .properties(height=320)
    )
    st.altair_chart(grafico, width="stretch")

    st.subheader("Matrices de confusión")
    st.caption("Filas = clase real, columnas = clase predicha.")
    columnas = st.columns(len(metricas["modelos"]))
    for col, (nombre, m) in zip(columnas, metricas["modelos"].items()):
        with col:
            st.markdown(f"**{nombre}**")
            st.dataframe(pd.DataFrame(m["matriz_confusion"],
                                      index=[f"Real {c}" for c in metricas["clases"]],
                                      columns=[f"Pred. {c}" for c in metricas["clases"]]),
                         width="stretch")

# ---------------------------------------------------------------- pestaña 3: CSV
with tab_lote:
    st.write(
        "Sube un archivo CSV con las mismas columnas del dataset (una fila por cliente). "
        "Cada fila se predice con los dos modelos. Si el archivo incluye la columna "
        "`Credit_Score`, se compara con las predicciones."
    )
    archivo = st.file_uploader("Archivo CSV", type="csv")
    usar_ejemplo = st.button("Usar 20 registros de ejemplo del dataset",
                             disabled=datos_ejemplo is None)

    if usar_ejemplo:
        st.session_state["lote"] = datos_ejemplo.sample(min(20, len(datos_ejemplo)))
    elif archivo is not None and st.session_state.get("lote_id") != archivo.file_id:
        # Solo se lee cuando se sube un archivo nuevo
        st.session_state["lote_id"] = archivo.file_id
        try:
            st.session_state["lote"] = pd.read_csv(archivo)
        except Exception as e:
            st.session_state.pop("lote", None)
            st.error(f"No se pudo leer el archivo como CSV: {e}")

    if "lote" in st.session_state:
        datos = st.session_state["lote"].copy()
        errores, avisos = utils.validar(datos)
        if errores:
            st.error("El archivo no tiene el formato esperado:\n\n- " + "\n- ".join(errores))
        else:
            if avisos:
                st.warning("Se puede predecir, pero revisa estos valores:\n\n- " + "\n- ".join(avisos))
            for col in utils.NUMERICAS:
                datos[col] = pd.to_numeric(datos[col])
            res = utils.predecir(modelos, datos)
            tabla = pd.concat([datos.get("Customer_ID", pd.Series(index=datos.index, dtype=str))
                               .rename("Cliente"), res], axis=1)
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicciones que coinciden",
                      f"{tabla['Coinciden'].sum()} de {len(tabla)}",
                      f"{tabla['Coinciden'].mean():.0%}", delta_color="off")
            if "Credit_Score" in datos:
                tabla.insert(1, "Real", datos["Credit_Score"])
                # cada columna de acierto va justo después de la predicción de su modelo
                tabla.insert(tabla.columns.get_loc("Prediccion_RL") + 1, "Acierto_RL",
                             tabla["Real"] == tabla["Prediccion_RL"])
                tabla.insert(tabla.columns.get_loc("Prediccion_Red") + 1, "Acierto_Red",
                             tabla["Real"] == tabla["Prediccion_Red"])
                for col_m, nombre, clave in [(c2, utils.NOMBRE_RL, "Acierto_RL"),
                                             (c3, utils.NOMBRE_RED, "Acierto_Red")]:
                    col_m.metric(f"Aciertos · {nombre}", f"{tabla[clave].sum()} de {len(tabla)}",
                                 f"{tabla[clave].mean():.0%}", delta_color="off")
            st.dataframe(
                tabla, hide_index=True, width="stretch",
                column_config={
                    "Prediccion_RL": "Regresión Logística",
                    "Prediccion_Red": "Red Neuronal",
                    "Acierto_RL": "Acierto RL",
                    "Acierto_Red": "Acierto Red",
                    # barras de probabilidad: la de la clase predicha y la de cada clase, por modelo
                    **{columna: st.column_config.ProgressColumn(
                        titulo, format="percent", min_value=0, max_value=1)
                       for columna, titulo in COLUMNAS_PROBABILIDAD.items()},
                },
            )
            st.download_button("⬇️ Descargar resultados", tabla.to_csv(index=False),
                               "predicciones.csv", "text/csv")
