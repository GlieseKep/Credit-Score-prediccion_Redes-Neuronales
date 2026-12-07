"""App web para predecir el Credit Score de un cliente con dos modelos:
Regresión Logística (modelo tradicional del RDA1) y Red Neuronal (Keras, Proyecto 3).

Ejecutar con:  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

import utils

st.set_page_config(page_title="Predicción de Credit Score", page_icon="💳", layout="wide")

# Secciones del formulario: (título, filas). Cada fila es una lista de (variable, ancho) sobre
# una cuadrícula de 4 columnas: los campos cortos ocupan 1 y los de texto largo, 2.
# None = espacio vacío.
SECCIONES = [
    ("👤 Perfil e ingresos", [
        [("Age", 1), ("Occupation", 1), ("Annual_Income", 1), ("Monthly_Inhand_Salary", 1)],
        [("Monthly_Balance", 1), ("Amount_invested_monthly", 1), (None, 2)],
    ]),
    ("🏦 Cuentas y créditos", [
        [("Num_Bank_Accounts", 1), ("Num_Credit_Card", 1), ("Num_of_Loan", 1),
         ("Num_Credit_Inquiries", 1)],
        [("Interest_Rate", 1), ("Credit_History_Age", 1), ("Credit_Mix", 1),
         ("Payment_of_Min_Amount", 1)],
    ]),
    ("🧾 Comportamiento de pago", [
        [("Delay_from_due_date", 1), ("Num_of_Delayed_Payment", 1), ("Changed_Credit_Limit", 1),
         ("Credit_Utilization_Ratio", 1)],
        [("Outstanding_Debt", 1), ("Total_EMI_per_month", 1), ("Payment_Behaviour", 2)],
    ]),
]
PRESTAMOS = [f"Last_Loan_{i}" for i in range(1, 10)]

# Columnas de probabilidad de la tabla del CSV: nombre interno -> título visible
COLUMNAS_PROBABILIDAD_CLASE = {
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
    ayuda = utils.AYUDAS.get(col)                    # descripción completa (icono ⓘ)
    if col in utils.NUMERICAS:
        etiqueta, _, _, _, entero = utils.NUMERICAS[col]
        minimo, maximo = utils.LIMITES_FORMULARIO[col]
        if entero:
            return st.number_input(etiqueta, min_value=minimo, max_value=maximo, step=1,
                                   key=col, help=ayuda)
        return st.number_input(etiqueta,
                               min_value=None if minimo is None else float(minimo),
                               max_value=None if maximo is None else float(maximo),
                               step=1.0, format="%.2f", key=col, help=ayuda)
    etiqueta, opciones = utils.CATEGORICAS[col]
    return st.selectbox(etiqueta, opciones, key=col, help=ayuda)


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


def grafico_matriz(matriz, clases):
    """Matriz de confusión como mapa de calor: filas = clase real, columnas = clase predicha.

    El color indica qué porcentaje de cada clase real cae en cada predicción (la diagonal son
    los aciertos), y el número es la cantidad de registros.
    """
    filas = []
    for i, real in enumerate(clases):
        total = sum(matriz[i])
        for j, pred in enumerate(clases):
            filas.append({"Real": real, "Predicha": pred, "Registros": matriz[i][j],
                          "Porcentaje": matriz[i][j] / total})
    datos = pd.DataFrame(filas)
    base = alt.Chart(datos).encode(
        x=alt.X("Predicha:N", sort=clases, title="Clase predicha",
                axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Real:N", sort=clases, title="Clase real"),
    )
    celdas = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Porcentaje:Q", scale=alt.Scale(scheme="purples", domain=[0, 1]),
                        legend=None),
        tooltip=["Real", "Predicha", alt.Tooltip("Registros:Q", format=","),
                 alt.Tooltip("Porcentaje:Q", format=".1%", title="% de la clase real")],
    )
    textos = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text=alt.Text("Registros:Q", format=","),
        # texto blanco sobre celdas oscuras y oscuro sobre las claras
        color=alt.condition(alt.datum.Porcentaje > 0.5, alt.value("white"), alt.value("#333")),
    )
    return (celdas + textos).properties(height=260)


def tabla_metricas(metricas):
    """Tabla de métricas de prueba de ambos modelos, leída de metricas.json."""
    filas = {nombre: {"Accuracy": m["accuracy"], "Precision": m["precision"],
                      "Recall": m["recall"], "F1": m["f1"]}
             for nombre, m in metricas["modelos"].items()}
    return pd.DataFrame(filas).T


def grafico_conteo_clases(resumen, origenes):
    """Barras agrupadas: cuántos clientes hay en cada clase según el valor real y cada modelo."""
    colores = {"Real": "#adb5bd", utils.NOMBRE_RL: "#8e6cc9", utils.NOMBRE_RED: "#f08cb4"}
    return (
        alt.Chart(resumen)
        .mark_bar()
        .encode(
            x=alt.X("Clase:N", sort=utils.CLASES, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Origen:N", sort=origenes),
            y=alt.Y("Clientes:Q", title="Clientes", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Origen:N", sort=origenes,
                            scale=alt.Scale(domain=origenes, range=[colores[o] for o in origenes]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Origen", "Clase", "Clientes"],
        )
        .properties(height=220)
    )


def tabla_legible(tabla, hay_real):
    """Tabla corta para leer resultados: clase con color, ✅/❌ y la probabilidad de cada modelo."""
    vista = pd.DataFrame({"Cliente": tabla["Cliente"]})
    if hay_real:
        vista["Real"] = tabla["Real"]
    for sufijo, nombre in (("RL", utils.NOMBRE_RL), ("Red", utils.NOMBRE_RED)):
        vista[nombre] = tabla[f"Prediccion_{sufijo}"]
        if hay_real:
            vista[f"¿Acierta {sufijo}?"] = tabla[f"Acierto_{sufijo}"].map({True: "✅", False: "❌"})
        vista[f"Prob. {sufijo}"] = tabla[f"Probabilidad_{sufijo}"]
    vista["¿Coinciden?"] = tabla["Coinciden"].map({True: "✅ Sí", False: "⚠️ No"})

    def color_clase(valor):
        color = utils.COLORES.get(valor)
        return f"background-color:{color}26;color:{color};font-weight:600" if color else ""

    columnas_clase = [c for c in ("Real", utils.NOMBRE_RL, utils.NOMBRE_RED) if c in vista]
    return vista.style.map(color_clase, subset=columnas_clase)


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
            for titulo, filas in SECCIONES:
                st.markdown(f"##### {titulo}")
                for fila in filas:
                    # una columna por campo, con su ancho relativo (None = espacio vacío)
                    columnas = st.columns([ancho for _, ancho in fila], gap="small")
                    for columna, (col, _) in zip(columnas, fila):
                        if col:
                            with columna:
                                campo(col)
            with st.expander("📋 Historial de préstamos (1 = más reciente, 9 = más antiguo)"):
                columnas = st.columns(3, gap="small")
                for i, col in enumerate(PRESTAMOS):
                    with columnas[i % 3]:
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
        # st.table (HTML simple) en vez de st.dataframe: siempre se dibuja, también en pestañas
        st.table(tabla_metricas(metricas).style.format("{:.3f}"))
        st.caption("Precision, recall y F1 con promedio macro. Leídas de `metricas.json`.")

# ---------------------------------------------------------------- pestaña 2: métricas
with tab_metricas:
    st.write(
        f"{metricas['descripcion']} Valores leídos de `metricas.json`, exportado desde el "
        f"notebook ({metricas['n_test']:,} registros de prueba; 0 a 1, 1 = lo deseado)."
    )
    tabla = tabla_metricas(metricas)
    st.table(tabla.style.format("{:.3f}").highlight_max(axis=0, color="#2f9e4433"))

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
            color=alt.Color("Modelo:N", scale=alt.Scale(domain=[utils.NOMBRE_RL, utils.NOMBRE_RED],
                                                          range=["#8e6cc9", "#f08cb4"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Modelo", "Métrica", alt.Tooltip("Valor:Q", format=".3f")],
        )
        .properties(height=320)
    )
    st.altair_chart(grafico, width="stretch")

    st.subheader("Matrices de confusión")
    st.caption("Filas = clase real, columnas = clase predicha. El número es la cantidad de "
               "registros y el color, qué porcentaje de cada clase real cae en esa predicción "
               "(la diagonal son los aciertos).")
    columnas = st.columns(len(metricas["modelos"]))
    for col, (nombre, m) in zip(columnas, metricas["modelos"].items()):
        with col:
            st.markdown(f"**{nombre}**")
            st.altair_chart(grafico_matriz(m["matriz_confusion"], metricas["clases"]),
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
            hay_real = "Real" in tabla

            # Resumen: cuántos clientes quedan en cada clase según cada modelo (y según el valor real)
            st.markdown("##### Clientes por clase")
            conteos = {utils.NOMBRE_RL: tabla["Prediccion_RL"], utils.NOMBRE_RED: tabla["Prediccion_Red"]}
            if hay_real:
                conteos = {"Real": tabla["Real"], **conteos}
            resumen = pd.concat(
                [s.value_counts().reindex(utils.CLASES, fill_value=0).rename_axis("Clase")
                 .reset_index(name="Clientes").assign(Origen=origen)
                 for origen, s in conteos.items()])
            st.altair_chart(grafico_conteo_clases(resumen, list(conteos)), width="stretch")

            # Filtro para ir directo a los casos interesantes
            opciones = ["Todos los clientes", "Solo donde los modelos no coinciden"]
            if hay_real:
                opciones += [f"Solo errores de la {utils.NOMBRE_RED}",
                             f"Solo errores de la {utils.NOMBRE_RL}"]
            filtro = st.radio("Mostrar", opciones, horizontal=True)
            vista = tabla
            if filtro == opciones[1]:
                vista = tabla[~tabla["Coinciden"]]
            elif hay_real and filtro == opciones[2]:
                vista = tabla[~tabla["Acierto_Red"]]
            elif hay_real and filtro == opciones[3]:
                vista = tabla[~tabla["Acierto_RL"]]
            st.caption(f"{len(vista)} de {len(tabla)} clientes")

            st.dataframe(tabla_legible(vista, hay_real), hide_index=True, width="stretch",
                         column_config={
                             c: st.column_config.ProgressColumn(c, format="percent",
                                                                min_value=0, max_value=1)
                             for c in ("Prob. RL", "Prob. Red")})

            with st.expander("Ver la probabilidad de cada clase"):
                st.dataframe(
                    vista[["Cliente", *COLUMNAS_PROBABILIDAD_CLASE]], hide_index=True, width="stretch",
                    column_config={columna: st.column_config.ProgressColumn(
                        titulo, format="percent", min_value=0, max_value=1)
                        for columna, titulo in COLUMNAS_PROBABILIDAD_CLASE.items()})

            st.download_button("⬇️ Descargar resultados", tabla.to_csv(index=False),
                               "predicciones.csv", "text/csv")
