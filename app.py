"""App web para predecir el Credit Score de un cliente.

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


def campo(col):
    """Dibuja el control adecuado para una variable y devuelve su valor."""
    if col in utils.NUMERICAS:
        etiqueta, minimo, maximo, _, entero = utils.NUMERICAS[col]
        if entero:
            return st.number_input(etiqueta, int(minimo), int(maximo), step=1, key=col)
        return st.number_input(etiqueta, float(minimo), float(maximo), step=1.0,
                               format="%.2f", key=col)
    etiqueta, opciones = utils.CATEGORICAS[col]
    return st.selectbox(etiqueta, opciones, key=col)


def mostrar_resultado(fila):
    """Muestra la clase predicha, la confianza y las probabilidades de cada clase."""
    clase = fila["Prediccion"]
    color = utils.COLORES[clase]
    st.markdown(
        f"""<div style="border-left:8px solid {color};padding:16px 20px;border-radius:8px;
        background:{color}1a;margin-bottom:12px">
        <div style="font-size:0.95rem;opacity:.8">Credit Score predicho</div>
        <div style="font-size:2.2rem;font-weight:700;color:{color}">
        {clase} · {utils.ETIQUETAS_CLASE[clase]}</div>
        <div style="font-size:1.05rem">Confianza: <b>{fila['Confianza']:.1%}</b></div>
        </div>""",
        unsafe_allow_html=True,
    )

    datos = pd.DataFrame({"Clase": utils.CLASES,
                          "Probabilidad": [fila[c] for c in utils.CLASES]})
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
        .properties(height=160)
    )
    etiquetas = grafico.mark_text(align="left", dx=4).encode(
        text=alt.Text("Probabilidad:Q", format=".1%"), color=alt.value("currentColor"))
    st.altair_chart(grafico + etiquetas, width="stretch")


# ---------------------------------------------------------------- página
st.title("💳 Predicción de Credit Score")
st.write(
    "Ingresa los datos financieros de un cliente y el modelo (regresión logística entrenada "
    "con el dataset *Credit Score Classification* de Kaggle) estimará si su puntaje de "
    "crédito es **Good**, **Standard** o **Poor**, junto con la probabilidad de cada clase."
)

try:
    modelo = utils.cargar_modelo()
except FileNotFoundError:
    st.error(f"No se encontró el modelo `{utils.RUTA_MODELO.name}`. Colócalo en la misma "
             "carpeta que `app.py` y recarga la página.")
    st.stop()
except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}\n\nVerifica que las librerías instaladas "
             "coincidan con `requirements.txt` (en especial `scikit-learn==1.9.1`).")
    st.stop()

datos_ejemplo = utils.cargar_datos()
inicializar_estado()

tab_form, tab_lote = st.tabs(["📝 Formulario", "📂 Cargar registros (CSV)"])

# ---------------------------------------------------------------- pestaña 1: formulario
with tab_form:
    col_form, col_res = st.columns([3, 2], gap="large")

    with col_form:
        st.button("🎲 Rellenar con un cliente aleatorio del dataset", on_click=rellenar_ejemplo,
                  disabled=datos_ejemplo is None)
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
            enviado = st.form_submit_button("🔮 Predecir", type="primary", width="stretch")

    if enviado:
        entradas = {col: st.session_state[col] for col in utils.valores_por_defecto()}
        st.session_state["resultado"] = utils.predecir(modelo, entradas).iloc[0]
        # El valor real solo se muestra si el formulario sigue igual al ejemplo cargado
        ejemplo = st.session_state.get("ejemplo")
        st.session_state["real"] = ejemplo["real"] if ejemplo and ejemplo["valores"] == entradas else None

    with col_res, st.container(key="panel_resultado"):
        st.subheader("Resultado")
        if "resultado" in st.session_state:
            mostrar_resultado(st.session_state["resultado"])
            real = st.session_state.get("real")
            if real:
                acierto = real == st.session_state["resultado"]["Prediccion"]
                st.caption(f"Valor real de este cliente en el dataset: **{real}** "
                           f"{'✅ acierto' if acierto else '❌ no coincide'}")
        else:
            st.info("Completa el formulario y pulsa **Predecir** para ver el resultado.")

# ---------------------------------------------------------------- pestaña 2: CSV
with tab_lote:
    st.write(
        "Sube un archivo CSV con las mismas columnas del dataset (una fila por cliente). "
        "Si el archivo incluye la columna `Credit_Score`, se compara con la predicción."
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
            res = utils.predecir(modelo, datos)
            tabla = pd.concat([datos.get("Customer_ID", pd.Series(index=datos.index, dtype=str))
                               .rename("Cliente"), res], axis=1)
            if "Credit_Score" in datos:
                tabla.insert(2, "Real", datos["Credit_Score"])
                tabla.insert(3, "Acierto", tabla["Real"] == tabla["Prediccion"])
                st.metric("Aciertos", f"{tabla['Acierto'].sum()} de {len(tabla)}",
                          f"{tabla['Acierto'].mean():.0%}", delta_color="off")
            st.dataframe(
                tabla, hide_index=True, width="stretch",
                column_config={c: st.column_config.ProgressColumn(c, format="percent",
                                                                  min_value=0, max_value=1)
                               for c in ["Confianza", *utils.CLASES]},
            )
            st.download_button("⬇️ Descargar resultados", tabla.to_csv(index=False),
                               "predicciones.csv", "text/csv")
