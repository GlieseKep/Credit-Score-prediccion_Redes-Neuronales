"""Carga de los modelos, definición de las variables del formulario y predicción."""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # oculta mensajes informativos de TensorFlow

import joblib
import numpy as np
import pandas as pd
import streamlit as st

CARPETA = Path(__file__).resolve().parent
# Archivos exportados desde el notebook del Proyecto 3
RUTA_MODELO = CARPETA / "credit_score_logistic_pipeline.pkl"   # Regresión Logística (Pipeline)
RUTA_RED = CARPETA / "modelo_red.keras"                        # red neuronal de Keras
RUTA_PREPROCESADOR_RED = CARPETA / "preprocesador_red.pkl"     # escalado + one-hot de la red
RUTA_LABEL_ENCODER = CARPETA / "label_encoder.pkl"             # 0, 1, 2 -> nombre de la clase
RUTA_METRICAS = CARPETA / "metricas.json"                      # métricas de prueba de ambos modelos
ARCHIVOS_MODELOS = [RUTA_MODELO, RUTA_RED, RUTA_PREPROCESADOR_RED, RUTA_LABEL_ENCODER, RUTA_METRICAS]

NOMBRE_RL = "Regresión Logística"
NOMBRE_RED = "Red Neuronal"

RUTA_DATOS = CARPETA / "Credit_score_cleaned_data.csv"
RUTA_EJEMPLOS = CARPETA / "ejemplo_registros.csv"  # respaldo si no está el dataset completo

CLASES = ["Good", "Standard", "Poor"]  # orden de mejor a peor, para mostrar
COLORES = {"Good": "#2f9e44", "Standard": "#e8a317", "Poor": "#e03131"}
ETIQUETAS_CLASE = {"Good": "Bueno", "Standard": "Estándar", "Poor": "Pobre"}

# Variables numéricas: (etiqueta, mínimo, máximo, valor por defecto = mediana del CSV, es_entero)
NUMERICAS = {
    "Age": ("Edad (años)", 14, 56, 33, True),
    "Annual_Income": ("Ingreso anual", 7000.0, 180000.0, 37000.0, False),
    "Monthly_Inhand_Salary": ("Salario mensual neto", 300.0, 15300.0, 3096.38, False),
    "Num_Bank_Accounts": ("Cuentas bancarias", 0, 11, 5, True),
    "Num_Credit_Card": ("Tarjetas de crédito", 0, 11, 5, True),
    "Interest_Rate": ("Tasa de interés (%)", 1.0, 34.0, 13.0, False),
    "Num_of_Loan": ("Préstamos", 0, 9, 3, True),
    "Delay_from_due_date": ("Días de retraso", -5, 67, 18, True),
    "Num_of_Delayed_Payment": ("Pagos atrasados", 0, 28, 14, True),
    "Changed_Credit_Limit": ("Cambio de límite (%)", -6.49, 36.97, 9.4, False),
    "Num_Credit_Inquiries": ("Consultas de crédito", 0, 17, 5, True),
    "Outstanding_Debt": ("Deuda pendiente", 0.0, 5000.0, 1166.16, False),
    "Credit_Utilization_Ratio": ("Uso de crédito (%)", 20.0, 50.1, 32.31, False),
    "Credit_History_Age": ("Historial (meses)", 1, 404, 219, True),
    "Total_EMI_per_month": ("Cuota mensual (EMI)", -1.0, 360.0, 61.54, False),
    "Amount_invested_monthly": ("Inversión mensual", 0.0, 1980.0, 129.36, False),
    "Monthly_Balance": ("Saldo mensual", 0.0, 1605.0, 337.27, False),
}

# Límites del formulario (mínimo, máximo). Son límites lógicos, más amplios que el rango del
# dataset: None = sin límite. Si un valor sale del rango de entrenamiento (NUMERICAS) la app
# lo avisa, porque los modelos no vieron casos así y la predicción es menos fiable.
LIMITES_FORMULARIO = {
    "Age": (0, 120),
    "Annual_Income": (0.0, None),
    "Monthly_Inhand_Salary": (0.0, None),
    "Num_Bank_Accounts": (0, None),
    "Num_Credit_Card": (0, None),
    "Interest_Rate": (0.0, 100.0),
    "Num_of_Loan": (0, 9),                       # el historial solo tiene 9 casillas de préstamo
    "Delay_from_due_date": (None, None),         # negativo = pagó antes del vencimiento
    "Num_of_Delayed_Payment": (0, None),
    "Changed_Credit_Limit": (None, None),        # puede subir o bajar
    "Num_Credit_Inquiries": (0, None),
    "Outstanding_Debt": (0.0, None),
    "Credit_Utilization_Ratio": (0.0, 100.0),
    "Credit_History_Age": (0, None),
    "Total_EMI_per_month": (None, None),
    "Amount_invested_monthly": (0.0, None),
    "Monthly_Balance": (None, None),
}

TIPOS_PRESTAMO = [
    "No Loan", "Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan",
    "Home Equity Loan", "Mortgage Loan", "Not Specified", "Payday Loan",
    "Personal Loan", "Student Loan",
]

# Variables categóricas: (etiqueta, opciones). La primera opción es el valor por defecto.
CATEGORICAS = {
    "Occupation": ("Ocupación", [
        "Accountant", "Architect", "Developer", "Doctor", "Engineer", "Entrepreneur",
        "Journalist", "Lawyer", "Manager", "Mechanic", "Media_Manager", "Musician",
        "Scientist", "Teacher", "Writer",
    ]),
    "Credit_Mix": ("Mezcla de crédito", ["Standard", "Good", "Bad"]),
    "Payment_of_Min_Amount": ("¿Paga mínimo?", ["Yes", "No"]),
    "Payment_Behaviour": ("Comportamiento de pago", [
        "Low_spent_Small_value_payments", "Low_spent_Medium_value_payments",
        "Low_spent_Large_value_payments", "High_spent_Small_value_payments",
        "High_spent_Medium_value_payments", "High_spent_Large_value_payments",
    ]),
}
# Last_Loan_1 es el préstamo más reciente y Last_Loan_9 el más antiguo.
for _i in range(1, 10):
    CATEGORICAS[f"Last_Loan_{_i}"] = (f"Préstamo {_i}", TIPOS_PRESTAMO)

# Descripción completa de cada variable (se muestra en el icono ⓘ de cada campo)
AYUDAS = {
    "Age": "Edad del cliente en años.",
    "Occupation": "Profesión u ocupación del cliente.",
    "Annual_Income": "Ingreso anual del cliente.",
    "Monthly_Inhand_Salary": "Salario mensual neto (lo que recibe en mano).",
    "Monthly_Balance": "Saldo mensual que le queda al cliente.",
    "Amount_invested_monthly": "Monto que invierte cada mes.",
    "Num_Bank_Accounts": "Número de cuentas bancarias.",
    "Num_Credit_Card": "Número de tarjetas de crédito.",
    "Num_of_Loan": "Número de préstamos (debe coincidir con el historial de préstamos).",
    "Num_Credit_Inquiries": "Número de consultas de crédito realizadas.",
    "Interest_Rate": "Tasa de interés de la tarjeta de crédito (%).",
    "Credit_History_Age": "Antigüedad del historial crediticio, en meses.",
    "Credit_Mix": "Mezcla de crédito: calidad de la combinación de créditos del cliente.",
    "Delay_from_due_date": "Días de retraso promedio respecto a la fecha de pago (negativo = pagó antes).",
    "Num_of_Delayed_Payment": "Número de pagos atrasados.",
    "Changed_Credit_Limit": "Cambio porcentual del límite de la tarjeta de crédito.",
    "Credit_Utilization_Ratio": "Porcentaje del crédito disponible que está usando.",
    "Outstanding_Debt": "Deuda pendiente por pagar.",
    "Total_EMI_per_month": "Cuota mensual total de sus préstamos (EMI).",
    "Payment_of_Min_Amount": "¿El cliente paga solo el monto mínimo?",
    "Payment_Behaviour": "Comportamiento de pago: nivel de gasto y tamaño de los pagos.",
}


@st.cache_resource
def cargar_modelos():
    """Carga los dos modelos y sus preprocesamientos una sola vez por sesión del servidor.

    - Regresión Logística: el Pipeline ya incluye su preprocesamiento.
    - Red neuronal: modelo de Keras + ColumnTransformer + LabelEncoder (por separado).
    """
    faltantes = [ruta.name for ruta in ARCHIVOS_MODELOS if not ruta.exists()]
    if faltantes:
        raise FileNotFoundError(", ".join(faltantes))

    import keras  # se importa aquí porque TensorFlow tarda unos segundos en cargar

    return {
        "rl": joblib.load(RUTA_MODELO),
        "red": keras.models.load_model(RUTA_RED),
        "preprocesador_red": joblib.load(RUTA_PREPROCESADOR_RED),
        "label_encoder": joblib.load(RUTA_LABEL_ENCODER),
    }


@st.cache_data
def cargar_metricas():
    """Lee las métricas de prueba exportadas por el notebook (no se escriben a mano)."""
    with open(RUTA_METRICAS, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_datos():
    """Lee el dataset una sola vez (se usa para los ejemplos).

    Si no está el CSV completo usa `ejemplo_registros.csv`; si tampoco existe devuelve None.
    """
    for ruta in (RUTA_DATOS, RUTA_EJEMPLOS):
        if ruta.exists():
            return pd.read_csv(ruta)
    return None


def valores_por_defecto():
    """Diccionario con un valor inicial para cada variable del formulario."""
    valores = {col: d[3] for col, d in NUMERICAS.items()}
    valores.update({col: d[1][0] for col, d in CATEGORICAS.items()})
    return valores


def generar_aleatorio(rng=None):
    """Genera un cliente aleatorio (no sale del dataset).

    Cada variable numérica se sortea dentro del rango visto en el entrenamiento y cada
    categórica entre sus opciones. Se respetan dos reglas que siempre se cumplen en el dataset,
    para no crear clientes imposibles:
      - Last_Loan_1 ... Last_Loan_k tienen un préstamo y el resto "No Loan", con k = Num_of_Loan.
      - El salario mensual neto es aproximadamente el ingreso anual / 12 (entre 85 % y 100 %).
    """
    rng = rng or np.random.default_rng()
    valores = {}
    for col, (_, minimo, maximo, _, entero) in NUMERICAS.items():
        if entero:
            valores[col] = int(rng.integers(minimo, maximo + 1))
        else:
            valores[col] = round(float(rng.uniform(minimo, maximo)), 2)

    # Salario mensual coherente con el ingreso anual
    valores["Monthly_Inhand_Salary"] = round(valores["Annual_Income"] / 12 * rng.uniform(0.85, 1.0), 2)

    for col, (_, opciones) in CATEGORICAS.items():
        if not col.startswith("Last_Loan_"):
            valores[col] = str(rng.choice(opciones))

    # Historial de préstamos coherente con el número de préstamos
    tipos = [t for t in TIPOS_PRESTAMO if t != "No Loan"]
    for i in range(1, 10):
        valores[f"Last_Loan_{i}"] = str(rng.choice(tipos)) if i <= valores["Num_of_Loan"] else "No Loan"
    return valores


def formato_numero(valor):
    """Número legible, sin notación científica: 100000000 -> '100,000,000'; 12.5 -> '12.5'."""
    return f"{valor:,.2f}".rstrip("0").rstrip(".")


def fuera_de_rango(entradas):
    """Lista de avisos para los valores de un registro fuera del rango de entrenamiento."""
    avisos = []
    for col, (etiqueta, minimo, maximo, _, _) in NUMERICAS.items():
        valor = entradas[col]
        if valor < minimo or valor > maximo:
            avisos.append(f"{etiqueta}: {formato_numero(valor)} (rango de entrenamiento: "
                          f"{formato_numero(minimo)} a {formato_numero(maximo)})")
    return avisos


def validar(df):
    """Revisa un DataFrame de entrada.

    Devuelve (errores, avisos). Los errores impiden predecir (columnas faltantes o
    texto en columnas numéricas); los avisos indican valores fuera del rango visto en
    el entrenamiento o categorías desconocidas (el modelo predice igual, pero con menos
    fiabilidad).
    """
    errores, avisos = [], []
    faltantes = [c for c in [*NUMERICAS, *CATEGORICAS] if c not in df.columns]
    if faltantes:
        return [f"Faltan columnas: {', '.join(faltantes)}"], []

    for col, (etiqueta, minimo, maximo, _, _) in NUMERICAS.items():
        valores = pd.to_numeric(df[col], errors="coerce")
        malos = valores.isna().sum()
        if malos:
            errores.append(f"`{col}` tiene {malos} valor(es) vacío(s) o no numérico(s).")
            continue
        fuera = ((valores < minimo) | (valores > maximo)).sum()
        if fuera:
            avisos.append(f"`{col}`: {fuera} fila(s) fuera del rango [{minimo}, {maximo}].")

    for col, (_, opciones) in CATEGORICAS.items():
        desconocidos = sorted(set(df[col].astype(str)) - set(opciones))
        if desconocidos:
            avisos.append(f"`{col}`: valores desconocidos {desconocidos} (se ignoran).")
    return errores, avisos


def predecir(modelos, entradas):
    """Predice uno o varios registros con los DOS modelos a la vez.

    `entradas` es un dict (un registro) o un DataFrame. Cada modelo usa el mismo
    preprocesamiento de su entrenamiento, cargado desde los archivos exportados.
    Devuelve un DataFrame con:
      - Prediccion_RL y Probabilidad_RL: clase de la Regresión Logística y su probabilidad
      - Prediccion_Red y Probabilidad_Red: clase de la red y su probabilidad
      - Coinciden: True si ambos modelos predicen la misma clase
      - RL_Good / RL_Standard / RL_Poor: las 3 probabilidades de la Regresión Logística
      - Red_Good / Red_Standard / Red_Poor: las 3 probabilidades de la red (softmax)
    """
    rl = modelos["rl"]
    df = pd.DataFrame([entradas]) if isinstance(entradas, dict) else entradas
    faltantes = [c for c in rl.feature_names_in_ if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas: {', '.join(faltantes)}")
    X = df[list(rl.feature_names_in_)]  # mismas 30 columnas y en el mismo orden del entrenamiento

    # Regresión Logística: el Pipeline escala, codifica y predice (predict_proba da las 3 probabilidades)
    probs_rl = pd.DataFrame(rl.predict_proba(X), columns=rl.classes_, index=df.index)
    pred_rl = probs_rl.idxmax(axis=1)                         # clase con mayor probabilidad

    # Red neuronal: preprocesador -> predict() (3 probabilidades) -> argmax -> nombre de la clase
    X_red = modelos["preprocesador_red"].transform(X).astype("float32")
    probs_red = pd.DataFrame(modelos["red"].predict(X_red, verbose=0),
                             columns=modelos["label_encoder"].classes_, index=df.index)
    indices = np.argmax(probs_red.to_numpy(), axis=1)         # clase con mayor probabilidad
    pred_red = modelos["label_encoder"].inverse_transform(indices)

    resultado = pd.DataFrame({
        "Prediccion_RL": pred_rl,
        "Probabilidad_RL": probs_rl.max(axis=1),
        "Prediccion_Red": pred_red,
        "Probabilidad_Red": probs_red.max(axis=1),
    }, index=df.index)
    resultado["Coinciden"] = resultado["Prediccion_RL"] == resultado["Prediccion_Red"]
    for clase in CLASES:                                      # Good, Standard, Poor
        resultado[f"RL_{clase}"] = probs_rl[clase]
    for clase in CLASES:
        resultado[f"Red_{clase}"] = probs_red[clase]
    return resultado
