# Plan: App web para el modelo de Credit Score

## 1. Objetivo

Construir una aplicación web local en Python que cargue el modelo entrenado
(`credit_score_logistic_pipeline.pkl`), permita ingresar los datos de un cliente y
muestre en tiempo real la **clase predicha** de `Credit_Score` (`Good`, `Standard`, `Poor`)
junto con la **probabilidad de cada clase**.

Requisitos mínimos del proyecto (según el Word):
- Interfaz para ingresar las variables de entrada (formulario o carga de un registro).
- Botón que ejecute la predicción.
- Resultado claro: clase predicha y probabilidad/confianza.
- Corre en local. Se entrega con el modelo exportado, `requirements.txt` e instrucciones.

## 2. Lo que ya tenemos (carpeta `IA/`)

| Archivo | Contenido |
|---|---|
| `credit_score_logistic_pipeline.pkl` | Pipeline de scikit-learn **1.9.1** guardado con joblib: `ColumnTransformer` (StandardScaler + OneHotEncoder con `handle_unknown='ignore'`) + regresión logística |
| `Credit_score_cleaned_data.csv` | 100 000 registros, 12 500 clientes, 32 columnas, sin valores vacíos |
| `Proyecto 1 - ... App Web.docx` | Enunciado y rúbrica |

### Variables que espera el modelo (30)

El pipeline recibe un DataFrame con estos nombres de columna exactos.
`Customer_ID` no se usa y `Credit_Score` es la variable objetivo.

**Numéricas (17)**: rango observado en el CSV, útil para los límites del formulario

| Variable | Mín | Máx | Nota |
|---|---|---|---|
| Age | 14 | 56 | entero |
| Annual_Income | 7 006 | 179 987 | |
| Monthly_Inhand_Salary | 304 | 15 205 | |
| Num_Bank_Accounts | 0 | 11 | entero |
| Num_Credit_Card | 0 | 11 | entero |
| Interest_Rate | 1 | 34 | % |
| Num_of_Loan | 0 | 9 | entero |
| Delay_from_due_date | -5 | 67 | días |
| Num_of_Delayed_Payment | 0 | 28 | entero |
| Changed_Credit_Limit | -6.49 | 36.97 | |
| Num_Credit_Inquiries | 0 | 17 | entero |
| Outstanding_Debt | 0.23 | 4 998 | |
| Credit_Utilization_Ratio | 20 | 50 | % |
| Credit_History_Age | 1 | 404 | meses (confirmado) |
| Total_EMI_per_month | -1 | 357 | |
| Amount_invested_monthly | 0 | 1 977 | |
| Monthly_Balance | 0.01 | 1 602 | |

**Categóricas (13)**: listas desplegables con los valores del CSV

| Variable | Valores |
|---|---|
| Occupation | 15 profesiones (Accountant, Architect, Developer, Doctor, Engineer, Entrepreneur, Journalist, Lawyer, Manager, Mechanic, Media_Manager, Musician, Scientist, Teacher, Writer) |
| Credit_Mix | Good, Standard, Bad |
| Payment_of_Min_Amount | Yes, No |
| Payment_Behaviour | 6 combinaciones (`Low_spent_Small_value_payments`, `High_spent_Large_value_payments`, …) |
| Last_Loan_1 … Last_Loan_9 | 1 = préstamo más reciente, 9 = más antiguo (confirmado). Valores: No Loan, Auto Loan, Credit-Builder Loan, Debt Consolidation Loan, Home Equity Loan, Mortgage Loan, Not Specified, Payday Loan, Personal Loan, Student Loan |

**Distribución de la clase objetivo**: Standard 53 %, Poor 29 %, Good 18 %.
Hay desbalance, así que conviene mostrar las tres probabilidades y no solo la ganadora.

## 3. Decisión de framework

**Recomendado: Streamlit**
- Está pensado para demos de ML: formularios, botón y gráficos con muy poco código.
- Un solo archivo `app.py` y se ejecuta con `streamlit run app.py`.
- Es fácil de explicar en la sustentación.

Alternativa: **Flask**, que ya está instalado en este equipo. Requiere escribir HTML/CSS
a mano y da más trabajo sin sumar puntos en la rúbrica.

## 4. Estructura de carpetas propuesta

```
IA/
├── Plan.md
├── Credit_score_cleaned_data.csv
├── credit_score_logistic_pipeline.pkl   ← modelo (no se modifica)
├── app.py                               ← aplicación Streamlit
├── utils.py                             ← carga del modelo, opciones del formulario, predicción
├── requirements.txt                     ← versiones fijadas (sklearn==1.9.1)
└── README.md                            ← instrucciones de instalación y ejecución
```

## 5. Fases de construcción

Iremos fase por fase y revisaremos cada una antes de pasar a la siguiente.

### Fase 0: Entorno
- [x] Crear un entorno virtual `IA/.venv` con Python 3.11.
- [x] Instalar `scikit-learn==1.9.1`, `pandas`, `numpy`, `joblib` y `streamlit`.
  Hay que usar la **misma versión de sklearn** con la que se entrenó el modelo, porque
  si no el `.pkl` puede fallar al cargar o dar avisos.
- [x] Generar `requirements.txt`.

### Fase 1: Verificar el modelo
- [x] Cargar el `.pkl` con `joblib.load`. Solo se carga porque viene del propio grupo:
  un pickle ejecuta código al abrirse.
- [x] Confirmar `model.classes_`, `feature_names_in_` y que existe `predict_proba`.
- [x] Predecir con unas filas del CSV y comparar con su `Credit_Score` real
  (control rápido de que todo encaja).

**Resultado de la Fase 1**
- Carga sin errores ni avisos de versión con scikit-learn 1.9.1.
- Pipeline: `preprocesamiento` (StandardScaler en 17 numéricas + OneHotEncoder en 13
  categóricas) → `modelo` = `LogisticRegression(C=1, class_weight='balanced', max_iter=200)`.
- `classes_` = `['Good', 'Poor', 'Standard']` (ese es el orden de `predict_proba`).
- `feature_names_in_`: 30 columnas.
- Sobre las 100 000 filas del CSV: accuracy 0.667 (Good recall 0.83, Poor 0.69,
  Standard 0.60). Es un control de que la app usa bien el modelo, no la métrica oficial:
  esa sale del notebook con el conjunto de test.

### Fase 2: Lógica de predicción (`utils.py`)
- [x] `cargar_modelo()` con caché (`@st.cache_resource`).
- [x] Opciones de las listas y rangos numéricos. Se definen fijos en el código para no
  leer el CSV de 30 MB en cada arranque, o se leen una vez con caché.
- [x] `predecir(dict_entrada)`: arma un DataFrame de 1 fila con las columnas en el orden
  de `feature_names_in_` y devuelve la clase y las probabilidades.

### Fase 3: Interfaz (`app.py`)
- [x] Título y una breve explicación de qué predice el modelo.
- [x] Formulario (`st.form`) agrupado en secciones:
  - Datos personales: edad, ocupación.
  - Ingresos: ingreso anual, salario mensual, saldo mensual, inversión mensual.
  - Cuentas y créditos: cuentas bancarias, tarjetas, tasa de interés, nº préstamos,
    consultas, mezcla de crédito, antigüedad del historial.
  - Comportamiento de pago: retraso, pagos atrasados, cambio de límite, deuda, utilización,
    EMI, pago mínimo, comportamiento de pago.
  - Historial de préstamos: Last_Loan_1 … 9, en una sección plegable con "No Loan" por defecto.
- [x] Botón **"Predecir"**.
- [x] Resultado:
  - Clase predicha destacada, con color por clase: Good verde, Standard ámbar, Poor rojo.
  - Confianza: la probabilidad de la clase ganadora.
  - Gráfico de barras con la probabilidad de las 3 clases.

### Fase 4: Carga de un registro (opcional, suma para la demo)
- [x] Pestaña "Cargar registro": el usuario sube un CSV con las mismas columnas, o elige
  una fila de ejemplo del dataset.
- [x] Predicción por cada fila y, si el archivo trae `Credit_Score`, mostrar el valor real
  al lado para comparar.
- [x] Botón "Rellenar con un ejemplo aleatorio" en el formulario, para hacer la demo rápida.

**Agregado en la Fase 4**
- `ejemplo_registros.csv`: 20 clientes del dataset (6 Good, 7 Standard, 7 Poor) para probar la carga.
- Si el formulario conserva los datos del cliente aleatorio, se muestra su valor real (acierto o no).
- El panel de resultado queda fijo al bajar por el formulario, para verlo al pulsar "Predecir".

### Fase 5: Validaciones y pulido
- [x] Límites mín/máx en los campos numéricos según la tabla del punto 2. En el CSV:
  error si faltan columnas o hay texto en numéricas; aviso si hay valores fuera de rango
  o categorías desconocidas.
- [x] Mensaje de error claro si no se encuentra el `.pkl` o falla la carga. Si falta el
  CSV completo, los botones de ejemplo usan `ejemplo_registros.csv`.
- [x] Nota de limitaciones en la app: modelo lineal, datos de Kaggle, no apto para decisiones reales.
  Primero fue en una barra lateral de la app; a pedido se quitó y ahora está en el informe Word
  (`Informe_App_Web_Credit_Score.docx`). Tema con color principal azul
  (`.streamlit/config.toml`) para que el botón no se confunda con el rojo de "Poor".

### Fase 6: Entrega
- [x] `README.md` con los pasos: crear venv → `pip install -r requirements.txt` →
  `streamlit run app.py` → abrir `http://localhost:8501`.
- [x] Capturas de pantalla del funcionamiento para el informe PDF del grupo (carpeta `capturas/`).
- [x] Probar desde cero en otra carpeta o equipo, siguiendo solo el README. Hecho en una
  carpeta nueva: venv nuevo, `pip install -r requirements.txt` sin conflictos, la app
  arranca y predice.

## 6. Riesgos y pendientes

| Riesgo | Mitigación |
|---|---|
| Versión de sklearn distinta a la del entrenamiento (1.9.1) | Fijarla en `requirements.txt` |
| Nombres de columnas distintos a los del entrenamiento | Construir el DataFrame desde `feature_names_in_` |
| 30 campos es un formulario largo | Agrupar en secciones, poner valores por defecto razonables y el botón de "ejemplo aleatorio" |
| ~~`Last_Loan_*`: orden de los préstamos~~ | Resuelto: 1 = más reciente, 9 = más antiguo |
| ~~Unidades de `Credit_History_Age`~~ | Resuelto: está en meses |
