# App web: Predicción de Credit Score

Aplicación web local hecha con **Streamlit** que usa el modelo final del proyecto
(`credit_score_logistic_pipeline.pkl`) para predecir el *Credit Score* de un cliente
(**Good**, **Standard** o **Poor**). Muestra la clase predicha y la probabilidad de cada clase.

## Requisitos

- **Python 3.11** (probado con 3.11.9 en Windows 11).
- Conexión a internet solo para instalar las dependencias la primera vez.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `app.py` | Interfaz web (formulario, carga de CSV y resultados) |
| `utils.py` | Carga del modelo, variables del formulario, validación y predicción |
| `credit_score_logistic_pipeline.pkl` | Modelo entrenado (pipeline de scikit-learn 1.9.1) |
| `requirements.txt` | Dependencias con versiones fijas |
| `ejemplo_registros.csv` | 20 clientes de ejemplo para probar la carga de CSV |
| `Credit_score_cleaned_data.csv` | Dataset completo (opcional; se usa para el botón de cliente aleatorio) |
| `.streamlit/config.toml` | Color del tema |

## Instalación y ejecución

Abre una terminal **dentro de la carpeta del proyecto** y ejecuta:

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Si PowerShell bloquea la activación del entorno, ejecuta antes
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, o usa directamente
`.venv\Scripts\streamlit run app.py`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

La app se abre en el navegador en **http://localhost:8501**. Para detenerla, pulsa
`Ctrl + C` en la terminal.

> Importante: hay que instalar **scikit-learn 1.9.1**, que es la versión con la que se
> entrenó el modelo. `requirements.txt` ya la fija.

## Cómo usarla

**Pestaña "Formulario"**
1. Completa los datos del cliente o pulsa **🎲 Rellenar con un cliente aleatorio del dataset**.
2. Pulsa **🔮 Predecir**.
3. A la derecha aparece la clase predicha, la confianza y un gráfico con la probabilidad
   de cada clase. Si usaste un cliente aleatorio y no cambiaste nada, también se muestra
   su valor real en el dataset.

**Pestaña "Cargar registros (CSV)"**
1. Sube un CSV con las mismas columnas del dataset (por ejemplo `ejemplo_registros.csv`)
   o pulsa **Usar 20 registros de ejemplo del dataset**.
2. Se predice cada fila. Si el archivo trae la columna `Credit_Score`, se muestra el valor
   real y el número de aciertos.
3. Con **⬇️ Descargar resultados** obtienes las predicciones en CSV.

## Variables de entrada

El modelo usa 30 variables:

- **17 numéricas:** Age, Annual_Income, Monthly_Inhand_Salary, Num_Bank_Accounts,
  Num_Credit_Card, Interest_Rate, Num_of_Loan, Delay_from_due_date,
  Num_of_Delayed_Payment, Changed_Credit_Limit, Num_Credit_Inquiries, Outstanding_Debt,
  Credit_Utilization_Ratio, Credit_History_Age (en meses), Total_EMI_per_month,
  Amount_invested_monthly, Monthly_Balance.
- **13 categóricas:** Occupation, Credit_Mix, Payment_of_Min_Amount, Payment_Behaviour y
  Last_Loan_1 … Last_Loan_9 (1 = préstamo más reciente, 9 = más antiguo).

## Arquitectura

```
Navegador ──► app.py (Streamlit) ──► utils.predecir() ──► pipeline .pkl
                                                          ├─ StandardScaler (numéricas)
                                                          ├─ OneHotEncoder (categóricas)
                                                          └─ LogisticRegression
           ◄── clase + probabilidades ◄───────────────────┘
```

El modelo se carga una sola vez al iniciar (`st.cache_resource`) y cada predicción tarda
milisegundos.

## Limitaciones

- Es un modelo lineal y no capta relaciones complejas entre variables.
- Se entrenó con un dataset público de Kaggle; puede no representar a otra población.
- Con valores fuera de los rangos del entrenamiento la predicción es menos fiable (la app
  avisa cuando pasa en un CSV).
- Es un proyecto académico: no debe usarse para decisiones de crédito reales.

## Problemas comunes

| Mensaje | Solución |
|---|---|
| `No se encontró el modelo ...` | Coloca `credit_score_logistic_pipeline.pkl` junto a `app.py` |
| `No se pudo cargar el modelo ...` | Reinstala las dependencias con `pip install -r requirements.txt` |
| `streamlit: command not found` | Activa el entorno virtual o usa `.venv\Scripts\streamlit` |
| El botón de cliente aleatorio usa pocos datos | Falta `Credit_score_cleaned_data.csv`; se usan los 20 de `ejemplo_registros.csv` |
