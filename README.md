# App web: Predicción de Credit Score con dos modelos

Aplicación web local hecha con **Streamlit** que predice el *Credit Score* de un cliente
(**Good**, **Standard** o **Poor**) con **dos modelos a la vez**:

- **Regresión Logística** (modelo tradicional elegido en el Proyecto 1, RDA1).
- **Red Neuronal** entrenada con Keras (Proyecto 3).

Para un mismo registro muestra lado a lado la clase predicha por cada modelo, si ambos
coinciden, la probabilidad que entrega cada modelo y una tabla con las métricas de
prueba de ambos modelos, leída de `metricas.json`.

## Requisitos

- **Python 3.14** (probado con 3.14.7 en Windows).
- Conexión a internet solo para instalar las dependencias la primera vez (TensorFlow pesa
  varios cientos de MB).

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `Proyecto_RDA3_MolinaSierra.ipynb` | Notebook del Proyecto 3: red neuronal en Keras, comparación con la Regresión Logística y exportación de los modelos |
| `app.py` | Interfaz web (formulario, métricas, carga de CSV y resultados) |
| `utils.py` | Carga de los modelos, variables del formulario, validación y predicción con ambos modelos |
| `credit_score_logistic_pipeline.pkl` | Regresión Logística: Pipeline de scikit-learn (preprocesamiento + modelo) |
| `modelo_red.keras` | Red neuronal de Keras (128 → 64 → 3, ReLU, Dropout 0.3, softmax) |
| `preprocesador_red.pkl` | Preprocesamiento de la red (`StandardScaler` + `OneHotEncoder`) |
| `label_encoder.pkl` | Convierte la salida de la red (0, 1, 2) en el nombre de la clase |
| `metricas.json` | Métricas de prueba de ambos modelos (accuracy, precision, recall, F1 y matriz de confusión) |
| `requirements.txt` | Dependencias con versiones fijas (incluye `tensorflow`, y `matplotlib` e `ipykernel` para el notebook) |
| `ejemplo_registros.csv` | 20 clientes reales del dataset para probar la carga de CSV |
| `nuevos_registros.csv` | 30 clientes **nuevos** (no están en el dataset) con su `Credit_Score`, para probar la carga de CSV con datos no vistos |
| `Credit_score_cleaned_data.csv` | Dataset completo (opcional; se usa para el botón de cliente aleatorio) |
| `.streamlit/config.toml` | Color del tema |

Los archivos de los modelos y `metricas.json` se generan al ejecutar el notebook
`Proyecto_RDA3_MolinaSierra.ipynb` (en esta misma carpeta): lee `Credit_score_cleaned_data.csv`
y guarda los modelos junto a `app.py`. Para regenerarlos, ejecuta todas las celdas en orden
(tarda unos 10 minutos en CPU). `requirements.txt` ya incluye lo necesario para el notebook
(`matplotlib` e `ipykernel`): se puede abrir directamente en VS Code eligiendo el Python del
entorno virtual como kernel. Para usar Jupyter en el navegador, instala además
`pip install jupyter` y ejecuta `jupyter notebook`.

## Instalación y ejecución

Abre una terminal **dentro de la carpeta de la app** y ejecuta:

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

Si PowerShell bloquea la activación del entorno, ejecuta antes
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, o usa directamente
`.venv\Scripts\python -m streamlit run app.py`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

La app se abre en el navegador en **http://localhost:8501**. La primera carga tarda unos
segundos más porque se importa TensorFlow. Para detenerla, pulsa `Ctrl + C` en la terminal.

> Se recomienda `python -m streamlit` en lugar de `streamlit`: así se usa siempre el Python
> del entorno virtual activo (si el entorno se copió o movió de carpeta, el ejecutable
> `streamlit.exe` puede seguir apuntando al entorno anterior).

## Cómo usarla

**Pestaña "Formulario"**
1. Completa los datos del cliente, o usa uno de los dos botones:
   - **🎲 Cliente aleatorio del dataset**: copia un cliente real del dataset (al predecir se
     muestra su valor real).
   - **🎰 Generar cliente aleatorio**: crea un cliente nuevo con valores al azar dentro de los
     rangos del entrenamiento. Respeta que el número de préstamos coincida con el historial y
     que el salario mensual sea coherente con el ingreso anual. No tiene valor real.

   Los campos tienen límites lógicos (edad de 0 a 120, porcentajes de 0 a 100, cantidades sin
   máximo), no los del dataset. Si algún valor queda fuera del rango con el que se entrenaron
   los modelos, la app lo avisa, porque la predicción es menos fiable.
2. Pulsa **🔮 Predecir con ambos modelos**.
3. A la derecha aparecen, lado a lado, la clase predicha por la Regresión Logística y por la
   Red Neuronal, cada una con su probabilidad; un aviso que indica si coinciden, y un gráfico
   de barras por modelo con la probabilidad de cada clase (`predict_proba()` en la Regresión
   Logística y `predict()` en la red). Si usaste un cliente aleatorio y no cambiaste nada, también
   se muestra su valor real y si cada modelo acertó.
4. Debajo está la tabla de métricas de prueba de ambos modelos.

**Pestaña "Métricas de los modelos"**
- Tabla de métricas (resaltando el mejor valor de cada columna) y gráfico de barras que
  compara ambos modelos.
- Matrices de confusión de ambos modelos como mapas de calor: filas = clase real,
  columnas = clase predicha; el número es la cantidad de registros y el color, qué
  porcentaje de cada clase real cae en esa predicción (la diagonal son los aciertos).
- Todo se lee de `metricas.json` (no está escrito a mano).

**Pestaña "Cargar registros (CSV)"**
1. Sube un CSV con las mismas columnas del dataset (por ejemplo `ejemplo_registros.csv` o
   `nuevos_registros.csv`) o pulsa **Usar 20 registros de ejemplo del dataset**.
2. Cada fila se predice con los dos modelos. Arriba se muestra cuántas predicciones
   coinciden y, si el archivo trae la columna `Credit_Score`, los aciertos de cada modelo.
3. El gráfico **Clientes por clase** compara cuántos clientes quedan en Good, Standard y
   Poor según cada modelo (y según el valor real, si existe), para ver hacia qué clase se
   inclina cada uno.
4. Con el filtro **Mostrar** puedes ver todos los clientes, solo aquellos donde los modelos
   no coinciden o solo los errores de cada modelo (estos dos últimos solo si hay
   `Credit_Score`).
5. La tabla muestra por cliente: el valor real, la clase predicha por cada modelo (con su
   color: Good verde, Standard naranja, Poor rojo), si acertó (✅ / ❌), la probabilidad de la
   clase predicha y si ambos modelos coinciden (✅ Sí / ⚠️ No). La probabilidad de cada
   clase está en el desplegable **Ver la probabilidad de cada clase**.
6. Con **⬇️ Descargar resultados** obtienes las predicciones en CSV, con todas las columnas
   (incluidas las probabilidades de cada clase).

**Sobre `nuevos_registros.csv`:** son clientes sintéticos creados a partir de pares de
clientes reales parecidos de la misma clase (interpolación al estilo SMOTE: valores
numéricos intermedios y categorías de uno de los dos). Ninguna fila existe en el dataset.
Su `Credit_Score` es la clase de los clientes de los que salen, así que es una
aproximación, no una clase observada.

## Variables de entrada

Ambos modelos usan las mismas 30 variables:

- **17 numéricas:** Age, Annual_Income, Monthly_Inhand_Salary, Num_Bank_Accounts,
  Num_Credit_Card, Interest_Rate, Num_of_Loan, Delay_from_due_date,
  Num_of_Delayed_Payment, Changed_Credit_Limit, Num_Credit_Inquiries, Outstanding_Debt,
  Credit_Utilization_Ratio, Credit_History_Age (en meses), Total_EMI_per_month,
  Amount_invested_monthly, Monthly_Balance.
- **13 categóricas:** Occupation, Credit_Mix, Payment_of_Min_Amount, Payment_Behaviour y
  Last_Loan_1 … Last_Loan_9 (1 = préstamo más reciente, 9 = más antiguo).

## Arquitectura

```
                         ┌─► credit_score_logistic_pipeline.pkl ─► predict_proba() ─► clase (Regresión Logística)
                         │     ├─ StandardScaler + OneHotEncoder      (3 probabilidades)
Navegador ─► app.py ─► utils.predecir()
                         │     └─ LogisticRegression
                         └─► preprocesador_red.pkl ─► modelo_red.keras ─► argmax ─► label_encoder.pkl
                               (StandardScaler + one-hot)  (3 probabilidades)       clase (Red Neuronal)
          ◄── ambas clases + ¿coinciden? + probabilidades de ambos modelos
metricas.json ──► tabla de métricas
```

Cada modelo usa el mismo preprocesamiento de su entrenamiento, cargado desde los archivos
exportados. Los modelos se cargan una sola vez al iniciar (`st.cache_resource`) y cada
predicción tarda milisegundos.

## Resultados en el conjunto de prueba

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Regresión Logística | 0.672 | 0.657 | 0.712 | 0.664 |
| Red Neuronal | 0.781 | 0.762 | 0.777 | 0.769 |

(La app no usa esta tabla: lee los valores de `metricas.json`.)

## Limitaciones

- Ambos modelos se entrenaron con un dataset público de Kaggle; pueden no representar a otra población.
- El dataset tiene varios registros por cliente; las métricas pueden ser optimistas para
  clientes completamente nuevos.
- Con valores fuera de los rangos del entrenamiento la predicción es menos fiable (la app
  lo avisa, tanto en el formulario como en un CSV).
- Es un proyecto académico: no debe usarse para decisiones de crédito reales.

## Problemas comunes

| Mensaje | Solución |
|---|---|
| `Faltan archivos del modelo: ...` | Coloca los archivos indicados junto a `app.py` (se generan con el notebook) |
| `No se pudieron cargar los modelos: No module named 'keras'` | Instala las dependencias (`pip install -r requirements.txt`) y ejecuta con `python -m streamlit run app.py` |
| `No se pudieron cargar los modelos ...` (otro error) | Reinstala las dependencias con las versiones de `requirements.txt` |
| `streamlit: command not found` | Activa el entorno virtual o usa `python -m streamlit run app.py` |
| El botón de cliente aleatorio usa pocos datos | Falta `Credit_score_cleaned_data.csv`; se usan los 20 de `ejemplo_registros.csv` |
