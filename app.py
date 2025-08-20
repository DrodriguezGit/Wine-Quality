import streamlit as st
import pandas as pd
import numpy as np
import random
from xgboost import Booster, DMatrix

# Cargar modelo guardado con save_model
booster = Booster()
booster.load_model("modelo.json")

st.title("🍷 Predicción de Calidad del Vino")

# Función para generar valores aleatorios en los rangos de cada variable
def generar_valores_aleatorios():
    return {
        'fixed_acidity': round(random.uniform(0.0, 20.0), 1),
        'volatile_acidity': round(random.uniform(0.0, 5.0), 2),
        'citric_acid': round(random.uniform(0.0, 2.0), 2),
        'residual_sugar': round(random.uniform(0.0, 20.0), 1),
        'chlorides': round(random.uniform(0.0, 1.0), 3),
        'free_sulfur_dioxide': random.randint(0, 100),
        'total_sulfur_dioxide': random.randint(0, 300),
        'density': round(random.uniform(0.9900, 1.0050), 4),
        'pH': round(random.uniform(2.0, 4.5), 2),
        'sulphates': round(random.uniform(0.0, 2.0), 2),
        'alcohol': round(random.uniform(8.0, 15.0), 1)
    }

# Inicializar valores en session_state si no existen
if "inputs" not in st.session_state:
    st.session_state.inputs = generar_valores_aleatorios()

# Inputs que leen y actualizan session_state
inputs = st.session_state.inputs
for key, value in inputs.items():
    if isinstance(value, int):
        inputs[key] = st.number_input(key.replace("_", " ").title(), 0, 300, value, key=key)
    else:
        inputs[key] = st.number_input(key.replace("_", " ").title(), float(value), float(value) + 20, value, step=0.01, key=key)

# Preparar entrada para Booster
entrada = pd.DataFrame([inputs])
dmat = DMatrix(entrada)

if st.button("Predecir calidad"):
    # Booster devuelve probabilidades; si es clasificación múltiple, usar argmax
    pred_prob = booster.predict(dmat)
    if pred_prob.ndim > 1:  # clasificación múltiple
        prediccion = int(np.argmax(pred_prob, axis=1)[0])
    else:  # regresión o clasificación binaria
        prediccion = float(pred_prob[0])

    # Mapear a etiquetas
    if isinstance(prediccion, (int, float)):
        if prediccion == 0:
            calidad_texto = "BAJA"
            st.error(f"🍇 La calidad predicha del vino es: **{calidad_texto}** (Calidad 3-4)")
        elif prediccion == 1:
            calidad_texto = "MEDIA"
            st.warning(f"🍇 La calidad predicha del vino es: **{calidad_texto}** (Calidad 5-6)")
        elif prediccion == 2:
            calidad_texto = "ALTA"
            st.success(f"🍇 La calidad predicha del vino es: **{calidad_texto}** (Calidad 7+)")
        else:
            st.info(f"🍇 Predicción: {prediccion}")

# Botón para aplicar valores aleatorios
if st.button("Aplicar datos random"):
    st.session_state.inputs = generar_valores_aleatorios()

# Sidebar informativa
st.sidebar.title("ℹ️ Guía de variables")
st.sidebar.markdown("""
#### Acidez fija
- Ácido tartárico en el vino  
- Valores típicos: 4-15 g/dm³

#### Acidez volátil
- Ácidos volátiles (acetato, etc.)  
- Valores bajos son mejores

#### Ácido cítrico
- Presencia de ácido cítrico

#### Azúcar residual
- Azúcar que queda después de la fermentación

#### Cloruros
- Contenido de sal

#### Dióxido de azufre libre y total
- Conservantes usados en el vino

#### Densidad
- Relacionado con la concentración

#### pH
- Acidez o alcalinidad

#### Sulfatos
- Contribuyen a la estabilidad y sabor

#### Alcohol
- Contenido alcohólico en %
""")
