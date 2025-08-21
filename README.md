# 🍷 Predicción de Calidad del Vino con Machine Learning

## 📌 Descripción

Este proyecto implementa un sistema de **Machine Learning** para predecir la **calidad del vino** en función de sus características fisicoquímicas.  

Se utiliza el dataset **Wine Quality** de UCI/Kaggle, que contiene mediciones químicas relevantes de vinos tintos y blancos.  

El flujo del proyecto incluye:  
1. **Análisis exploratorio de datos (EDA)** con visualización de distribuciones y correlaciones.  
2. **Preprocesamiento**, incluyendo normalización y manejo de variables.  
3. **Entrenamiento de modelos supervisados** para clasificación de la calidad del vino.  
4. Selección del mejor modelo, que luego se integra en una aplicación web interactiva con **Streamlit**.  

El modelo final fue entrenado con **XGBoost**, logrando una buena capacidad de predicción en diferentes niveles de calidad.

---

## 📂 Contenido

- **wine.csv** → Dataset original en formato CSV.  
- **Exploratory_Data_Analysis_(EDA).ipynb** → Notebook con análisis exploratorio, preprocesamiento y entrenamiento de modelos.  
- **app.py** → Aplicación web en Streamlit para predicción en tiempo real.  
- **modelo.json** → Modelo entrenado exportado con `save_model` de XGBoost.  

---

## 📑 Archivo `Exploratory_Data_Analysis_(EDA).ipynb`

Este notebook contiene el análisis exploratorio y entrenamiento de modelos.  

Las principales tareas incluyen:  
- Limpieza y preparación del dataset.  
- Visualización de variables y su relación con la calidad.  
- Normalización de variables continuas.  
- Entrenamiento y evaluación de modelos supervisados, entre ellos:  
  - Regresión Logística  
  - Random Forest  
  - XGBoost (modelo ganador)  
- Comparación de métricas como accuracy, F1-score y matriz de confusión.  

El **modelo ganador** fue **XGBoost**, con métricas destacadas en predicción de clases de calidad baja, media y alta.

---

## 📑 Archivo `app.py`

La aplicación web desarrollada con **Streamlit** permite predecir la calidad del vino en tiempo real.  

### ✨ Características:  
- **Interfaz interactiva** con inputs para cada variable fisicoquímica.  
- Opción de **generar valores aleatorios** para pruebas rápidas.  
- Predicción categorizada en:  
  - **BAJA** (Calidad 3–4)  
  - **MEDIA** (Calidad 5–6)  
  - **ALTA** (Calidad 7+)  
- **Sidebar informativa** que explica cada variable y su rango típico.  

---

## 🛠️ Tecnologías y librerías utilizadas

- **Python 3.x**  
- **Pandas, NumPy** (manejo de datos)  
- **Matplotlib, Seaborn** (visualización)  
- **Scikit-learn** (preprocesamiento y métricas)  
- **XGBoost** (modelo predictivo principal)  
- **Streamlit** (despliegue web interactivo)  

---

## ▶️ Uso

1. Clona el repositorio:  
   ```bash
   git clone https://github.com/tu_usuario/tu_repositorio.git
   cd tu_repositorio
   ```

2. Instala dependencias:  
   ```bash
   poetry install
   ```

3. Explora el análisis y entrenamiento de modelos en el notebook:  
   ```bash
   jupyter notebook Exploratory_Data_Analysis_(EDA).ipynb
   ```

4. Lanza la aplicación web:  
   ```bash
   streamlit run app.py
   ```

## Ejemplo de uso

- Introduce manualmente los valores de acidez, azúcar residual, pH, alcohol, etc.

- Haz clic en “Predecir calidad”.

- Obtendrás una predicción en forma de categoría:

  + BAJA (Calidad 3–4)

  + MEDIA (Calidad 5–6)

  + ALTA (Calidad 7+)
