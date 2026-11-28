
import streamlit as st
import pandas as pd
from pathlib import Path
from joblib import load

# ------------------------- PROCESO DE DESPLIEGUE ------------------------------
# En consola:
#   streamlit run streamlit_energia.py
#   pip freeze > requirements.txt
# Usa la misma versión de scikit-learn con la que entrenaste el modelo.

st.set_page_config(page_title="Eficiencia Energética", layout="wide")

# 01 ------------------------- Cargar el modelo --------------------------------
@st.cache_resource
def cargar_modelo():
    ruta = Path(__file__).parent / "Modelopipeline.joblib"
    if not ruta.exists():
        st.error(f"No se encontró el modelo en: {ruta}")
        st.stop()
    return load(ruta)  # GridSearchCV entrenado: .predict usa el mejor pipeline

modelo = cargar_modelo()

# 02 ------------------------- Valores por defecto -----------------------------
# Rangos tomados del dataset de eficiencia energética (verifícalos con df.describe()).
DEFAULTS = {
    "Relative_Compactness": 0.80,
    "Surface_Area": 600.0,
    "Wall_Area": 300.0,
    "Roof_Area": 150.0,
    "Overall_Height": 7.0,
    "Orientation": 2,
    "Glazing_Area": 0.25,
    "Glazing_Area_Distribution": 3,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

def reset_inputs():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

# ------------------------------- Título --------------------------------------
st.title("Modelo de Regresión: Carga de Calefacción (Heating Load)")
st.markdown(
    "Este modelo (KNN con pipeline de escalado) predice la **carga de calefacción** "
    "de un edificio a partir de sus características de diseño."
)
st.markdown("------")

# ----------------------------- Sidebar ---------------------------------------
st.sidebar.header("Campos a Evaluar")

st.sidebar.number_input(
    "**Relative_Compactness (Min=0.62, Max=0.98)**",
    min_value=0.62, max_value=0.98, step=0.01, key="Relative_Compactness")
st.sidebar.number_input(
    "**Surface_Area (Min=514.5, Max=808.5)**",
    min_value=514.5, max_value=808.5, step=1.0, key="Surface_Area")
st.sidebar.number_input(
    "**Wall_Area (Min=245.0, Max=416.5)**",
    min_value=245.0, max_value=416.5, step=1.0, key="Wall_Area")
st.sidebar.number_input(
    "**Roof_Area (Min=110.25, Max=220.5)**",
    min_value=110.25, max_value=220.5, step=1.0, key="Roof_Area")
st.sidebar.selectbox("**Overall_Height (3.5 o 7.0)**", [3.5, 7.0], key="Overall_Height")
st.sidebar.selectbox("**Orientation (2 a 5)**", [2, 3, 4, 5], key="Orientation")
st.sidebar.selectbox("**Glazing_Area (0.0, 0.1, 0.25, 0.4)**",
                     [0.0, 0.10, 0.25, 0.40], key="Glazing_Area")
st.sidebar.selectbox("**Glazing_Area_Distribution (0 a 5)**",
                     [0, 1, 2, 3, 4, 5], key="Glazing_Area_Distribution")

predecir = st.sidebar.button("Predecir", type="primary")
st.sidebar.button("Resetear", on_click=reset_inputs)

# ------------------------------ Predicción -----------------------------------
COLUMNAS = list(DEFAULTS.keys())  # mismo orden que x en el entrenamiento

if predecir:
    obs = pd.DataFrame([{c: st.session_state[c] for c in COLUMNAS}])[COLUMNAS]

    st.write("DataFrame de Entradas:")
    st.dataframe(obs)

    try:
        pred = float(modelo.predict(obs)[0])
    except Exception as e:
        st.error(f"Error al predecir: {e}")
        st.stop()

    st.markdown(
        f'<p style="font-size: 40px; color: green;">'
        f'La predicción del Heating Load será: {pred:,.2f}</p>',
        unsafe_allow_html=True,
    )

# Ejemplo para probar (fila de tu nueva_data):
#   Relative_Compactness 0.80 | Surface_Area 600 | Wall_Area 300 | Roof_Area 150
#   Overall_Height 7 | Orientation 2 | Glazing_Area 0.25 | Glazing_Area_Distribution 3