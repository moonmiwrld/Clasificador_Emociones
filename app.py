import streamlit as st
import pickle
import json

# Configurar la página de Streamlit
st.set_page_config(page_title="Clasificador de Emociones", layout="centered")

# Cargar el modelo y vectorizador
@st.cache_resource
def load_assets():
    with open('modelo_emociones.pkl', 'rb') as f:
        assets = pickle.load(f)
    with open('metadatos.json', 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    return assets['vectorizer'], assets['model'], metadata

try:
    vectorizer, model, metadata = load_assets()
except Exception as e:
    st.error(f"Error al cargar los archivos del modelo: {e}")
    st.stop()

# Título y Descripción de la app
st.title(metadata['nombre_modelo'])
st.markdown(f'''Esta aplicación predice emociones en tweets basándose en el análisis de su texto.

**Algoritmo utilizado:** {metadata["algoritmo"]}  
**Exactitud (Accuracy):** {metadata["metricas_globales"]["accuracy"]}

**Creado por: Luna Dubon**
''')

st.subheader("Analizador de Texto")
user_input = st.text_area("Texto de Entrada", placeholder="Escribe un tweet aquí para analizar su emoción...", height=100)

if st.button("Analizar Emoción"):
    if not user_input.strip():
        st.warning("Por favor, ingresa un texto válido antes de continuar.")
    else:
        # Preprocesar e inferir
        text_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(text_vectorized)[0]
        probs = model.predict_proba(text_vectorized)[0]
        
        # Crear diccionario de probabilidades
        prob_dict = {model.classes_[i]: float(probs[i]) for i in range(len(model.classes_))}
        
        # Mostrar resultados de forma ordenada
        st.success(f"**Predicción Principal:** {prediction.upper()}")
        
        st.write("**Probabilidades detalladas por emoción:**")
        for emotion, probability in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
            st.progress(probability, text=f"{emotion}: {probability:.2%}")
