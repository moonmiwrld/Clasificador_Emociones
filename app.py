import streamlit as st
import pickle
import json

# Configuración de página con diseño moderno y pestaña personalizada
st.set_page_config(
    page_title="Detector de Emociones",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para una interfaz moderna
st.markdown('''
<style>
.main {
    background-color: #f9fafb;
}
.stButton>button {
    background-color: #4F46E5;
    color: white;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-weight: 600;
    border: none;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton>button:hover {
    background-color: #4338CA;
    color: white;
    transform: translateY(-1px);
}
.prediction-card {
    background-color: #ffffff;
    padding: 1.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
    margin-top: 1rem;
    border-left: 5px solid #4F46E5;
}
</style>
''', unsafe_allow_html=True)

# Cargar el modelo y los metadatos con cache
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
    st.error(f"Error al cargar los componentes: {e}")
    st.stop()

# Mapeo de emociones para traducción visual e íconos personalizados
emotion_details = {
    "anger": {"name": "Enojo / Ira", "emoji": "😡", "color": "#EF4444"},
    "anticipation": {"name": "Anticipación", "emoji": "⏳", "color": "#F59E0B"},
    "disgust": {"name": "Disgusto", "emoji": "🤢", "color": "#10B981"},
    "fear": {"name": "Miedo", "emoji": "😨", "color": "#8B5CF6"},
    "joy": {"name": "Alegría / Felicidad", "emoji": "😊", "color": "#10B981"},
    "optimism": {"name": "Optimismo", "emoji": "✨", "color": "#3B82F6"},
    "sadness": {"name": "Tristeza", "emoji": "😢", "color": "#3B82F6"},
    "surprise": {"name": "Sorpresa", "emoji": "😲", "color": "#EC4899"}
}

# --- MENÚ LATERAL (SIDEBAR) ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>⚙️ Información</h2>", unsafe_allow_html=True)
    st.markdown("--- ")
    st.markdown(f"**Algoritmo:** `{metadata['algoritmo']}`")
    st.markdown(f"**Vectorización:** `TF-IDF`")
    st.markdown(f"**Exactitud General:** `{metadata['metricas_globales']['accuracy']:.0%}`")
    st.markdown("--- ")
    st.markdown("### 🛠️ Descripción")
    st.caption(metadata['descripcion'])
    st.markdown("--- ")

    # Tarjeta de Créditos de Luna Dubon estilizada en el Sidebar
    st.markdown(
        '''
        <div style="text-align: center; padding: 12px; border-radius: 8px; background-color: #EEF2F6;">
            <p style="margin: 0; font-size: 0.85em; color: #4B5563;">Desarrollado con ❤️</p>
            <strong style="color: #4F46E5;">Creado por: Luna Dubon</strong>
        </div>
        ''',
        unsafe_allow_html=True
    )

# --- CONTENIDO PRINCIPAL ---
st.title("🧠 Clasificador Inteligente de Emociones")
st.write("Analiza instantáneamente el tono emocional de cualquier texto o tweet utilizando Inteligencia Artificial.")
st.markdown("--- ")

# Contenedor para la caja de texto
with st.container():
    st.markdown("### 📝 Ingresa el Texto a Analizar")
    user_input = st.text_area(
        "",
        placeholder="Escribe o pega aquí el texto o tweet que deseas evaluar...",
        height=120,
        label_visibility="collapsed"
    )

    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        analyze_btn = st.button("✨ Analizar Emoción")

# --- SECCIÓN DE RESULTADOS ---
if analyze_btn:
    if not user_input.strip():
        st.warning("⚠️ Por favor, escribe un texto antes de presionar el botón.")
    else:
        # Predicciones utilizando el modelo
        text_vectorized = vectorizer.transform([user_input])
        prediction = model.predict(text_vectorized)[0]
        probs = model.predict_proba(text_vectorized)[0]

        # Obtener los datos personalizados de la emoción predicha
        pred_info = emotion_details.get(prediction, {"name": prediction, "emoji": "📝", "color": "#4F46E5"})

        # Tarjeta visual destacada para el resultado principal
        st.markdown(f'''
            <div class="prediction-card" style="border-left-color: {pred_info['color']};">
                <h4 style="margin: 0; color: #4B5563;">Predicción Principal:</h4>
                <h1 style="margin: 8px 0 0 0; color: {pred_info['color']}; font-size: 2.2em;">
                    {pred_info['emoji']} {pred_info['name'].upper()}
                </h1>
            </div>
        ''', unsafe_allow_html=True)

        st.write("")
        st.write("### 📊 Probabilidades de Todas las Emociones")

        # Crear diccionario ordenado de probabilidades
        prob_dict = {model.classes_[i]: float(probs[i]) for i in range(len(model.classes_))}

        # Mostrar barras de progreso elegantes para las emociones principales
        for emotion, probability in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
            det = emotion_details.get(emotion, {"name": emotion, "emoji": "▪	"})
            st.markdown(f"**{det['emoji']} {det['name']}** - `{probability:.1%}`")
            st.progress(probability)
