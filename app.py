import pickle
import json

# 3. Generar la aplicación app.py utilizando Gradio (con créditos actualizados)
app_code = """import gradio as gr
import pickle
import json

# Cargar el modelo y vectorizador
with open('modelo_emociones.pkl', 'rb') as f:
    assets = pickle.load(f)

vectorizer = assets['vectorizer']
model = assets['model']

# Cargar metadatos
with open('metadatos.json', 'r', encoding='utf-8') as f:
    metadata = json.load(f)

def predict_emotion(text):
    if not text.strip():
        return "Por favor, ingresa un texto válido."

    # Transformar el texto con el vectorizador entrenado
    text_vectorized = vectorizer.transform([text])
    # Predecir la emoción
    prediction = model.predict(text_vectorized)[0]
    # Obtener probabilidades
    probs = model.predict_proba(text_vectorized)[0]

    # Crear un diccionario amigable con las probabilidades por clase
    prob_dict = {model.classes_[i]: float(probs[i]) for i in range(len(model.classes_))}

    return {"Predicción Principal": prediction, "Probabilidades": prob_dict}

# Crear interfaz de Gradio
demo = gr.Interface(
    fn=predict_emotion,
    inputs=gr.Textbox(lines=3, placeholder="Escribe un tweet aquí para analizar su emoción...", label="Texto de Entrada"),
    outputs=gr.JSON(label="Análisis de Emoción"),
    title=metadata['nombre_modelo'],
    description=f"Esta app predice una de las siguientes emociones: {', '.join(metadata['clases_soportadas'])}.\\n\\n" 
                f"Algoritmo: {metadata['algoritmo']}. Accuracy del modelo: {metadata['metricas_globales']['accuracy']}\\n\\n" 
                f"**Creado por: Luna Dubon**"
)

if __name__ == '__main__':
    demo.launch()
"""

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code)

print("¡Archivo 'app.py' actualizado exitosamente con créditos para Luna Dubon!")
