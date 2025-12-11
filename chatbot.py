# chatbot.py
# type: ignore

import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer 

import random

# --- 1. CONFIGURACIÓN Y CARGA DE RECURSOS ---
MAX_SEQ_LEN = 20 
THRESHOLD = 0.12  # Reducido a 0.12 para funcionar con dataset pequeño (~100 frases)
DF_HOTWHEELS = pd.DataFrame()
MODELO_IA = None
TOKENIZER_CARGADO = None
INTENCIONES = []

try:
    DF_HOTWHEELS = pd.read_csv('hotwheels_data.csv')
    MODELO_IA = load_model('hotwheels_intent_model.h5')
    
    with open('tokenizer.pkl', 'rb') as handle:
        TOKENIZER_CARGADO = pickle.load(handle)
        
    with open('classes.pkl', 'rb') as handle:
        INTENCIONES = pickle.load(handle)

except FileNotFoundError as e:
    print(f"ERROR DE CARGA: Falta un archivo necesario ({e.filename}). Ejecuta 'training_chatbot.py' primero.")


# --- 2. FUNCIONES DE PREDICCIÓN Y BÚSQUEDA ---

def predecir_intencion(texto_usuario):
    """Usa el modelo Keras para clasificar la intención del usuario."""
    if MODELO_IA is None or TOKENIZER_CARGADO is None:
        return 'desconocido'
        
    secuencia = TOKENIZER_CARGADO.texts_to_sequences([texto_usuario])
    padded_secuencia = pad_sequences(secuencia, maxlen=MAX_SEQ_LEN, padding='post', truncating='post')
    
    prediccion = MODELO_IA.predict(padded_secuencia, verbose=0)[0]
    intencion_idx = int(np.argmax(prediccion))
    confianza = float(prediccion[intencion_idx])
    
    # Debug: Print prediction details
    if intencion_idx < len(INTENCIONES):
        intencion = INTENCIONES[intencion_idx]
    else:
        return 'desconocido'
    
    # Retornar intención incluso si la confianza es baja, 
    # pero si es muy baja (< threshold), retornar desconocido
    if confianza < THRESHOLD:
        return 'desconocido'
        
    return intencion


def buscar_hotwheel(texto_usuario):
    """Busca un modelo Hot Wheels en el DataFrame por coincidencia parcial."""
    if DF_HOTWHEELS.empty:
        return None
        
    texto_lower = texto_usuario.lower()
    
    for index, row in DF_HOTWHEELS.iterrows():
        try:
            modelo_str = str(row['modelo']).lower()
            if modelo_str in texto_lower:
                return row
        except Exception:
            continue
            
    return None

# --- 3. GENERADOR DE RESPUESTAS ---

def generar_respuesta(prompt_usuario):
    """Función principal que genera la respuesta del chatbot."""
    prompt_usuario_lower = prompt_usuario.lower().strip()
    intencion = predecir_intencion(prompt_usuario_lower)
    
    respuesta = ""

    if intencion == 'saludo':
        respuesta = random.choice([
            "¡Hola! ¿Buscas información sobre un modelo específico, una rareza o la historia de Hot Wheels?",
            "¡Saludos, coleccionista! Dime qué carro o serie te interesa."
        ])
    elif intencion == 'despedida':
        respuesta = "¡Hasta pronto! Que tengas éxito en la cacería de tu próximo Super Treasure Hunt."
    elif intencion == 'agradecimiento':
        respuesta = "Es un placer ayudarte en tu colección. ¿Puedo buscar algo más?"
    elif intencion == 'buscar_modelo':
        modelo_data = buscar_hotwheel(prompt_usuario_lower)
        if modelo_data is not None:
            respuesta = (
                f"### 🚗 {modelo_data['modelo']} ({modelo_data['anio']})\n\n"
                f"**Clasificación:** {modelo_data['serie']} | **Rareza:** {modelo_data['rareza']}\n\n"
                f"**Historia:** {modelo_data['historia']}\n\n"
                f"**Coleccionabilidad:** {modelo_data['coleccionabilidad']}\n\n"
                f"Diseñado por: {modelo_data['diseñador']}. {modelo_data['detalles']}"
            )
        else:
            respuesta = "No encontré ese modelo. Intenta con otro o revisa el nombre."
    elif intencion == 'buscar_rareza':
        respuesta = (
            "### ⭐ Guía de Rarezas Hot Wheels\n\n"
            "Las dos rarezas principales son los **Treasure Hunts (TH)** y los **Super Treasure Hunts (STH)**. Los STH son los más buscados y valiosos, se distinguen por la pintura **Spectraflame** y llantas de goma (**Real Riders**)."
        )
    elif intencion == 'pregunta_linea':
        respuesta = (
            "### 🚦 Líneas de Colección Principales\n\n"
            "1. **Mainline (Básica):** La línea principal. Aquí se encuentran los TH y STH.\n"
            "2. **Premium (Car Culture, Fast & Furious):** Vehículos con licencia, chasis/base de metal y llantas de goma.\n"
            "3. **RLC (Red Line Club):** Modelos limitados y exclusivos para miembros, con altísima calidad."
        )
    elif intencion == 'pregunta_diseñador':
        respuesta = (
            "### ✏️ Diseñadores Legendarios\n\n"
            "Algunos son: **Larry Wood** (Bone Shaker), **Ryu Asada** (modelos JDM icónicos) y **Harry Bradley** (primer diseñador)."
        )
    elif intencion == 'historia_hw':
        respuesta = (
            "### ⏳ Historia de Hot Wheels\n\n"
            "Hot Wheels fue lanzada por **Mattel en 1968** por Elliot Handler para competir con Matchbox. Los primeros 16 modelos son conocidos como los **'Sweet Sixteen'**."
        )
    else:
        respuesta = "Lo siento, soy un asistente especializado en Hot Wheels. Mi respuesta fue clasificada como **desconocida**. Intenta reformular tu pregunta o sé más específico sobre un modelo o término."
        
    return respuesta