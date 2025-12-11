# chatbot_similarity.py
# Chatbot basado en similitud de coseno (mejor para datasets pequeños)
# type: ignore

import pandas as pd
import numpy as np
import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random

# --- CONFIGURACIÓN ---
DF_HOTWHEELS = pd.DataFrame()
SIMILARITY_THRESHOLD = 0.15  # Reducido para capturar palabras simples como "adiós", "gracias", etc.

# --- CARGA DE DATOS ---
try:
    DF_HOTWHEELS = pd.read_csv('hotwheels_data.csv')
except Exception:
    DF_HOTWHEELS = pd.DataFrame()

# Cargar intenciones y frases de entrenamiento
try:
    with open('training_phrases_expanded.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
except Exception:
    with open('training_phrases.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

# Preparar datos para similitud
training_sentences = []
training_intents = []

for intent in data['intents']:
    tag = intent['tag']
    for pattern in intent['patterns']:
        training_sentences.append(pattern.lower())
        training_intents.append(tag)

# Crear vectorizador TF-IDF
vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
tfidf_matrix = vectorizer.fit_transform(training_sentences)

# --- CARGAR PARES PREGUNTA-RESPUESTA (QA) ---
QA_LIST = []
try:
    with open('qa_pairs.json', 'r', encoding='utf-8') as f:
        import json as _json
        _qa_data = _json.load(f)
        QA_LIST = _qa_data.get('qa', [])
except Exception:
    QA_LIST = []

# Construir vectorizador para preguntas de Q/A si hay datos
qa_questions = [q.get('question','').lower() for q in QA_LIST]
if qa_questions:
    qa_vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
    qa_tfidf = qa_vectorizer.fit_transform(qa_questions)
else:
    qa_vectorizer = None
    qa_tfidf = None


def lookup_qa(texto_usuario, threshold=0.6):
    """Buscar en QA_LIST la mejor coincidencia (exacta o por similitud).
    Retorna la respuesta si hay un match claro, sino None.
    """
    if not QA_LIST:
        return None
    txt = (texto_usuario or '').lower().strip()
    # búsqueda exacta simple
    for item in QA_LIST:
        if item.get('question','').lower().strip() == txt:
            return item.get('answer')

    # búsqueda por similitud si vectorizador disponible
    if qa_vectorizer is None:
        return None
    try:
        vec = qa_vectorizer.transform([txt])
        sims = cosine_similarity(vec, qa_tfidf)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= threshold:
            return QA_LIST[best_idx].get('answer')
    except Exception:
        return None
    return None


def predecir_intencion_similarity(texto_usuario):
    """Predice intención usando similitud de coseno."""
    texto_usuario_lower = texto_usuario.lower().strip()
    
    # Palabras clave directas para intenciones específicas (fallback)
    palabras_despedida = ['adiós', 'adios', 'bye', 'chao', 'hasta', 'voy', 'terminemos', 'fin', 'listo']
    palabras_gracias = ['gracias', 'graciass', 'muchas gracias', 'muy amable', 'valoro', 'agradez']
    palabras_saludo = ['hola', 'hey', 'buenos', 'buen día', 'qué tal', 'saludos']
    
    # Chequear palabras clave simples primero
    if any(palabra in texto_usuario_lower for palabra in palabras_despedida):
        return 'despedida'
    if any(palabra in texto_usuario_lower for palabra in palabras_gracias):
        return 'agradecimiento'
    if any(palabra in texto_usuario_lower for palabra in palabras_saludo):
        return 'saludo'

    # Si el texto menciona un modelo conocido, priorizar búsqueda de modelo
    try:
        # Priorizar diseñador si se menciona explícitamente
        if not DF_HOTWHEELS.empty:
            for d in DF_HOTWHEELS.get('diseñador', pd.Series(dtype=str)).dropna().astype(str):
                d_norm = str(d).lower().replace("'", "").replace('"', '')
                if d_norm in texto_usuario_lower:
                    return 'pregunta_diseñador'

        if buscar_hotwheel(texto_usuario_lower) is not None:
            return 'buscar_modelo'
    except Exception:
        pass
    
    # Si no es una palabra clave simple, usar similitud de coseno
    user_vector = vectorizer.transform([texto_usuario_lower])
    
    # Calcular similitud con todas las frases de entrenamiento
    similarities = cosine_similarity(user_vector, tfidf_matrix)[0]
    
    # Encontrar la mejor coincidencia
    best_idx = np.argmax(similarities)
    best_similarity = similarities[best_idx]
    
    # Si la similitud es demasiado baja, retornar desconocido
    if best_similarity < SIMILARITY_THRESHOLD:
        return 'desconocido'
    
    return training_intents[best_idx]


def buscar_hotwheel(texto_usuario):
    """Busca un modelo Hot Wheels en el DataFrame por coincidencia parcial."""
    if DF_HOTWHEELS.empty:
        return None
        
    texto_lower = texto_usuario.lower()
    
    # Normalizar: remover apóstrofos y caracteres especiales
    texto_normalizado = texto_lower.replace("'", "").replace('"', '')
    
    # Primero intentar búsqueda exacta o parcial en la columna modelo
    for index, row in DF_HOTWHEELS.iterrows():
        try:
            modelo_str = str(row['modelo']).lower()
            modelo_normalizado = modelo_str.replace("'", "").replace('"', '')
            
            # Búsqueda flexible: 
            # 1. Coincidencia exacta normalizada
            if modelo_normalizado in texto_normalizado or texto_normalizado in modelo_normalizado:
                return row
            
            # 2. Cualquier palabra clave del modelo está en el texto
            palabras_modelo = modelo_normalizado.split()
            if any(palabra in texto_normalizado for palabra in palabras_modelo if len(palabra) > 2):
                return row
        except Exception:
            continue
    
    # Si no encuentra, intentar búsqueda por palabras clave en historia/detalles
    for index, row in DF_HOTWHEELS.iterrows():
        try:
            historia = str(row.get('historia', '')).lower()
            detalles = str(row.get('detalles', '')).lower()
            serie = str(row.get('serie', '')).lower()
            contenido = historia + ' ' + detalles + ' ' + serie
            
            # Si hay coincidencia significativa en descripción
            palabras_usuario = [p for p in texto_normalizado.split() if len(p) > 3]
            if any(palabra in contenido for palabra in palabras_usuario):
                return row
        except Exception:
            continue
    
    return None


def is_related_to_hotwheels(texto_usuario):
    """Devuelve True si el texto parece relacionado con Hot Wheels (modelos, rarezas, términos)."""
    texto = (texto_usuario or "").lower()
    # Palabras clave generales de Hot Wheels
    keywords = [
        'hot wheels', 'hotwheels', 'treasure', 'treasure hunt', 'sth', 'spectraflame',
        'real riders', 'rlc', 'red line', 'bone shaker', 'hotwheel', 'hot-wheel'
    ]

    # Comprobar modelos en el DataFrame
    try:
        if not DF_HOTWHEELS.empty:
            for m in DF_HOTWHEELS['modelo'].dropna().astype(str):
                if str(m).lower().replace("'", "").replace('"', '') in texto:
                    return True
            # Comprobar nombres de diseñadores en el DataFrame (ej: Larry Wood)
            for d in DF_HOTWHEELS.get('diseñador', pd.Series(dtype=str)).dropna().astype(str):
                # Normalizar y comprobar nombre completo o apellido
                d_norm = str(d).lower().replace("'", "").replace('"', '')
                if d_norm in texto:
                    return True
    except Exception:
        pass

    # Comprobar palabras clave
    if any(k in texto for k in keywords):
        return True

    # Comprobar indicadores lingüísticos que implican preguntas sobre Hot Wheels
    triggers = ['diseñador', 'diseñadores', 'diseñado', 'diseñó', 'rareza', 'treasure', 'linea', 'línea', 'historia']
    if any(t in texto for t in triggers):
        return True

    return False



def generar_respuesta(prompt_usuario):
    """Genera respuesta basada en intención detectada."""
    prompt_usuario_lower = prompt_usuario.lower().strip()
    # 1) Intentar lookup directo en QA
    qa_answer = lookup_qa(prompt_usuario_lower)
    if qa_answer:
        return qa_answer

    intencion = predecir_intencion_similarity(prompt_usuario_lower)
    # Validar si debemos responder: permitir respuestas sólo si la intención es clara
    # o si la consulta está relacionada con Hot Wheels. Esto evita respuestas fuera de contexto.
    allow_response = False
    # Intenciones que siempre respondemos
    if intencion in ('saludo', 'despedida', 'agradecimiento'):
        allow_response = True
    # Buscar modelo siempre permitido (luego puede no encontrar el modelo)
    elif intencion == 'buscar_modelo':
        allow_response = True
    # Pregunta por diseñador: permitir si el texto menciona un diseñador o está relacionado
    elif intencion == 'pregunta_diseñador':
        if is_related_to_hotwheels(prompt_usuario_lower):
            allow_response = True
        else:
            # comprobar si menciona algún diseñador en el DataFrame
            try:
                for d in DF_HOTWHEELS.get('diseñador', pd.Series(dtype=str)).dropna().astype(str):
                    if str(d).lower() in prompt_usuario_lower:
                        allow_response = True
                        break
            except Exception:
                allow_response = False
    # Otras intenciones informativas (historia, rareza, linea): sólo si relacionadas
    elif intencion in ('historia_hw', 'buscar_rareza', 'pregunta_linea'):
        if is_related_to_hotwheels(prompt_usuario_lower):
            allow_response = True
    # Si la intención es desconocida, rechazamos si no está relacionado
    elif intencion == 'desconocido':
        if is_related_to_hotwheels(prompt_usuario_lower):
            allow_response = True

    if not allow_response:
        return "no puedo ayudarte con eso."
    
    respuesta = ""

    def construir_perfil_disenador(nombre_texto):
        """Construye un perfil simple del diseñador a partir del DataFrame.
        Retorna None si no hay datos del diseñador en la BD."""
        nombre = (nombre_texto or "").lower()
        if DF_HOTWHEELS.empty:
            return None

        filas = []
        try:
            for _, row in DF_HOTWHEELS.iterrows():
                try:
                    d = str(row.get('diseñador', '')).lower()
                except Exception:
                    d = ''
                if d and d in nombre:
                    filas.append(row)
        except Exception:
            return None

        if not filas:
            # intentar buscar por apellido o palabra del nombre
            partes = [p for p in nombre.split() if len(p) > 2]
            for p in partes:
                for _, row in DF_HOTWHEELS.iterrows():
                    try:
                        d = str(row.get('diseñador', '')).lower()
                    except Exception:
                        d = ''
                    if p in d and d:
                        filas.append(row)
        if not filas:
            return None

        # Construir respuesta con los modelos y datos encontrados
        modelos = []
        detalles = []
        anios = set()
        for r in filas:
            modelos.append(str(r.get('modelo', '')).strip())
            detalles_text = str(r.get('detalles', '')).strip()
            if detalles_text:
                detalles.append(detalles_text)
            anios.add(str(r.get('anio', '')).strip())

        nombre_real = filas[0].get('diseñador', '')
        resumen = f"### ✏️ {nombre_real}\n\n" + (
            f"Modelos en mi base de datos: {', '.join(modelos)}.\n\n" if modelos else ""
        )
        if detalles:
            resumen += "Notas: " + ' '.join(detalles) + "\n\n"
        if anios:
            resumen += "Años (muestras en BD): " + ', '.join(sorted([a for a in anios if a])) + "\n\n"

        return resumen

    if intencion == 'saludo':
        respuesta = random.choice([
            "¡Hola! Soy tu asistente de Hot Wheels. ¿Qué modelo, serie o rareza te interesa hoy?",
            "¡Saludos, coleccionista! Dime qué carro o serie te interesa.",
            "Hola, soy tu asistente Hot Wheels. ¿Cómo puedo ayudarte hoy?"
        ])
    
    elif intencion == 'despedida':
        respuesta = random.choice([
            "¡Hasta pronto y que encuentres muchos Treasure Hunts! Vuelve cuando quieras.",
            "Adiós, disfruta tu colección.",
            "Chao. ¡Felices carreras!"
        ])
    
    elif intencion == 'agradecimiento':
        respuesta = random.choice([
            "Es un placer ayudarte en tu colección. ¿Puedo buscar algo más?",
            "De nada, coleccionista. ¡Para eso estoy!",
            "Un gusto. Continúa preguntando."
        ])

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
            # Si no hay datos del modelo, responder que no puede ayudar
            respuesta = "no puedo ayudarte con eso."
    
    elif intencion == 'buscar_rareza':
        respuesta = (
            "### ⭐ Guía de Rarezas Hot Wheels\n\n"
            "Las dos rarezas principales son los **Treasure Hunts (TH)** y los **Super Treasure Hunts (STH)**.\n\n"
            "**TH (Treasure Hunt):**\n"
            "- Un poco más difíciles de encontrar que los básicos\n"
            "- Tienen un pequeño círculo de llama en la tarjeta\n"
            "- Mayor valor coleccionista\n\n"
            "**STH (Super Treasure Hunt):**\n"
            "- Los más buscados y valiosos\n"
            "- Se distinguen por la pintura **Spectraflame**\n"
            "- Llantas de goma (**Real Riders**)\n"
            "- Logo 'TH' dorado o plateado"
        )
    
    elif intencion == 'pregunta_linea':
        respuesta = (
            "### 🚦 Líneas de Colección Principales\n\n"
            "**1. Mainline (Básica):** \n"
            "   - La colección principal, barata y fácil de encontrar\n"
            "   - Incluye 250 modelos anuales\n"
            "   - Aquí están los Treasure Hunts\n\n"
            "**2. Premium:**\n"
            "   - Mayor detalle y calidad\n"
            "   - Llantas de goma (Real Riders)\n"
            "   - Series como Car Culture y Fast & Furious\n\n"
            "**3. RLC (Red Line Club):**\n"
            "   - Línea exclusiva para miembros\n"
            "   - Modelos limitados y de altísimo detalle\n"
            "   - Chasis y cromo pulido"
        )
    
    elif intencion == 'pregunta_diseñador':
        # Intentar crear perfil del diseñador a partir de la base de datos
        perfil = construir_perfil_disenador(prompt_usuario_lower)
        if perfil:
            respuesta = perfil
        else:
            respuesta = "no puedo ayudarte con eso."
    
    elif intencion == 'historia_hw':
        respuesta = (
            "### ⏳ Historia de Hot Wheels\n\n"
            "**Fundada en 1968** por **Mattel**, Hot Wheels fue creada para competir con Matchbox.\n\n"
            "**Elliot Handler** fue el visionario detrás de la marca, buscando crear coches rápidos y emocionantes para niños.\n\n"
            "Los primeros **16 modelos** son conocidos como los **'Sweet Sixteen'** y son los más buscados por coleccionistas.\n\n"
            "Desde entonces, Hot Wheels se ha convertido en una de las marcas de juguetes de coches más icónicas del mundo."
        )
    
    else:  # desconocido
        respuesta = "no puedo ayudarte con eso."
    
    return respuesta
