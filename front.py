# front.py
import streamlit as st
import random
from chatbot_similarity import generar_respuesta

st.set_page_config(page_title="Hot Wheels AI Chatbot", layout="wide")
st.title("🤖 YARCESTAHOT IA")
st.markdown("---")

# --- SIDEBAR CON SUGERENCIAS DINÁMICAS ---
with st.sidebar:
    st.header("📚 Tópicos que puedo ayudarte")
    
    # Lista de tópicos disponibles (solo los que el chatbot puede responder bien)
    topicos_disponibles = [
        ("🚗 Modelos", "Cuéntame del Bone Shaker"),
        ("⭐ Rarezas", "¿Qué es un Super Treasure Hunt?"),
        ("🎯 Líneas", "¿Qué es la línea Mainline?"),
        ("✏️ Diseñadores", "¿Quién es Larry Wood?"),
        ("⏳ Historia", "¿Quién fundó Hot Wheels?"),
        ("💎 Premium", "¿Qué sabes de la línea Premium?"),
        ("🔴 Red Line", "¿Qué es RLC?"),
        ("🏎️ Clásicos", "Dime sobre el Twin Mill"),
    ]
    
    # Seleccionar 5 tópicos aleatorios para esta sesión
    if "topicos_sesion" not in st.session_state:
        st.session_state.topicos_sesion = random.sample(topicos_disponibles, min(5, len(topicos_disponibles)))
    
    st.subheader("Sugerencias para ti:")
    for emoji_titulo, pregunta in st.session_state.topicos_sesion:
        if st.button(f"{emoji_titulo}", key=f"btn_{pregunta}"):
            st.session_state.pregunta_sugerida = pregunta
    
    st.markdown("---")
    st.caption("💡 Estos tópicos son aleatorios y cambian cada vez que recargas la página")

# --- ÁREA PRINCIPAL DE CHAT ---
# Inicialización de la sesión
if "messages" not in st.session_state:
    st.session_state.messages = []
if "first_message" not in st.session_state:
    st.session_state.first_message = True

# Mostrar mensaje inicial
if st.session_state.first_message:
    initial_message = "Hola! Soy tu asistente de Hot Wheels. Puedo ayudarte con información sobre modelos, rarezas, líneas, diseñadores e historia. ¿Qué quieres saber?"
    st.session_state.messages.append({"role": "assistant", "content": initial_message})
    st.session_state.first_message = False

# Mostrar historial de mensajes
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- MANEJO DE INPUT ---
# Si hay una pregunta sugerida, usarla
if "pregunta_sugerida" in st.session_state:
    prompt = st.session_state.pregunta_sugerida
    del st.session_state.pregunta_sugerida
else:
    prompt = st.chat_input("Escribe tu mensaje aquí...")

# Procesar respuesta
if prompt:
    # 1. Mostrar mensaje del usuario
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Agregar a historial (solo este mensaje, no el anterior)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Generar SOLO respuesta a esta pregunta (sin historial previo)
    with st.spinner('🚗 Buscando respuesta...'):
        respuesta_ia = generar_respuesta(prompt)
    
    # 3. Mostrar respuesta del asistente
    with st.chat_message("assistant"):
        st.markdown(respuesta_ia)
    
    # 4. Agregar respuesta al historial
    st.session_state.messages.append({"role": "assistant", "content": respuesta_ia})
    
    # Recargar para limpiar el input
    st.rerun()

# --- FOOTER ---
st.markdown("---")
st.caption("Hot Wheels Chatbot v1.0 | Asistente especializado en Hot Wheels")