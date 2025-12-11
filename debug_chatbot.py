#!/usr/bin/env python3
# type: ignore

import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Intentar cargar recursos
print("=" * 60)
print("DIAGNOSTICO DEL CHATBOT")
print("=" * 60)

try:
    print("\n[OK] Cargando CSV...")
    df = pd.read_csv('hotwheels_data.csv')
    print(f"   - DataFrame cargado: {len(df)} filas")
    print(f"   - Columnas: {list(df.columns)}")
except Exception as e:
    print(f"   [ERROR] {e}")

try:
    print("\n[OK] Cargando modelo Keras...")
    modelo = load_model('hotwheels_intent_model.h5')
    print(f"   - Modelo cargado exitosamente")
except Exception as e:
    print(f"   [ERROR] {e}")

try:
    print("\n[OK] Cargando tokenizer...")
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    print(f"   - Tokenizer cargado (vocab: {len(tokenizer.word_index)} palabras)")
except Exception as e:
    print(f"   [ERROR] {e}")

try:
    print("\n[OK] Cargando intenciones...")
    with open('classes.pkl', 'rb') as f:
        clases = pickle.load(f)
    print(f"   - Intenciones encontradas: {clases}")
    print(f"   - Total de clases: {len(clases)}")
except Exception as e:
    print(f"   [ERROR] {e}")

# Pruebas de prediccion
print("\n" + "=" * 60)
print("PRUEBAS DE PREDICCION")
print("=" * 60)

test_inputs = [
    "hola",
    "busca un modelo de hot wheels",
    "que es un treasure hunt",
    "dime sobre las lineas de coleccion",
    "adios",
]

for test in test_inputs:
    try:
        secuencia = tokenizer.texts_to_sequences([test])
        padded = pad_sequences(secuencia, maxlen=20, padding='post', truncating='post')
        prediccion = modelo.predict(padded, verbose=0)[0]
        idx = np.argmax(prediccion)
        confianza = prediccion[idx]
        intencion = clases[idx] if idx < len(clases) else "INDICE FUERA DE RANGO"
        print(f"\nEntrada: '{test}'")
        print(f"  Intencion detectada: {intencion}")
        print(f"  Confianza: {confianza:.2%}")
    except Exception as e:
        print(f"\n[ERROR] en '{test}': {e}")
