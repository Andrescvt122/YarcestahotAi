# training_chatbot.py
# type: ignore

import json
import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- 1. CONFIGURACIÓN ---
MAX_SEQUENCE_LENGTH = 20
VOCAB_SIZE = 5000  # Aumentado para capturar más vocabulario
EPOCHS = 250  # Aumentado para mejor entrenamiento
BATCH_SIZE = 4

# --- 2. Cargar y Preparar Datos ---
# Usar el archivo expandido si existe, sino usar el original
try:
    with open('training_phrases_expanded.json', 'r', encoding='utf-8') as file:
        data = json.load(file)
except FileNotFoundError:
    with open('training_phrases.json', 'r', encoding='utf-8') as file:
        data = json.load(file)

training_sentences = []
training_labels = []
classes = []

for intent in data['intents']:
    tag = intent['tag']
    if tag not in classes:
        classes.append(tag)
    for pattern in intent['patterns']:
        training_sentences.append(pattern.lower())
        training_labels.append(tag)

print(f"Total de frases de entrenamiento: {len(training_sentences)}")
print(f"Clases (intenciones): {classes}")
print(f"Promedio de frases por clase: {len(training_sentences) / len(classes):.1f}\n")

# 3. Tokenizador y Padding
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(training_sentences)

training_sequences = tokenizer.texts_to_sequences(training_sentences)
padded_sequences = pad_sequences(training_sequences, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

# 4. Preparar Etiquetas (One-Hot Encoding)
label_to_index = {tag: i for i, tag in enumerate(classes)}
output_data = np.zeros((len(training_labels), len(classes)), dtype=int)

for i, label in enumerate(training_labels):
    output_data[i, label_to_index[label]] = 1

# 5. Construcción y Entrenamiento del Modelo
X = np.array(padded_sequences)
y = np.array(output_data)

model = Sequential([
    Dense(256, input_shape=(MAX_SEQUENCE_LENGTH,), activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(classes), activation='softmax') 
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print(f"Entrenando el modelo con {len(training_sentences)} frases...")
history = model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
print("¡Entrenamiento completado!")

# 6. Guardar Modelo, Tokenizer y Clases
model.save('hotwheels_intent_model.h5')
with open('tokenizer.pkl', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
with open('classes.pkl', 'wb') as handle:
    pickle.dump(classes, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("Modelo, Tokenizer y Clases guardados con exito.")