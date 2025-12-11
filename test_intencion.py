from chatbot_similarity import predecir_intencion_similarity

tests = [
    'adiós',
    'gracias',
    'hola',
    'dime del bone shaker',
    'qué es un treasure hunt',
    'hasta luego',
    'muchas gracias',
    'buenas noches'
]

for test in tests:
    intencion = predecir_intencion_similarity(test)
    print(f'"{test}" -> {intencion}')
