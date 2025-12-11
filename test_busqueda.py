from chatbot_similarity import buscar_hotwheel

tests = ['bone shaker', 'camaro', 'supra', 'skyline', 'mercury', 'twin mill', 'beetle', 'datsun', 'porsche', 'ford f150']

for test in tests:
    result = buscar_hotwheel(test)
    if result is not None:
        print(f'[OK] "{test}" -> {result["modelo"]}')
    else:
        print(f'[NO] "{test}" -> No encontrado')
