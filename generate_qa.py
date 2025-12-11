import csv, json
from pathlib import Path
csv_path = Path('hotwheels_data.csv')
qa_path = Path('qa_pairs.json')

# Load existing qa
if qa_path.exists():
    qa = json.loads(qa_path.read_text(encoding='utf-8')).get('qa', [])
else:
    qa = []
existing_questions = set([q['question'].strip().lower() for q in qa])

# Read CSV
rows = []
with open(csv_path, encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        rows.append(r)

# Helper to add QA if not exists
def add_qa(question, answer):
    key = question.strip().lower()
    if key in existing_questions:
        return False
    qa.append({'question': question, 'answer': answer})
    existing_questions.add(key)
    return True

# Generate QA for models
for r in rows:
    modelo = r.get('modelo','').strip()
    anio = r.get('anio','').strip()
    serie = r.get('serie','').strip()
    rareza = r.get('rareza','').strip()
    detalles = r.get('detalles','').strip()
    diseñador = r.get('diseñador','').strip()
    historia = r.get('historia','').strip()
    coleccion = r.get('coleccionabilidad','').strip()

    if not modelo:
        continue
    # Basic queries
    q1 = f"Dime del {modelo}"
    a1 = f"{modelo} ({anio}) — Serie: {serie}. Rareza: {rareza}. {historia} Coleccionabilidad: {coleccion} Diseñado por: {diseñador}. {detalles}"
    add_qa(q1, a1)

    q2 = f"¿Qué sabes del {modelo}?"
    add_qa(q2, a1)

    q3 = f"{modelo}"
    add_qa(q3, a1)

    q4 = f"¿Quién diseñó el {modelo}?"
    a4 = f"El {modelo} fue diseñado por {diseñador}."
    add_qa(q4, a4)

# Generate QA for designers
from collections import defaultdict
by_designer = defaultdict(list)
for r in rows:
    d = r.get('diseñador','').strip()
    m = r.get('modelo','').strip()
    if d and m:
        by_designer[d].append(m)

for d, models in by_designer.items():
    qd1 = f"Quién es {d}?"
    ad1 = f"{d} es un diseñador de Hot Wheels. Modelos asociados en mi base: {', '.join(models)}."
    add_qa(qd1, ad1)
    qd2 = f"¿Quién es {d}?"
    add_qa(qd2, ad1)

# Generate QA for rarezas y líneas únicas
unique_rarezas = set([r.get('rareza','').strip() for r in rows if r.get('rareza')])
for rare in unique_rarezas:
    if not rare: continue
    q = f"¿Qué significa {rare}?"
    a = f"{rare}: {rare} (información general)."
    add_qa(q, a)

unique_series = set([r.get('serie','').strip() for r in rows if r.get('serie')])
for s in unique_series:
    if not s: continue
    q = f"¿Qué es la línea {s}?"
    a = f"{s}: Línea de Hot Wheels. {s} suele incluir modelos con características específicas."
    add_qa(q, a)

# Save back
qa_path.write_text(json.dumps({'qa': qa}, ensure_ascii=False, indent=2), encoding='utf-8')
print('QA entries now:', len(qa))
