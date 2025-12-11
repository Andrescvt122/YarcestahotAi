import pandas as pd

df = pd.read_csv('hotwheels_data.csv')
print("Modelos en CSV:")
for idx, row in df.iterrows():
    modelo = str(row['modelo']).lower()
    modelo_norm = modelo.replace("'", "").replace('"', '')
    print(f"  {idx}: '{modelo}' -> '{modelo_norm}'")
