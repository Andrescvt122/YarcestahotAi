import pandas as pd

df = pd.read_csv('hotwheels_data.csv')
print("Columnas:", df.columns.tolist())
print("\nPrimera fila:")
print(df.iloc[0])
print("\nTodos los modelos:")
for idx, row in df.iterrows():
    print(f"  {row['modelo']}")
