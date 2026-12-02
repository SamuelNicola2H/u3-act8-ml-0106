
# =====================================================
# EJERCICIO No 44: Segmentación de clientes bancarios para tarjetas de crédito
# Samuel Nicola NC 0106
# =====================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 1. CREAR DICCIONARIO DE CLIENTES BANCARIOS
datos_banco = {
    "Cuenta_ID": [f"BNK-{i:03d}" for i in range(1, 13)],
    "Ingreso_Mensual": [800, 950, 850, 900, 8500, 9500, 9000, 10500, 3200, 3500, 3000, 3800],
    "Score_Crediticio": [520, 550, 510, 540, 810, 840, 825, 850, 690, 710, 680, 720],
    "Tarjeta_Sugerida": ["Garantizada", "Básica", "Garantizada", "Básica", "Black / Infinite", "Platinum", "Black / Infinite", "Platinum", "Oro", "Clásica Plus", "Oro", "Clásica Plus"]
}

# 2. CREAR LA CARPETA DATOS SI NO EXISTE
os.makedirs("datos", exist_ok=True)

# 3. CREAR DATAFRAME
df = pd.DataFrame(datos_banco)

df.to_csv("datos/clientes_bancarios.csv", index=False)

print("--- DATOS ORIGINALES DE CLIENTES BANCARIOS ---")
print(df.head(6))

# 4. SELECCIONAR VARIABLES NUMÉRICAS PARA EL MODELO
X = df[["Ingreso_Mensual", "Score_Crediticio"]]

# 5. ESTANDARIZAR LOS DATOS
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 6. DEFINIR 3 GRUPOS DE CLIENTES
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# 7. ENTRENAR EL MODELO Y ASIGNAR SEGMENTOS
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CLIENTES BANCARIOS AGRUPADOS POR EL MODELO ---")
print(df[["Cuenta_ID", "Ingreso_Mensual", "Score_Crediticio", "Segmento"]])

# 8. CATÁLOGO DE RECOMENDACIONES BANCARIAS
catalogo_recomendaciones = {
    0: "Tarjetas Garantizadas y Básicas",
    1: "Tarjetas Black / Infinite y Platinum",
    2: "Tarjetas Oro y Clásica Plus"
}

# 9. ASIGNAR RECOMENDACIONES SEGÚN EL SEGMENTO
df["Recomendacion_Bancaria"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN DE TARJETAS ACTIVO ---")

for _, fila in df.iterrows():
    print(f"Cliente {fila['Cuenta_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Recomendacion_Bancaria']}")

# 10. GUARDAR RESULTADOS
df.to_csv("datos/clientes_bancarios_segmentados.csv", index=False)

# 11. GRÁFICA DE SEGMENTACIÓN DE CLIENTES
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Ingreso_Mensual",
    y="Score_Crediticio",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Clientes Bancarios para Tarjetas de Crédito", fontsize=14)
plt.xlabel("Ingreso Mensual ($ USD)", fontsize=11)
plt.ylabel("Score Crediticio", fontsize=11)
plt.legend(title="Grupo de Clientes")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 12. MOSTRAR RESULTADO FINAL
print("\n--- RESULTADO FINAL DEL EJERCICIO No. 44 ---")
print(df)

print("Samuel Nicola NC 0106")