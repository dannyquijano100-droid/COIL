# ============================================
# 0. Imports básicos
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

# Para que los gráficos se vean lindo en Colab
plt.style.use("default")
plt.rcParams["figure.figsize"] = (8, 5)


# ============================================
# 1. Cargar el dataset Students.csv
# (si ya lo subiste con files.upload(), solo asegúrate
#  de que el archivo se llama exactamente 'Students.csv')
# ============================================
df = pd.read_csv("Students.csv")

print("Shape:", df.shape)
print("Columnas:", df.columns.tolist())
display(df.head())


# ============================================
# 2. Seleccionar variables relevantes
# ============================================

cols_numeric = [
    "Daily_Usage_Hours",
    "Trust_in_AI_Tools",
    "Impact_on_Grades",
    "Awareness_Level",
]

cols_context = [
    "Stream",
    "Year_of_Study",
    "AI_Tools_Used",
    "Use_Cases",
    "Do_Professors_Allow_Use",
    "Preferred_AI_Tool",
    "Device_Used",
    "Internet_Access",
]

# Nos quedamos solo con filas que tienen completos los numéricos
df_num = df[cols_numeric].copy()
df_clean = df[cols_numeric + cols_context].dropna(subset=cols_numeric).copy()

print("\nShape después de limpieza numérica:", df_clean.shape)
display(df_clean.head())


# ============================================
# 3. Construir un AI Dependence Score
#    Idea: normalizar cada variable a [0, 1] y luego promediar
# ============================================

scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(df_clean[cols_numeric])

df_scaled = pd.DataFrame(
    scaled_values,
    columns=[f"{c}_scaled" for c in cols_numeric],
    index=df_clean.index
)

df_clean = pd.concat([df_clean, df_scaled], axis=1)

# Dependencia: horas + confianza + awareness
# (Impact_on_Grades lo podríamos incluir o solo usar para análisis,
#  aquí lo dejamos aparte para interpretar)
df_clean["AI_Dependence_Score"] = (
    df_clean["Daily_Usage_Hours_scaled"]
    + df_clean["Trust_in_AI_Tools_scaled"]
    + df_clean["Awareness_Level_scaled"]
) / 3.0

display(df_clean[cols_numeric + ["AI_Dependence_Score"]].head())


# ============================================
# 4. Clustering (K-Means) con k = 3
#    Usamos las variables numéricas + el score
# ============================================

features_for_clustering = [
    "Daily_Usage_Hours_scaled",
    "Trust_in_AI_Tools_scaled",
    "Awareness_Level_scaled",
    "Impact_on_Grades_scaled",  # creamos esta también
    "AI_Dependence_Score",
]

# Crear Impact_on_Grades_scaled para usarla también
df_clean["Impact_on_Grades_scaled"] = scaler.fit_transform(
    df_clean[["Impact_on_Grades"]]
)

X = df_clean[features_for_clustering].values

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean["cluster"] = kmeans.fit_predict(X)

print("\nCentroides del modelo K-Means:")
centers = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=features_for_clustering
)
display(centers)


# ============================================
# 5. Renombrar clusters según nivel de dependencia
#    (basado en la media del AI_Dependence_Score)
# ============================================

cluster_means = (
    df_clean.groupby("cluster")["AI_Dependence_Score"]
    .mean()
    .sort_values()
)
display(cluster_means)

# Ordenar de menor a mayor dependencia
ordered_clusters = cluster_means.index.tolist()

label_map = {}
label_map[ordered_clusters[0]] = "Low dependence"
label_map[ordered_clusters[1]] = "Medium dependence"
label_map[ordered_clusters[2]] = "High dependence"

df_clean["cluster_label"] = df_clean["cluster"].map(label_map)

print("\nMedia del AI_Dependence_Score por cluster:")
display(
    df_clean.groupby("cluster_label")["AI_Dependence_Score"]
    .agg(["mean", "std", "count"])
    .round(3)
)


# ============================================
# 6. Gráfico 1: AI_Dependence_Score por tipo de cluster
# ============================================

mean_scores = (
    df_clean.groupby("cluster_label")["AI_Dependence_Score"]
    .mean()
    .sort_values()
)

plt.figure()
mean_scores.plot(kind="bar")
plt.title("Average AI Dependence Score by Cluster")
plt.ylabel("AI Dependence Score (0–1)")
plt.xlabel("Cluster")
plt.tight_layout()
plt.show()


# ============================================
# 7. Gráfico 2: Daily_Usage_Hours vs Impact_on_Grades
#    coloreado por cluster
# ============================================

colors = {
    "Low dependence": "tab:blue",
    "Medium dependence": "tab:orange",
    "High dependence": "tab:red",
}

plt.figure()
for label, group in df_clean.groupby("cluster_label"):
    plt.scatter(
        group["Daily_Usage_Hours"],
        group["Impact_on_Grades"],
        alpha=0.5,
        label=label,
        c=colors[label]
    )

plt.xlabel("Daily Usage Hours (AI tools)")
plt.ylabel("Impact on Grades (-3 to +3)")
plt.title("Daily AI Usage vs Impact on Grades by Dependence Cluster")
plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================
# 8. Resumen tabular para el report
# ============================================

summary_table = (
    df_clean
    .groupby("cluster_label")[
        ["Daily_Usage_Hours", "Trust_in_AI_Tools",
         "Awareness_Level", "Impact_on_Grades",
         "AI_Dependence_Score"]
    ]
    .mean()
    .round(2)
    .sort_values("AI_Dependence_Score")
)

print("\nResumen de medias por cluster:")
display(summary_table)
