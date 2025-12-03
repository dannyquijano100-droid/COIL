## AI Dependence Analysis – COIL Project

Data-driven insights on how students use AI tools in academics

Este proyecto analiza cómo estudiantes universitarios utilizan herramientas de Inteligencia Artificial (ChatGPT, Gemini, Copilot, etc.) en su vida académica.
A partir de un dataset real (Students.csv), se construye un AI Dependence Score, se aplica clustering K-Means, y se generan visualizaciones para identificar patrones de uso, confianza y percepción del impacto académico.

## Objetivos del proyecto

Limpiar y preparar el dataset.

Normalizar variables numéricas.

Construir un AI Dependence Score para medir dependencia.

Aplicar K-Means clustering para identificar grupos de estudiantes.

Generar visualizaciones que faciliten la interpretación de resultados.

## Estructura del repositorio

COIL/
│
├── dataAnalyzer.py      # Script principal con todo el análisis
├── Students.csv         # Dataset (cargarlo en Colab o en la raíz local)
└── README.md            # Este archivo

## Variables utilizadas

Variables numéricas

Daily_Usage_Hours

Trust_in_AI_Tools

Impact_on_Grades

Awareness_Level

Variables contextuales

Stream

Year_of_Study

AI_Tools_Used

Use_Cases

Do_Professors_Allow_Use

Preferred_AI_Tool

Device_Used

Internet_Access

## Cómo ejecutar el proyecto

Opción A: Google Colab

Sube el archivo Students.csv a Colab.

Sube dataAnalyzer.py o copia su contenido en una celda.

Ejecuta:

!python dataAnalyzer.py

Colab mostrará:

Info del dataset

Tablas resultantes

Los centros del clustering

Gráficos generados

## Opción B: Local (Windows / Mac / Linux)

Crear entorno

pip install pandas numpy matplotlib scikit-learn

Asegúrate de que Students.csv esté en la misma carpeta

Ejecutar:

python dataAnalyzer.py

## Resultados que genera el análisis

1. AI Dependence Score

Construido usando la normalización MinMax y el promedio de:

Daily Usage Hours

Trust in AI Tools

Awareness Level

El resultado está en una escala de 0 a 1.

2. Clustering K-Means (k=3)

El código clasifica a los estudiantes en:

Low dependence

Medium dependence

High dependence

Basado en:

Daily Usage Hours (scaled)

Trust in AI Tools (scaled)

Awareness Level (scaled)

Impact on Grades (scaled)

AI Dependence Score

3. Gráficos generados

El script produce:

Promedio del AI Dependence Score por cluster

Un gráfico de barras donde se identifican claramente los grupos.

Dispersión: Daily_Usage_Hours vs Impact_on_Grades

Cada punto está coloreado según su cluster ⇒ útil para interpretar impacto académico y hábitos de uso.

## Tabla resumen

Al final, se genera una tabla con los promedios por cluster:

Daily Usage Hours

Trust in AI Tools

Awareness Level

Impact on Grades

AI Dependence Score

Ideal para incluir en un informe o presentación COIL.
