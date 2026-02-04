# 🌍 Country Clustering Project - Documentación Completa

## 📋 Tabla de Contenidos
1. [Descripción del Proyecto](#descripción-del-proyecto)
2. [Inicio Rápido](#-inicio-rápido)
3. [Dataset](#-dataset)
4. [Estructura del Proyecto](#-estructura-del-proyecto)
5. [Instalación](#️-instalación)
6. [Funcionalidades](#-funcionalidades)
7. [Tecnologías Utilizadas](#-tecnologías-utilizadas)
8. [Algoritmo K-Means](#-algoritmo-k-means)
9. [Visualizaciones y Resultados](#-visualizaciones-y-resultados)
10. [Recursos Adicionales](#-recursos-adicionales)
11. [Autor](#-autor)
12. [Conclusión](#-conclusión)

---

## Descripción del Proyecto

Este proyecto utiliza técnicas de **Machine Learning** para realizar clustering (agrupamiento) de países basándose en sus características socioeconómicas y de salud. El objetivo es identificar grupos de países con perfiles similares para facilitar análisis comparativos y la toma de decisiones.

### Objetivo Principal
Identificar grupos de países con perfiles socioeconómicos similares mediante el algoritmo **K-Means**, facilitando análisis comparativos entre naciones.

---

## 🚀 Inicio Rápido

### Opción 1: Script Unificado (Más Fácil) ⭐
```bash
cd Country_Clustering
./run.sh
```

### Opción 2: Comando Directo
```bash
cd Country_Clustering
python3 -m streamlit run App.py
```

### Opción 3: Con Entorno Virtual
```bash
cd Country_Clustering
source .venv/bin/activate
python3 -m streamlit run App.py
```

### Opción 4: Jupyter Notebook (Análisis Interactivo)
```bash
cd Country_Clustering
python3 -m jupyter notebook Country_Clustering_Analysis.ipynb
```

**💡 Nota:** El script `run.sh` verifica automáticamente las dependencias, activa el entorno virtual si existe, y ejecuta la aplicación.

**La aplicación se abrirá en:** `http://localhost:8501`

---

## 📊 Dataset

El dataset **Country-data.csv** contiene información de **167 países** con las siguientes características:

| Variable | Descripción | Tipo |
|----------|-------------|------|
| **country** | Nombre del país | Texto |
| **child_mort** | Mortalidad infantil (por cada 1000 nacimientos) | Numérico |
| **exports** | Exportaciones de bienes y servicios (% del PIB) | Numérico |
| **health** | Gasto total en salud (% del PIB) | Numérico |
| **imports** | Importaciones de bienes y servicios (% del PIB) | Numérico |
| **income** | Ingreso neto per cápita | Numérico |
| **inflation** | Tasa de inflación anual (%) | Numérico |
| **life_expec** | Esperanza de vida (años) | Numérico |
| **total_fer** | Tasa de fertilidad (nacimientos por mujer) | Numérico |
| **gdpp** | PIB per cápita (USD) | Numérico |

**Total:** 167 registros × 10 columnas (9 variables numéricas para clustering)

---

## 📁 Estructura del Proyecto

```
Country_Clustering/
│
├── .venv/                              # Entorno virtual Python
├── .gitignore                          # Archivos ignorados por Git
│
├── data/
│   └── Country-data.csv                # Dataset de países (167 países)
│
├── images/                             # 📊 Gráficas del análisis
│   ├── elbow_method.png                # Método del codo (K óptimo)
│   ├── cluster_distribution.png        # Distribución de países
│   ├── scatter_gdpp_life.png          # PIB vs Esperanza de vida
│   └── heatmap_features.png           # Heatmap de características
│
├── App.py                              # 🌟 Aplicación Streamlit v2.0
├── functions.py                        # Funciones de análisis y clustering
├── Country_Clustering_Analysis.ipynb   # Notebook Jupyter 
├── requirements.txt                    # Dependencias Python
├── run.sh                              # ⚡ Script de ejecución 
├── README.md                           # Esta documentación

```

---

## 🛠️ Instalación

### Requisitos Previos
- Python 3.10 o superior
- pip (gestor de paquetes de Python)

### Paso 1: Crear Entorno Virtual (si no existe)
```bash
python3 -m venv .venv
```

### Paso 2: Activar Entorno Virtual
```bash
# En macOS/Linux
source .venv/bin/activate

# En Windows
.venv\Scripts\activate
```

### Paso 3: Instalar Dependencias
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Paso 4: Verificar Instalación
```bash
python -c "import streamlit, pandas, sklearn; print('✅ Instalación exitosa')"
```

### Paso 5: Ejecutar la Aplicación
```bash
streamlit run App.py
```

---

## 🎯 Funcionalidades

La aplicación web cuenta con **4 secciones principales**:

### 1. 🏠 Página Principal
- Introducción al proyecto
- Descripción de las variables del dataset
- Metodología de clustering explicada
- Objetivos del análisis

### 2. 🔍 Explorar Datos
- **Visualización del dataset completo** con clusters asignados
- **Distribución de países por cluster** (tabla y gráfico)
- **Filtro interactivo** por cluster específico
- **Estadísticas básicas** por grupo
- Tabla completa navegable

### 3. 📊 Analizar Datos
- **Reporte de profiling automático** (YData Profiling)
  - Estadísticas descriptivas completas
  - Matriz de correlación entre variables
  - Análisis de valores nulos
  - Distribuciones de variables
  - Detección de valores atípicos
- **Análisis básico alternativo** (si profiling falla)

### 4. 🎯 Clusters de Países
- **Método del codo** para determinar número óptimo de clusters
- **Visualización del punto óptimo** detectado automáticamente
- **Pairplot interactivo** con características clave coloreadas por cluster
- **Heatmap** de características promedio por cluster
- **Comparación interactiva** de variables entre clusters (selector dinámico)
- **Lista expandible** de países por cada cluster
- **Gráficos de barras** comparativos entre grupos

---

## 🔧 Tecnologías Utilizadas

### Core Data Science
- **NumPy** >= 1.21.0 - Computación numérica
- **Pandas** >= 2.0.0 - Manipulación de datos
- **SciPy** >= 1.11.0 - Computación científica

### Machine Learning
- **Scikit-learn** >= 1.3.0 - Algoritmo K-Means
- **Kneed** >= 0.8.5 - Detección automática del codo
- **Statsmodels** >= 0.14.0 - Modelos estadísticos

### Visualización
- **Matplotlib** >= 3.7.0 - Gráficos base
- **Seaborn** >= 0.13.0 - Visualizaciones estadísticas
- **Plotly** >= 5.18.0 - Gráficos interactivos

### Web Framework
- **Streamlit** >= 1.28.0 - Aplicación web interactiva
- **streamlit-option-menu** >= 0.3.6 - Menú de navegación

### Data Profiling
- **streamlit-pandas-profiling** >= 0.1.3 - Integración con Streamlit

### Notebooks
- **Jupyter** - Entorno de notebooks

---

## 🧮 Algoritmo K-Means

### Metodología Implementada

#### 1. Preprocesamiento de Datos
```python
# Selección de características numéricas
X = df.select_dtypes(include=['float64', 'int64']).values

# Normalización con StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

#### 2. Método del Codo (Elbow Method)
```python
# Calcular WCSS para diferentes valores de k
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
```

#### 3. Detección Automática del Punto Óptimo
```python
# Usar KneeLocator para encontrar el codo
kneedle = KneeLocator(range(1, 11), wcss, 
                      curve='convex', 
                      direction='decreasing')
optimal_k = kneedle.elbow if kneedle.elbow else 3
```

#### 4. Clustering Final
```python
# Entrenar modelo con k óptimo
kmeans_final = KMeans(n_clusters=optimal_k, 
                      init='k-means++', 
                      random_state=42)
clusters = kmeans_final.fit_predict(X_scaled)
```

### Características del Algoritmo
- ✅ **Inicialización**: K-Means++ para mejor convergencia
- ✅ **Normalización**: StandardScaler para escalar todas las variables
- ✅ **Determinación de K**: Automática mediante método del codo
- ✅ **Random State**: 42 para reproducibilidad
- ✅ **Variables**: 9 características socioeconómicas

### Interpretación de Clusters Típicos
- **Cluster 0**: Países desarrollados (alto income, alto gdpp, alta life_expec, baja child_mort)
- **Cluster 1**: Países en desarrollo (valores medios en todas las variables)
- **Cluster 2**: Países subdesarrollados (bajo income, baja life_expec, alta child_mort)

---

## 📊 Visualizaciones y Resultados

### 1. Método del Codo - Determinación del K Óptimo

![Metodo del Codo](images/elbow_method.png)

**Explicación:** Esta gráfica muestra el **método del codo (Elbow Method)** que nos ayuda a determinar el número óptimo de clusters. El eje X representa el número de clusters (k) y el eje Y el error total (WCSS - Within-Cluster Sum of Squares).

**Interpretación:**
- 📉 La línea azul muestra cómo disminuye el error al aumentar el número de clusters
- 🔴 La línea vertical roja marca el punto óptimo detectado automáticamente: **4 clusters**
- 💡 El "codo" es donde la reducción del error empieza a ser menos significativa
- ✅ Usar 4 clusters proporciona un buen balance entre precisión y simplicidad

---

### 2. Distribución de Países por Cluster

![Distribucion de Paises](images/cluster_distribution.png)

**Explicación:** Gráfico de barras que muestra cuántos países pertenecen a cada cluster identificado.

**Interpretación:**
- **Cluster 0**: 32 países (19.2%)
- **Cluster 1**: 47 países (28.1%)
- **Cluster 2**: 85 países (50.9%)
- **Cluster 3**: 3 países (1.8%)

**Análisis:**
- 📊 El Cluster 2 es el más grande, conteniendo más de la mitad de los países
- 🎯 El Cluster 3 es muy exclusivo, con solo 3 países que tienen características únicas
- ⚖️ La distribución refleja la diversidad socioeconómica global

---

### 3. Clusters por PIB per cápita vs Esperanza de Vida

![Scatter Plot GDPP vs Life Expectancy](images/scatter_gdpp_life.png)

**Explicación:** Gráfico de dispersión que relaciona dos variables clave: el PIB per cápita y la esperanza de vida. Cada punto representa un país, coloreado según su cluster.

**Interpretación:**
- 🔵 **Cluster 0**: Países con alto PIB (>$30,000) y alta esperanza de vida (>75 años)
  - Ejemplos típicos: Países nórdicos, EE.UU., Australia
- 🟢 **Cluster 1**: Países con PIB medio y esperanza de vida media-alta
  - Ejemplos típicos: Países de Europa del Este, América Latina desarrollada
- 🟡 **Cluster 2**: Países con bajo PIB (<$10,000) y esperanza de vida baja-media
  - Ejemplos típicos: Países africanos, Asia del Sur
- 🔴 **Cluster 3**: Países atípicos con características excepcionales
  - Ejemplos típicos: Países petroleros con alto PIB pero indicadores sociales variados

**Correlación Observable:** Se aprecia una clara relación positiva entre PIB per cápita y esperanza de vida, confirmando que el desarrollo económico está relacionado con mejores condiciones de salud.

---

### 4. Perfil de Características Promedio por Cluster

![Heatmap de Características](images/heatmap_features.png)

**Explicación:** Mapa de calor que muestra los valores promedio de todas las variables para cada cluster. Los colores indican la magnitud: 
- 🟢 **Verde**: Valores altos
- 🟡 **Amarillo**: Valores medios
- 🔴 **Rojo**: Valores bajos

**Interpretación por Cluster:**

| Variable | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
|----------|-----------|-----------|-----------|-----------|
| **child_mort** | 🟢 Muy bajo | 🟡 Bajo-Medio | 🔴 Alto | 🟡 Medio |
| **exports** | 🟡 Medio | 🟢 Alto | 🟡 Medio | 🟢 Muy alto |
| **health** | 🟢 Alto | 🟡 Medio | 🔴 Bajo | 🟢 Alto |
| **imports** | 🟡 Medio | 🟢 Alto | 🟡 Medio | 🟢 Muy alto |
| **income** | 🟢 Muy alto | 🟡 Medio | 🔴 Muy bajo | 🟢 Alto |
| **inflation** | 🟢 Bajo | 🟡 Medio | 🔴 Alto | 🟡 Medio |
| **life_expec** | 🟢 Alta | 🟡 Media-Alta | 🔴 Baja | 🟡 Media |
| **total_fer** | 🟢 Baja | 🟡 Media | 🔴 Alta | 🟡 Media |
| **gdpp** | 🟢 Muy alto | 🟡 Medio | 🔴 Muy bajo | 🟢 Alto |

**Conclusiones:**
- 🌟 **Cluster 0** representa países altamente desarrollados con excelentes indicadores de salud y economía
- 🌍 **Cluster 1** agrupa países en desarrollo con indicadores equilibrados
- ⚠️ **Cluster 2** incluye países con desafíos significativos en salud y desarrollo
- 💎 **Cluster 3** contiene países con economías basadas en recursos naturales (altos exports/imports)

---

## 📚 Recursos Adicionales

### Archivos de Aprendizaje
- **Country_Clustering_Analysis.ipynb**: Análisis paso a paso con explicaciones
- **functions.py**: Código comentado con la implementación
- **App.py**: Estructura de la aplicación web

### Conceptos Cubiertos
- ✅ Machine Learning: Clustering no supervisado
- ✅ Algoritmo K-Means: Funcionamiento y parámetros
- ✅ Normalización de datos: StandardScaler
- ✅ Método del codo: Selección óptima de K
- ✅ Análisis exploratorio de datos (EDA)
- ✅ Visualización de datos multidimensionales
- ✅ Desarrollo de aplicaciones web con Streamlit
- ✅ Gestión de entornos virtuales
- ✅ Documentación de proyectos

---

## 👨‍💻 Autor

Samuel Sanchez Heredia

---

## 🎉 Conclusión

El proyecto **Country Clustering** es una aplicación completa de Machine Learning que:

- 🌍 Agrupa 167 países según 9 variables socioeconómicas
- 📊 Proporciona visualizaciones interactivas y análisis detallados
- 🎓 Sirve como herramienta educativa para aprender clustering
- 💻 Ofrece una interfaz web profesional y fácil de usar
- 🚀 Está listo para usar, expandir y personalizar

**Para comenzar tu análisis:**
```bash
./run.sh
```

---

**¡Disfruta del análisis de clustering de países!** 🌍📊🚀

---

*Última actualización: Enero 2026*
