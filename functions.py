import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from kneed import KneeLocator
import seaborn as sns
import matplotlib.pyplot as plt

# Cargar datos
df = pd.read_csv("./data/Country-data.csv")

# Seleccionar características numéricas para Country_Clustering
# Excluimos la columna 'country' que es categórica
numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
X = df[numerical_columns].values

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Método del codo para determinar el número óptimo de clusters
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Encontrar el punto del codo automáticamente
kneedle = KneeLocator(range(1, 11), wcss, curve='convex', direction='decreasing')
elbow_point = kneedle.elbow if kneedle.elbow else 3  # Default a 3 si no se encuentra

# Entrenar el modelo final con el número óptimo de clusters
kmeansmodel = KMeans(n_clusters=elbow_point, init='k-means++', random_state=42, n_init=10)
y_kmeans = kmeansmodel.fit_predict(X_scaled)

# Agregar las etiquetas de cluster al dataframe
df_with_clusters = df.copy()
df_with_clusters['Cluster'] = y_kmeans


@st.cache_resource
def load_data():
    """Función para cargar y procesar los datos con cache"""
    df = pd.read_csv("./data/Country-data.csv")
    numerical_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    X = df[numerical_columns].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    kneedle = KneeLocator(range(1, 11), wcss, curve='convex', direction='decreasing')
    elbow_point = kneedle.elbow if kneedle.elbow else 3

    kmeansmodel = KMeans(n_clusters=elbow_point, init='k-means++', random_state=42, n_init=10)
    y_kmeans = kmeansmodel.fit_predict(X_scaled)

    df_result = df.copy()
    df_result['Cluster'] = y_kmeans

    return df_result, wcss, elbow_point


df_clustered, wcss_values, optimal_clusters = load_data()


def Main_page():
    """Página principal con información del proyecto - Diseño mejorado"""

    # Hero section con diseño atractivo y colores mejorados
    st.markdown("""
    <div style='background: linear-gradient(135deg, #5E35B1 0%, #512DA8 100%); 
                padding: 3rem 2rem; border-radius: 20px; margin-bottom: 2rem; 
                box-shadow: 0 10px 30px rgba(94, 53, 177, 0.4);'>
        <h1 style='color: white; text-align: center; font-size: 2.5rem; margin-bottom: 1rem; 
                   text-shadow: 0 2px 4px rgba(0,0,0,0.2); font-weight: 800;'>
            🌍 Análisis de Clustering de Países
        </h1>
        <p style='color: white; text-align: center; font-size: 1.2rem; max-width: 800px; 
                  margin: 0 auto; text-shadow: 0 1px 2px rgba(0,0,0,0.1); font-weight: 500;'>
            Descubre patrones ocultos en datos socioeconómicos mundiales utilizando 
            técnicas avanzadas de Machine Learning
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Métricas clave en columnas
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🌐 Países Analizados",
            value="167",
            delta="Datos globales"
        )

    with col2:
        st.metric(
            label="📊 Variables",
            value="9",
            delta="Indicadores clave"
        )

    with col3:
        st.metric(
            label="🎯 Clusters",
            value=f"{optimal_clusters}",
            delta="Óptimo detectado"
        )

    with col4:
        st.metric(
            label="🤖 Algoritmo",
            value="K-Means",
            delta="ML supervisado"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Variables analizadas en formato moderno
    st.markdown("### 📈 Variables Socioeconómicas Analizadas")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class='info-card'>
            <h4 style='color: #0D47A1; margin-top: 0; font-weight: 700;'>👶 Salud y Demografía</h4>
            <ul style='line-height: 2; color: #424242;'>
                <li><strong>Mortalidad Infantil</strong> - Tasa de mortalidad antes de los 5 años</li>
                <li><strong>Esperanza de Vida</strong> - Años promedio de vida</li>
                <li><strong>Fertilidad Total</strong> - Hijos por mujer</li>
                <li><strong>Salud</strong> - Gasto en salud (% del GDP)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='info-card'>
            <h4 style='color: #00695C; margin-top: 0; font-weight: 700;'>💰 Economía y Comercio</h4>
            <ul style='line-height: 2; color: #424242;'>
                <li><strong>GDP per Cápita</strong> - Producto interno bruto por persona</li>
                <li><strong>Ingresos</strong> - Ingresos netos per cápita</li>
                <li><strong>Exportaciones</strong> - Porcentaje del GDP</li>
                <li><strong>Importaciones</strong> - Porcentaje del GDP</li>
                <li><strong>Inflación</strong> - Tasa anual de inflación</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Metodología con tabs
    st.markdown("### 🔬 Metodología y Proceso")

    tab1, tab2, tab3 = st.tabs(["📊 Preprocesamiento", "🤖 Algoritmo K-Means", "🎯 Validación"])

    with tab1:
        st.markdown("""
        <div class='info-card'>
            <h4 style='color: #0D47A1; font-weight: 700;'>1️⃣ Normalización de Datos</h4>
            <p style='color: #424242;'>Utilizamos <strong>StandardScaler</strong> para normalizar todas las variables a la misma escala:</p>
            <code style='background: #F5F5F5; padding: 0.3rem 0.6rem; border-radius: 4px; color: #D32F2F;'>z = (x - μ) / σ</code>
            <p style='margin-top: 1rem; color: #424242;'>Esto asegura que ninguna variable domine el análisis por tener una escala mayor.</p>
            <h4 style='margin-top: 2rem; color: #0D47A1; font-weight: 700;'>2️⃣ Selección de Características</h4>
            <p style='color: #424242;'>Se incluyen únicamente las <strong>9 variables numéricas</strong> que representan 
            indicadores socioeconómicos significativos.</p>
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("""
        <div class='info-card'>
            <h4 style='color: #0D47A1; font-weight: 700;'>🎯 K-Means Clustering</h4>
            <p style='color: #424242;'>Algoritmo de aprendizaje no supervisado que agrupa datos similares:</p>
            <ol style='line-height: 2; color: #424242;'>
                <li>Inicialización: <code style='background: #F5F5F5; padding: 0.2rem 0.4rem; border-radius: 3px; color: #D32F2F;'>k-means++</code> para centroides óptimos</li>
                <li>Asignación: Cada país se asigna al centroide más cercano</li>
                <li>Actualización: Se recalculan los centroides</li>
                <li>Iteración: Repite hasta convergencia</li>
            </ol>
            <p style='margin-top: 1rem; padding: 1rem; background: #E3F2FD; border-radius: 10px; color: #0D47A1;'>
                💡 <strong>Ventaja:</strong> Identifica automáticamente patrones y agrupa países 
                con características socioeconómicas similares sin necesidad de etiquetas previas.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        st.markdown("""
        <div class='info-card'>
            <h4 style='color: #0D47A1; font-weight: 700;'>📏 Método del Codo (Elbow Method)</h4>
            <p style='color: #424242;'>Determina el número óptimo de clusters analizando la métrica WCSS 
            (Within-Cluster Sum of Squares):</p>
            <ul style='line-height: 2; color: #424242;'>
                <li>Se prueban diferentes valores de K (1-10 clusters)</li>
                <li>Se calcula el WCSS para cada K</li>
                <li>Se identifica el "codo" donde el WCSS deja de disminuir significativamente</li>
                <li>Se utiliza la librería <code style='background: #F5F5F5; padding: 0.2rem 0.4rem; border-radius: 3px; color: #D32F2F;'>kneed</code> para detección automática</li>
            </ul>
            <p style='margin-top: 1rem; padding: 1rem; background: #E8F5E9; border-radius: 10px; color: #1B5E20;'>
                ✅ <strong>Resultado:</strong> El número óptimo detectado es <strong>{}</strong> clusters
            </p>
        </div>
        """.format(optimal_clusters), unsafe_allow_html=True)

    # Objetivos y aplicaciones
    st.markdown("### 🎯 Objetivos y Aplicaciones")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #C2185B 0%, #E91E63 100%); 
                    border-radius: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.2);'>
            <div style='font-size: 3rem; margin-bottom: 1rem;'>🔍</div>
            <h4 style='color: white; margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.3);'>
                Descubrimiento de Patrones
            </h4>
            <p style='color: white; font-size: 0.95rem; margin-top: 0.5rem; font-weight: 500; 
                      text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                Identificar grupos de países con perfiles socioeconómicos similares
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #1565C0 0%, #1E88E5 100%); 
                    border-radius: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.2);'>
            <div style='font-size: 3rem; margin-bottom: 1rem;'>📊</div>
            <h4 style='color: white; margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.3);'>
                Análisis Comparativo
            </h4>
            <p style='color: white; font-size: 0.95rem; margin-top: 0.5rem; font-weight: 500;
                      text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                Facilitar comparaciones entre naciones con características similares
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style='text-align: center; padding: 2rem; background: linear-gradient(135deg, #00695C 0%, #00897B 100%); 
                    border-radius: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.2);'>
            <div style='font-size: 3rem; margin-bottom: 1rem;'>💡</div>
            <h4 style='color: white; margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.3);'>
                Toma de Decisiones
            </h4>
            <p style='color: white; font-size: 0.95rem; margin-top: 0.5rem; font-weight: 500;
                      text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                Apoyar políticas públicas y estrategias de desarrollo internacional
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Stack tecnológico
    st.markdown("### 🛠️ Stack Tecnológico")

    tech_col1, tech_col2 = st.columns([2, 1])

    with tech_col1:
        st.markdown("""
        <div class='info-card'>
            <div style='display: flex; flex-wrap: wrap; gap: 10px;'>
                <span style='background: #1565C0; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    🐍 Python 3.10+
                </span>
                <span style='background: #D32F2F; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    🚀 Streamlit
                </span>
                <span style='background: #E65100; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    🤖 Scikit-learn
                </span>
                <span style='background: #4A148C; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    📊 Pandas
                </span>
                <span style='background: #01579B; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    📈 Seaborn
                </span>
                <span style='background: #004D40; color: white; padding: 8px 16px; border-radius: 20px; font-weight: 700;
                             text-shadow: 0 1px 2px rgba(0,0,0,0.2);'>
                    📉 Matplotlib
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tech_col2:
        if st.button("📖 Ver Documentación", use_container_width=True):
            st.info("📄 Consulta el archivo README.md para más información")

    # Footer con call-to-action mejorado
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; padding: 2.5rem; background: linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%); 
                border-radius: 20px; box-shadow: 0 10px 30px rgba(94, 53, 177, 0.4);'>
        <h3 style='color: white; margin-top: 0; font-size: 2rem; font-weight: 800; 
                   text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
            🚀 ¡Comienza tu Análisis!
        </h3>
        <p style='color: white; font-size: 1.15rem; font-weight: 500; 
                  text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
            Explora los datos, visualiza los clusters y descubre patrones fascinantes en los datos mundiales
        </p>
        <p style='color: #FFE082; font-weight: 700; margin-top: 1.5rem; font-size: 1.05rem;
                  text-shadow: 0 1px 3px rgba(0,0,0,0.2);'>
            👉 Usa el menú lateral para navegar entre las diferentes secciones
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Mostrar imagen si existe
    import os
    if os.path.exists("./images/Country_Clustering.png"):
        st.markdown("<br>", unsafe_allow_html=True)
        st.image("./images/Country_Clustering.png", caption="Visualización de Clustering", use_column_width=True)


def show_dataframe():
    """Mostrar el dataframe con los clusters asignados - Versión mejorada"""

    # Header con diseño atractivo
    st.markdown("""
    <div style='background: linear-gradient(135deg, #1E88E5 0%, #00897B 100%); 
                padding: 2rem; border-radius: 15px; margin-bottom: 2rem; box-shadow: 0 4px 8px rgba(0,0,0,0.15);'>
        <h2 style='color: white; margin: 0; font-weight: 800; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
            📊 Explorador de Datos - Países Clusteados
        </h2>
        <p style='color: white; margin-top: 0.5rem; font-weight: 500; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
            Visualiza y filtra los datos de países agrupados por similitud socioeconómica
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Métricas principales en cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%); 
                    padding: 1.5rem; border-radius: 15px; text-align: center; color: white;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
            <div style='font-size: 2.5rem; font-weight: bold; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
            <div style='font-size: 0.95rem; margin-top: 0.5rem; font-weight: 600; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                🌐 Total Países
            </div>
        </div>
        """.format(len(df_clustered)), unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #E91E63 0%, #F06292 100%); 
                    padding: 1.5rem; border-radius: 15px; text-align: center; color: white;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
            <div style='font-size: 2.5rem; font-weight: bold; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
            <div style='font-size: 0.95rem; margin-top: 0.5rem; font-weight: 600; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                🎯 Clusters
            </div>
        </div>
        """.format(optimal_clusters), unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1E88E5 0%, #42A5F5 100%); 
                    padding: 1.5rem; border-radius: 15px; text-align: center; color: white;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
            <div style='font-size: 2.5rem; font-weight: bold; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
            <div style='font-size: 0.95rem; margin-top: 0.5rem; font-weight: 600; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                📊 Variables
            </div>
        </div>
        """.format(len(df_clustered.columns) - 2), unsafe_allow_html=True)

    cluster_counts = df_clustered['Cluster'].value_counts().sort_index()
    avg_size = int(cluster_counts.mean())

    with col4:
        st.markdown("""
        <div style='background: linear-gradient(135deg, #00897B 0%, #26A69A 100%); 
                    padding: 1.5rem; border-radius: 15px; text-align: center; color: white;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
            <div style='font-size: 2.5rem; font-weight: bold; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
            <div style='font-size: 0.95rem; margin-top: 0.5rem; font-weight: 600; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                📈 Promedio/Cluster
            </div>
        </div>
        """.format(avg_size), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tabs para organizar mejor la información
    tab1, tab2, tab3 = st.tabs(["📋 Tabla de Datos", "📊 Distribución de Clusters", "🔍 Búsqueda Avanzada"])

    with tab1:
        st.markdown("#### 🗂️ Dataset Completo con Clusters")

        # Opciones de visualización
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info("💡 **Tip:** Puedes ordenar las columnas haciendo clic en sus encabezados")
        with col2:
            show_stats = st.checkbox("Mostrar estadísticas", value=False)

        # Mostrar dataframe
        st.dataframe(
            df_clustered.style.background_gradient(subset=['Cluster'], cmap='viridis'),
            use_container_width=True,
            height=500
        )

        # Estadísticas opcionales
        if show_stats:
            st.markdown("##### 📈 Estadísticas Descriptivas")
            st.dataframe(df_clustered.describe().round(2))

        # Botón de descarga
        csv = df_clustered.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Descargar datos CSV",
            data=csv,
            file_name='country_clusters.csv',
            mime='text/csv',
            use_container_width=True
        )

    with tab2:
        st.markdown("#### 📊 Análisis de Distribución")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("##### 🎯 Conteo por Cluster")

            # Crear tabla estilizada con colores variados
            colors_list = [
                'linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%)',
                'linear-gradient(135deg, #E91E63 0%, #F06292 100%)',
                'linear-gradient(135deg, #1E88E5 0%, #42A5F5 100%)',
                'linear-gradient(135deg, #00897B 0%, #26A69A 100%)',
                'linear-gradient(135deg, #FB8C00 0%, #FFB74D 100%)',
            ]

            for idx, cluster_id in enumerate(sorted(df_clustered['Cluster'].unique())):
                count = cluster_counts[cluster_id]
                percentage = (count / len(df_clustered)) * 100
                color = colors_list[idx % len(colors_list)]

                st.markdown(f"""
                <div style='background: {color}; 
                            padding: 1.2rem; border-radius: 12px; margin-bottom: 0.7rem; color: white;
                            box-shadow: 0 3px 6px rgba(0,0,0,0.15);'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <span style='font-size: 1.3rem; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                            Cluster {cluster_id}
                        </span>
                        <span style='font-size: 1.6rem; font-weight: 800; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                            {count}
                        </span>
                    </div>
                    <div style='margin-top: 0.6rem; font-size: 0.95rem; font-weight: 600; 
                                text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                        📊 {percentage:.1f}% del total
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("##### 📈 Gráfico de Distribución")

            # Crear gráfico mejorado
            fig, ax = plt.subplots(figsize=(10, 6))

            colors = plt.get_cmap('viridis')(np.linspace(0, 1, len(cluster_counts)))
            bars = ax.bar(cluster_counts.index, cluster_counts.values, color=colors, edgecolor='black', linewidth=1.5)

            # Añadir valores encima de las barras
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}',
                       ha='center', va='bottom', fontweight='bold', fontsize=11)

            ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
            ax.set_ylabel('Número de Países', fontsize=12, fontweight='bold')
            ax.set_title('Distribución de Países por Cluster', fontsize=14, fontweight='bold', pad=20)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

            plt.xticks(cluster_counts.index)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    with tab3:
        st.markdown("#### 🔍 Filtros y Búsqueda Avanzada")

        col1, col2 = st.columns(2)

        with col1:
            # Filtro por cluster con diseño mejorado
            st.markdown("##### 🎯 Filtrar por Cluster")
            selected_clusters = st.multiselect(
                "Selecciona uno o más clusters:",
                options=sorted(df_clustered['Cluster'].unique()),
                default=None,
                help="Puedes seleccionar múltiples clusters para comparar"
            )

        with col2:
            # Búsqueda por país
            st.markdown("##### 🔎 Buscar País")
            search_country = st.text_input(
                "Ingresa el nombre del país:",
                placeholder="Ej: Spain, Mexico, Japan...",
                help="Búsqueda sensible a mayúsculas/minúsculas"
            )

        # Aplicar filtros
        filtered_df = df_clustered.copy()

        if selected_clusters:
            filtered_df = filtered_df[filtered_df['Cluster'].isin(selected_clusters)]

        if search_country:
            filtered_df = filtered_df[filtered_df['country'].str.contains(search_country, case=False, na=False)]

        # Mostrar resultados
        if not filtered_df.empty:
            st.success(f"✅ Se encontraron **{len(filtered_df)}** países que coinciden con los filtros")

            st.markdown("##### 📋 Resultados de la Búsqueda")
            st.dataframe(
                filtered_df.style.background_gradient(subset=['Cluster'], cmap='coolwarm'),
                use_container_width=True,
                height=400
            )

            # Mostrar países por cluster en los resultados
            if selected_clusters:
                st.markdown("##### 🌍 Países por Cluster Seleccionado")
                for cluster_id in selected_clusters:
                    countries = filtered_df[filtered_df['Cluster'] == cluster_id]['country'].tolist()
                    if countries:
                        with st.expander(f"📍 Cluster {cluster_id} - {len(countries)} países", expanded=True):
                            st.markdown(", ".join(sorted(countries)))
        else:
            st.warning("⚠️ No se encontraron países que coincidan con los filtros seleccionados")

    # Sección adicional: Vista rápida de características por cluster
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🎯 Características Promedio por Cluster")

    # Selector de variables a visualizar
    numeric_cols = df_clustered.select_dtypes(include=['float64', 'int64']).columns.tolist()
    if 'Cluster' in numeric_cols:
        numeric_cols.remove('Cluster')

    selected_features = st.multiselect(
        "Selecciona las características a comparar:",
        options=numeric_cols,
        default=numeric_cols[:4] if len(numeric_cols) >= 4 else numeric_cols,
        help="Puedes seleccionar hasta 6 características para una mejor visualización"
    )

    if selected_features:
        # Calcular promedios
        cluster_means = df_clustered.groupby('Cluster')[selected_features].mean()

        # Mostrar como tabla estilizada
        st.dataframe(
            cluster_means.style.background_gradient(cmap='RdYlGn', axis=1).format("{:.2f}"),
            use_container_width=True
        )


def analyze_data():
    """Análisis detallado de los datos - Versión mejorada"""

    # Header con diseño atractivo y colores mejorados
    st.markdown("""
    <div style='background: linear-gradient(135deg, #1E88E5 0%, #1976D2 100%); 
                padding: 2rem; border-radius: 15px; margin-bottom: 2rem; 
                box-shadow: 0 4px 8px rgba(0,0,0,0.15);'>
        <h2 style='color: white; margin: 0; font-weight: 800; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
            🔍 Análisis Exploratorio de Datos
        </h2>
        <p style='color: white; margin-top: 0.5rem; font-weight: 500; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
            Explora en profundidad las características y relaciones en los datos
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Tabs para organizar el análisis
    tab1, tab2, tab3 = st.tabs(["📊 Estadísticas", "🗺️ Correlaciones", "📈 Distribuciones"])

    with tab1:
        st.markdown("### 📋 Estadísticas Descriptivas")

        # Selector de variables
        numeric_cols = df_clustered.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if 'Cluster' in numeric_cols:
            numeric_cols.remove('Cluster')

        show_all = st.checkbox("Mostrar todas las variables", value=True)

        if not show_all:
            selected_vars = st.multiselect(
                "Selecciona las variables a analizar:",
                options=numeric_cols,
                default=numeric_cols[:5]
            )
        else:
            selected_vars = numeric_cols

        if selected_vars:
            stats_df = df_clustered[selected_vars].describe().T
            stats_df['range'] = stats_df['max'] - stats_df['min']
            stats_df = stats_df.round(2)

            st.dataframe(
                stats_df.style.background_gradient(cmap='YlOrRd', subset=['mean', 'std'])
                            .background_gradient(cmap='Blues', subset=['min', 'max']),
                use_container_width=True
            )

            # Métricas destacadas
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%); 
                           padding: 1.5rem; border-radius: 10px; text-align: center; color: white;
                           box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
                    <h4 style='margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                        📊 Variables Analizadas
                    </h4>
                    <div style='font-size: 2.5rem; font-weight: bold; margin-top: 0.5rem; 
                                text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
                </div>
                """.format(len(selected_vars)), unsafe_allow_html=True)

            with col2:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #E91E63 0%, #F06292 100%); 
                           padding: 1.5rem; border-radius: 10px; text-align: center; color: white;
                           box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
                    <h4 style='margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                        🌐 Observaciones
                    </h4>
                    <div style='font-size: 2.5rem; font-weight: bold; margin-top: 0.5rem;
                                text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>{}</div>
                </div>
                """.format(len(df_clustered)), unsafe_allow_html=True)

            with col3:
                st.markdown("""
                <div style='background: linear-gradient(135deg, #00897B 0%, #26A69A 100%); 
                           padding: 1.5rem; border-radius: 10px; text-align: center; color: white;
                           box-shadow: 0 4px 6px rgba(0,0,0,0.15);'>
                    <h4 style='margin: 0; font-weight: 700; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                        ✅ Datos Completos
                    </h4>
                    <div style='font-size: 2.5rem; font-weight: bold; margin-top: 0.5rem;
                                text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>100%</div>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.markdown("### 🗺️ Matriz de Correlación")

        st.info("💡 **Interpretación:** Valores cercanos a +1 indican correlación positiva fuerte, cercanos a -1 correlación negativa fuerte, y cercanos a 0 poca correlación.")

        numerical_df = df_clustered.select_dtypes(include=['float64', 'int64'])

        # Remover la columna Cluster si existe
        if 'Cluster' in numerical_df.columns:
            numerical_df = numerical_df.drop('Cluster', axis=1)

        # Calcular correlación
        corr_matrix = numerical_df.corr()

        # Crear figura
        fig, ax = plt.subplots(figsize=(14, 12))

        # Crear heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=2,
            linecolor='white',
            cbar_kws={"shrink": 0.8, "label": "Coeficiente de Correlación"},
            ax=ax,
            vmin=-1,
            vmax=1
        )

        ax.set_title('Matriz de Correlación entre Variables Socioeconómicas',
                    fontsize=16, fontweight='bold', pad=20)

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close()

        # Correlaciones más fuertes
        st.markdown("#### 🔗 Correlaciones Más Significativas")

        # Obtener correlaciones fuertes (excluyendo diagonal)
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_pairs.append({
                    'Variable 1': corr_matrix.columns[i],
                    'Variable 2': corr_matrix.columns[j],
                    'Correlación': corr_matrix.iloc[i, j]
                })

        corr_df = pd.DataFrame(corr_pairs)
        corr_df = corr_df.reindex(corr_df['Correlación'].abs().sort_values(ascending=False).index)

        # Mostrar top 10
        st.dataframe(
            corr_df.head(10).style.background_gradient(cmap='RdYlGn', subset=['Correlación'])
                                   .format({'Correlación': '{:.3f}'}),
            use_container_width=True
        )

    with tab3:
        st.markdown("### 📈 Distribuciones de Variables")

        # Selector de variable
        numeric_cols = df_clustered.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if 'Cluster' in numeric_cols:
            numeric_cols.remove('Cluster')

        selected_var = st.selectbox(
            "Selecciona una variable para visualizar su distribución:",
            options=numeric_cols,
            help="Visualiza cómo se distribuyen los valores de cada variable"
        )

        if selected_var:
            col1, col2 = st.columns([2, 1])

            with col1:
                # Histograma y KDE
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

                # Histograma
                ax1.hist(df_clustered[selected_var], bins=30, color='#2E86AB',
                        edgecolor='black', alpha=0.7, linewidth=1.5)
                ax1.set_xlabel(selected_var.replace('_', ' ').title(), fontsize=12, fontweight='bold')
                ax1.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
                ax1.set_title(f'Distribución de {selected_var.title()}',
                            fontsize=14, fontweight='bold', pad=15)
                ax1.grid(axis='y', alpha=0.3, linestyle='--')
                ax1.set_axisbelow(True)

                # KDE (Kernel Density Estimation)
                df_clustered[selected_var].plot(kind='density', ax=ax2, color='#06A77D', linewidth=3)
                ax2.fill_between(ax2.get_lines()[0].get_xdata(),
                                ax2.get_lines()[0].get_ydata(),
                                alpha=0.3, color='#06A77D')
                ax2.set_xlabel(selected_var.replace('_', ' ').title(), fontsize=12, fontweight='bold')
                ax2.set_ylabel('Densidad', fontsize=12, fontweight='bold')
                ax2.set_title(f'Estimación de Densidad (KDE) - {selected_var.title()}',
                            fontsize=14, fontweight='bold', pad=15)
                ax2.grid(True, alpha=0.3, linestyle='--')
                ax2.set_axisbelow(True)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

            with col2:
                # Estadísticas de la variable
                var_stats = df_clustered[selected_var].describe()

                st.markdown(f"""
                <div class='info-card'>
                    <h4 style='color: #0D47A1; margin-top: 0; font-weight: 700;'>📊 Estadísticas</h4>
                    <table style='width: 100%; line-height: 2; color: #424242;'>
                        <tr><td><strong>Media:</strong></td><td>{var_stats['mean']:.2f}</td></tr>
                        <tr><td><strong>Mediana:</strong></td><td>{var_stats['50%']:.2f}</td></tr>
                        <tr><td><strong>Desv. Est.:</strong></td><td>{var_stats['std']:.2f}</td></tr>
                        <tr><td><strong>Mínimo:</strong></td><td>{var_stats['min']:.2f}</td></tr>
                        <tr><td><strong>Máximo:</strong></td><td>{var_stats['max']:.2f}</td></tr>
                        <tr><td><strong>Rango:</strong></td><td>{var_stats['max'] - var_stats['min']:.2f}</td></tr>
                    </table>
                    <h4 style='color: #00695C; margin-top: 1.5rem; font-weight: 700;'>📈 Cuartiles</h4>
                    <table style='width: 100%; line-height: 2; color: #424242;'>
                        <tr><td><strong>Q1 (25%):</strong></td><td>{var_stats['25%']:.2f}</td></tr>
                        <tr><td><strong>Q2 (50%):</strong></td><td>{var_stats['50%']:.2f}</td></tr>
                        <tr><td><strong>Q3 (75%):</strong></td><td>{var_stats['75%']:.2f}</td></tr>
                        <tr><td><strong>IQR:</strong></td><td>{var_stats['75%'] - var_stats['25%']:.2f}</td></tr>
                    </table>
                </div>
                """, unsafe_allow_html=True)

        # Boxplots por cluster
        st.markdown("#### 📦 Distribución por Cluster")

        fig, ax = plt.subplots(figsize=(12, 6))

        # Preparar datos para boxplot
        box_data = [df_clustered[df_clustered['Cluster'] == i][selected_var].values
                   for i in sorted(df_clustered['Cluster'].unique())]

        bp = ax.boxplot(box_data, labels=sorted(df_clustered['Cluster'].unique()),
                       patch_artist=True, notch=True, showmeans=True)

        # Colorear boxplots
        colors = plt.get_cmap('viridis')(np.linspace(0, 1, len(box_data)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
        ax.set_ylabel(selected_var.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_title(f'Distribución de {selected_var.title()} por Cluster',
                    fontsize=14, fontweight='bold', pad=15)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Sección de profiling avanzado (opcional)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔬 Análisis Avanzado con Profiling")

    with st.expander("📊 Generar Reporte Completo de Profiling (Puede tardar)"):
        if st.button("🚀 Generar Reporte", use_container_width=True):
            try:
                from ydata_profiling import ProfileReport
                from streamlit_pandas_profiling import st_profile_report

                with st.spinner("⏳ Generando reporte de análisis exploratorio... Esto puede tomar varios minutos."):
                    profile = ProfileReport(
                        df_clustered,
                        title="Reporte de Análisis - Country Data",
                        explorative=True,
                        minimal=False
                    )
                    st_profile_report(profile)

                st.success("✅ Reporte generado exitosamente!")

            except ImportError:
                st.error("❌ La librería ydata-profiling no está instalada.")
                st.info("💡 Instálala con: `pip install ydata-profiling streamlit-pandas-profiling`")
            except Exception as e:
                st.error(f"❌ Error al generar el reporte: {str(e)}")
                st.info("💡 El análisis básico está disponible en las pestañas superiores.")


def Clustering():
    """Visualización de clusters y análisis - Versión mejorada e interactiva"""

    # Header con diseño atractivo y colores mejorados
    st.markdown("""
    <div style='background: linear-gradient(135deg, #E91E63 0%, #EC407A 100%); 
                padding: 2rem; border-radius: 15px; margin-bottom: 2rem;
                box-shadow: 0 4px 8px rgba(0,0,0,0.15);'>
        <h2 style='color: white; margin: 0; font-weight: 800; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
            🎯 Análisis de Clustering K-Means
        </h2>
        <p style='color: white; margin-top: 0.5rem; font-weight: 500; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
            Visualiza y explora los patrones descubiertos por el algoritmo
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Tabs para organizar el contenido
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Método del Codo",
        "🎨 Visualización de Clusters",
        "📊 Análisis Comparativo",
        "🌍 Países por Cluster"
    ])

    # TAB 1: Método del Codo
    with tab1:
        st.markdown("### 📏 Determinación del Número Óptimo de Clusters")

        col1, col2 = st.columns([2, 1])

        with col1:
            # Gráfico del método del codo mejorado
            fig1, ax1 = plt.subplots(figsize=(12, 7))

            # Plot principal
            ax1.plot(range(1, 11), wcss_values, 'o-', linewidth=3, markersize=10,
                    color='#2E86AB', markerfacecolor='#06A77D', markeredgewidth=2,
                    markeredgecolor='#2E86AB', label='WCSS')

            # Línea vertical en el punto óptimo
            ax1.axvline(x=optimal_clusters, color='#F24236', linestyle='--', linewidth=2.5,
                       label=f'Número óptimo: {optimal_clusters} clusters', alpha=0.8)

            # Destacar el punto óptimo
            ax1.plot(optimal_clusters, wcss_values[optimal_clusters-1], 'r*',
                    markersize=25, markeredgecolor='#F24236', markeredgewidth=2)

            # Estilo
            ax1.set_xlabel('Número de Clusters (k)', fontsize=13, fontweight='bold')
            ax1.set_ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=13, fontweight='bold')
            ax1.set_title('Método del Codo - Optimización de K-Means',
                         fontsize=15, fontweight='bold', pad=20)
            ax1.legend(fontsize=11, loc='upper right')
            ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1)
            ax1.set_axisbelow(True)
            ax1.set_xticks(range(1, 11))

            # Fondo
            ax1.set_facecolor('#F7F9FC')
            fig1.patch.set_facecolor('white')

            plt.tight_layout()
            st.pyplot(fig1)
            plt.close()

        with col2:
            st.markdown("""
            <div class='info-card' style='height: 100%;'>
                <h4 style='color: #1E88E5;'>💡 ¿Qué es el Método del Codo?</h4>
                <p style='line-height: 1.8; color: #424242;'>
                    El método del codo busca el punto donde añadir más clusters 
                    deja de reducir significativamente el error (WCSS).
                </p>
                <hr style='border-color: #e0e0e0;'>
                <h4 style='color: #00897B;'>📊 Interpretación</h4>
                <ul style='line-height: 1.8; color: #424242;'>
                    <li><strong>WCSS alto:</strong> Clusters dispersos</li>
                    <li><strong>WCSS bajo:</strong> Clusters compactos</li>
                    <li><strong>Punto del codo:</strong> Balance óptimo</li>
                </ul>
                <hr style='border-color: #e0e0e0;'>
                <div style='background: linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%); 
                           padding: 1rem; border-radius: 10px; text-align: center; margin-top: 1rem;
                           box-shadow: 0 3px 6px rgba(0,0,0,0.15);'>
                    <div style='color: white; font-size: 2rem; font-weight: bold; text-shadow: 0 2px 4px rgba(0,0,0,0.2);'>
                        {}
                    </div>
                    <div style='color: white; font-size: 0.95rem; font-weight: 600; text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>
                        Clusters Óptimos Detectados
                    </div>
                </div>
            </div>
            """.format(optimal_clusters), unsafe_allow_html=True)

        # Tabla de valores WCSS
        with st.expander("📋 Ver tabla de valores WCSS"):
            wcss_df = pd.DataFrame({
                'Número de Clusters': range(1, 11),
                'WCSS': wcss_values,
                'Reducción %': ['N/A'] + [f"{((wcss_values[i-1] - wcss_values[i]) / wcss_values[i-1] * 100):.2f}%"
                                          for i in range(1, len(wcss_values))]
            })
            st.dataframe(wcss_df, use_container_width=True)

    # TAB 2: Visualización de Clusters
    with tab2:
        st.markdown("### 🎨 Visualización Multidimensional de Clusters")

        # Selector de características
        important_features = ['income', 'life_expec', 'child_mort', 'gdpp']
        available_features = [f for f in important_features if f in df_clustered.columns]

        if len(available_features) >= 2:
            col1, col2 = st.columns(2)

            with col1:
                feature_x = st.selectbox(
                    "Eje X:",
                    options=available_features,
                    index=0,
                    help="Selecciona la variable para el eje horizontal"
                )

            with col2:
                feature_y = st.selectbox(
                    "Eje Y:",
                    options=available_features,
                    index=1 if len(available_features) > 1 else 0,
                    help="Selecciona la variable para el eje vertical"
                )

            # Gráfico de dispersión interactivo
            st.markdown("#### 📊 Gráfico de Dispersión por Cluster")

            fig, ax = plt.subplots(figsize=(14, 8))

            # Colores personalizados
            colors = plt.get_cmap('viridis')(np.linspace(0, 1, optimal_clusters))

            for cluster_id in sorted(df_clustered['Cluster'].unique()):
                cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
                ax.scatter(
                    cluster_data[feature_x],
                    cluster_data[feature_y],
                    c=[colors[cluster_id]],
                    label=f'Cluster {cluster_id}',
                    s=150,
                    alpha=0.7,
                    edgecolors='black',
                    linewidth=1.5
                )

            ax.set_xlabel(feature_x.replace('_', ' ').title(), fontsize=13, fontweight='bold')
            ax.set_ylabel(feature_y.replace('_', ' ').title(), fontsize=13, fontweight='bold')
            ax.set_title(f'Clusters por {feature_x.title()} vs {feature_y.title()}',
                        fontsize=15, fontweight='bold', pad=20)
            ax.legend(fontsize=11, loc='best', framealpha=0.9)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Pairplot completo
            st.markdown("#### 🔍 Análisis de Pares de Variables")

            with st.spinner("Generando pairplot... Esto puede tomar unos segundos..."):
                if available_features:
                    plot_df = df_clustered[available_features + ['Cluster', 'country']]

                    fig2 = sns.pairplot(
                        plot_df,
                        hue='Cluster',
                        palette='Set2',
                        diag_kind='kde',
                        plot_kws={'alpha': 0.6, 's': 80, 'edgecolor': 'black'},
                        diag_kws={'alpha': 0.7}
                    )
                    fig2.figure.suptitle('Matriz de Dispersión: Análisis de Pares de Características',
                                     y=1.01, fontsize=16, fontweight='bold')
                    st.pyplot(fig2.figure)
                    plt.close()

    # TAB 3: Análisis Comparativo
    with tab3:
        st.markdown("### 📊 Análisis Comparativo entre Clusters")

        # Heatmap de características promedio
        st.markdown("#### 🗺️ Mapa de Calor - Características Promedio")

        # Seleccionar solo columnas numéricas antes de calcular la media
        numeric_cols = df_clustered.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if 'Cluster' in numeric_cols:
            numeric_cols.remove('Cluster')

        cluster_means = df_clustered.groupby('Cluster')[numeric_cols].mean()

        fig3, ax3 = plt.subplots(figsize=(14, 8))

        sns.heatmap(
            cluster_means[numeric_cols].T,
            annot=True,
            fmt='.2f',
            cmap='RdYlGn',
            linewidths=2,
            linecolor='white',
            cbar_kws={"shrink": 0.8, "label": "Valor"},
            ax=ax3,
            vmin=cluster_means[numeric_cols].min().min(),
            vmax=cluster_means[numeric_cols].max().max()
        )

        ax3.set_xlabel('Cluster', fontsize=13, fontweight='bold')
        ax3.set_ylabel('Características', fontsize=13, fontweight='bold')
        ax3.set_title('Perfil de Características por Cluster', fontsize=15, fontweight='bold', pad=20)

        # Rotar etiquetas
        plt.xticks(rotation=0)
        plt.yticks(rotation=0)

        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        # Tabla de estadísticas
        st.markdown("#### 📋 Tabla de Características Promedio")
        st.dataframe(
            cluster_means[numeric_cols].style.background_gradient(cmap='RdYlGn', axis=1).format("{:.2f}"),
            use_container_width=True
        )

        # Comparación visual con gráficos de barras
        st.markdown("#### 📊 Comparación Visual por Característica")

        feature_to_plot = st.selectbox(
            "Selecciona una característica para comparar:",
            options=numeric_cols,
            help="Visualiza cómo varía cada característica entre los clusters"
        )

        if feature_to_plot:
            col1, col2 = st.columns([2, 1])

            with col1:
                fig4, ax4 = plt.subplots(figsize=(10, 6))
                cluster_feature = df_clustered.groupby('Cluster')[feature_to_plot].mean()

                colors_bar = plt.get_cmap('viridis')(np.linspace(0, 1, len(cluster_feature)))
                bars = ax4.bar(
                    cluster_feature.index,
                    cluster_feature.values,
                    color=colors_bar,
                    edgecolor='black',
                    linewidth=2
                )

                # Añadir valores sobre las barras
                for bar in bars:
                    height = bar.get_height()
                    ax4.text(
                        bar.get_x() + bar.get_width()/2.,
                        height,
                        f'{height:.2f}',
                        ha='center',
                        va='bottom',
                        fontweight='bold',
                        fontsize=11
                    )

                ax4.set_xlabel('Cluster', fontsize=12, fontweight='bold')
                ax4.set_ylabel(f'{feature_to_plot.replace("_", " ").title()}', fontsize=12, fontweight='bold')
                ax4.set_title(f'Promedio de {feature_to_plot.title()} por Cluster',
                            fontsize=14, fontweight='bold', pad=15)
                ax4.grid(axis='y', alpha=0.3, linestyle='--')
                ax4.set_axisbelow(True)
                plt.xticks(cluster_feature.index)

                plt.tight_layout()
                st.pyplot(fig4)
                plt.close()

            with col2:
                # Estadísticas de la característica
                st.markdown(f"""
                <div class='info-card'>
                    <h4 style='color: #0D47A1; font-weight: 700;'>📊 Estadísticas</h4>
                    <p style='color: #424242;'><strong>Máximo:</strong> {cluster_feature.max():.2f}<br>
                    <strong>Mínimo:</strong> {cluster_feature.min():.2f}<br>
                    <strong>Promedio:</strong> {cluster_feature.mean():.2f}<br>
                    <strong>Desv. Est.:</strong> {cluster_feature.std():.2f}</p>
                    <h4 style='color: #00695C; margin-top: 1.5rem; font-weight: 700;'>🏆 Rankings</h4>
                    <p style='color: #424242;'><strong>Mejor cluster:</strong> {cluster_feature.idxmax()}<br>
                    <strong>Menor cluster:</strong> {cluster_feature.idxmin()}</p>
                </div>
                """, unsafe_allow_html=True)

    # TAB 4: Países por Cluster
    with tab4:
        st.markdown("### 🌍 Explorador de Países por Cluster")

        # Selector de cluster con diseño mejorado
        col1, col2 = st.columns([1, 3])

        with col1:
            selected_cluster_view = st.selectbox(
                "Selecciona un cluster:",
                options=sorted(df_clustered['Cluster'].unique()),
                help="Visualiza los países que pertenecen a cada cluster"
            )

        with col2:
            cluster_data = df_clustered[df_clustered['Cluster'] == selected_cluster_view]
            st.info(f"📍 **Cluster {selected_cluster_view}** contiene **{len(cluster_data)}** países ({(len(cluster_data)/len(df_clustered)*100):.1f}% del total)")

        # Mostrar países en el cluster seleccionado
        st.markdown(f"#### 🗺️ Países en Cluster {selected_cluster_view}")

        countries_in_cluster = sorted(cluster_data['country'].tolist())

        # Mostrar en formato de columnas con colores alternados
        num_cols = 4
        cols = st.columns(num_cols)

        colors_countries = [
            'linear-gradient(135deg, #5E35B1 0%, #7E57C2 100%)',
            'linear-gradient(135deg, #1E88E5 0%, #42A5F5 100%)',
            'linear-gradient(135deg, #00897B 0%, #26A69A 100%)',
            'linear-gradient(135deg, #E91E63 0%, #F06292 100%)',
        ]

        for idx, country in enumerate(countries_in_cluster):
            col_idx = idx % num_cols
            color = colors_countries[col_idx]
            with cols[col_idx]:
                st.markdown(f"""
                <div style='background: {color}; 
                           padding: 0.9rem; border-radius: 10px; margin-bottom: 0.6rem; text-align: center;
                           box-shadow: 0 2px 4px rgba(0,0,0,0.12);'>
                    <span style='color: white; font-weight: 700; font-size: 0.95rem; 
                                 text-shadow: 0 1px 2px rgba(0,0,0,0.15);'>🌐 {country}</span>
                </div>
                """, unsafe_allow_html=True)

        # Características del cluster seleccionado
        st.markdown(f"#### 📊 Perfil del Cluster {selected_cluster_view}")

        cluster_profile = df_clustered[df_clustered['Cluster'] == selected_cluster_view].describe().T
        cluster_profile = cluster_profile[['mean', 'std', 'min', 'max']].round(2)

        st.dataframe(
            cluster_profile.style.background_gradient(cmap='Blues', subset=['mean']),
            use_container_width=True
        )

        # Comparación con todos los clusters
        st.markdown("#### 🔄 Comparación con Otros Clusters")

        # Seleccionar solo columnas numéricas
        numeric_cols_comparison = df_clustered.select_dtypes(include=['float64', 'int64']).columns.tolist()
        if 'Cluster' in numeric_cols_comparison:
            numeric_cols_comparison.remove('Cluster')

        all_means = df_clustered.groupby('Cluster')[numeric_cols_comparison].mean()
        comparison_df = pd.DataFrame({
            f'Cluster {selected_cluster_view}': all_means.loc[selected_cluster_view],
            'Promedio Global': df_clustered[numeric_cols_comparison].mean()
        }).round(2)

        st.dataframe(
            comparison_df.style.background_gradient(cmap='RdYlGn', axis=1),
            use_container_width=True
        )
