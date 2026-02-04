import streamlit as st
from streamlit_option_menu import option_menu
from functions import Main_page, show_dataframe, analyze_data, Clustering

# Page Setup con configuración mejorada
st.set_page_config(
    page_title="Country Clustering Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com',
        'Report a bug': None,
        'About': "# Country Clustering Dashboard\nAnálisis de Country_Clustering de países con Machine Learning"
    }
)

# Estilos CSS personalizados con paleta de colores mejorada para mejor legibilidad
st.markdown("""
    <style>
    /* Paleta de colores optimizada con alto contraste */
    :root {
        --primary-color: #1E88E5;
        --secondary-color: #00897B;
        --accent-color: #E53935;
        --background-light: #F5F7FA;
        --text-dark: #212121;
        --text-light: #FFFFFF;
    }
    
    /* Título principal con gradiente */
    .main-title {
        background: linear-gradient(135deg, #1E88E5 0%, #00897B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem;
        font-weight: 800;
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 2rem;
        letter-spacing: -1px;
    }
    
    /* Subtítulo elegante */
    .subtitle {
        text-align: center;
        color: #424242;
        font-size: 1.2rem;
        margin-top: -1.5rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Tarjetas con sombra suave */
    .info-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #1E88E5;
        margin-bottom: 1.5rem;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .info-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.15);
    }
    
    /* Métricas estilizadas con texto oscuro legible */
    .stMetric {
        background: linear-gradient(135deg, #E3F2FD 0%, #B2EBF2 100%);
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
    }
    
    .stMetric label {
        color: #212121 !important;
        font-weight: 600 !important;
    }
    
    .stMetric [data-testid="stMetricValue"] {
        color: #1565C0 !important;
        font-weight: 700 !important;
    }
    
    .stMetric [data-testid="stMetricDelta"] {
        color: #424242 !important;
    }
    
    /* Botones mejorados */
    .stButton>button {
        background: linear-gradient(135deg, #1E88E5 0%, #00897B 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(30, 136, 229, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(30, 136, 229, 0.4);
    }
    
    /* Sidebar mejorado con gradiente más oscuro */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D47A1 0%, #01579B 100%);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: white;
    }
    
    /* Tablas más elegantes */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* Inputs y selectbox con buen contraste */
    .stSelectbox label, .stMultiSelect label, .stTextInput label {
        color: #212121 !important;
        font-weight: 600 !important;
    }
    
    .stSelectbox [data-baseweb="select"] {
        background-color: white;
    }
    
    .stTextInput input {
        color: #212121 !important;
        background-color: white !important;
    }
    
    /* Checkboxes y radio buttons */
    .stCheckbox label, .stRadio label {
        color: #212121 !important;
    }
    
    /* Info, Warning, Success boxes con texto oscuro */
    .stAlert {
        color: #212121;
    }
    
    .stInfo {
        background-color: #E3F2FD;
        color: #0D47A1 !important;
    }
    
    .stWarning {
        background-color: #FFF3E0;
        color: #E65100 !important;
    }
    
    .stSuccess {
        background-color: #E8F5E9;
        color: #1B5E20 !important;
    }
    
    .stError {
        background-color: #FFEBEE;
        color: #B71C1C !important;
    }
    
    /* Separadores decorativos */
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #2E86AB, transparent);
    }
    
    /* Tabs con texto legible */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #424242 !important;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        color: #1E88E5 !important;
        font-weight: 700;
    }
    
    /* Expanders con texto oscuro */
    .streamlit-expanderHeader {
        color: #212121 !important;
        font-weight: 600 !important;
        background-color: #F5F7FA;
    }
    
    .streamlit-expanderContent {
        background-color: white;
        border-left: 3px solid #1E88E5;
    }
    
    /* Animación de entrada suave */
    .element-container {
        animation: fadeIn 0.5s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Badges informativos con mejor contraste */
    .info-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.25);
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
        margin: 0.2rem;
        border: 2px solid rgba(255, 255, 255, 0.4);
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
    }
    
    /* Contenedor de estadísticas con texto legible */
    .stats-container {
        background: linear-gradient(135deg, #5E35B1 0%, #512DA8 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
    }
    </style>
""", unsafe_allow_html=True)

# Título principal con estilo mejorado
st.markdown('<h1 class="main-title">🌍 Country Clustering Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Análisis Inteligente de Países con Machine Learning</p>', unsafe_allow_html=True)

# Sidebar menu mejorado
with st.sidebar:
    # Logo con mejor diseño y contenedor
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0 1rem 0; background: rgba(255,255,255,0.05); 
                border-radius: 15px; margin-bottom: 1.5rem;'>
        <div style='font-size: 4rem; margin-bottom: 0.5rem;'>🌍</div>
        <h2 style='color: white; margin: 0; font-size: 1.3rem; font-weight: 700;'>Country Clustering</h2>
        <p style='color: rgba(255,255,255,0.8); font-size: 0.85rem; margin: 0.3rem 0 0 0;'>Dashboard v2.0</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h3 style='color: white; text-align: center; margin-bottom: 1.5rem; font-size: 1.1rem;'>📋 Navegación</h3>", unsafe_allow_html=True)

    selected = option_menu(
        None,
        ["🏠 Inicio", "📊 Explorar Datos", "🔍 Análisis Detallado", "🎯 Clustering"],
        icons=['house-fill', 'bar-chart-fill', 'search', 'bullseye'],
        menu_icon="cast",
        default_index=0,
        styles={
            "container": {"padding": "5!important", "background-color": "transparent"},
            "icon": {"color": "#FFE082", "font-size": "20px"},
            "nav-link": {
                "font-size": "16px",
                "text-align": "left",
                "margin": "5px 0",
                "padding": "12px 15px",
                "border-radius": "10px",
                "color": "white",
                "font-weight": "500",
                "--hover-color": "rgba(255, 255, 255, 0.15)",
            },
            "nav-link-selected": {
                "background": "linear-gradient(135deg, #00897B 0%, #00ACC1 100%)",
                "font-weight": "700",
                "box-shadow": "0 4px 8px rgba(0,0,0,0.3)",
                "color": "white",
            },
        }
    )

    st.markdown("<hr style='border-color: rgba(255,255,255,0.2); margin: 2rem 0;'>", unsafe_allow_html=True)

    # Información del proyecto con mejor diseño
    st.markdown("""
    <div style='background: rgba(255,255,255,0.15); padding: 1.2rem; border-radius: 12px; 
                backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.2);'>
        <h3 style='color: #FFE082; margin-top: 0; font-size: 1.1rem; font-weight: 700;'>📌 Acerca de</h3>
        <p style='color: white; font-size: 0.95rem; line-height: 1.7;'>
            Aplicación de <strong>Machine Learning</strong> que agrupa países según sus 
            características socioeconómicas utilizando el algoritmo <strong>K-Means</strong>.
        </p>
        <div style='margin-top: 1.2rem; display: flex; flex-wrap: wrap; gap: 0.5rem;'>
            <span style='background: #00897B; color: white; padding: 0.4rem 0.9rem; border-radius: 20px; 
                        font-size: 0.8rem; font-weight: 700; border: 2px solid rgba(255,255,255,0.3);'>
                🤖 ML
            </span>
            <span style='background: #1E88E5; color: white; padding: 0.4rem 0.9rem; border-radius: 20px; 
                        font-size: 0.8rem; font-weight: 700; border: 2px solid rgba(255,255,255,0.3);'>
                📊 K-Means
            </span>
            <span style='background: #E53935; color: white; padding: 0.4rem 0.9rem; border-radius: 20px; 
                        font-size: 0.8rem; font-weight: 700; border: 2px solid rgba(255,255,255,0.3);'>
                🌍 167 Países
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Footer del sidebar
    st.markdown("""
    <div style='position: fixed; bottom: 20px; color: rgba(255,255,255,0.85); 
                font-size: 0.8rem; text-align: center; font-weight: 500;'>
        <p style='margin: 0.3rem 0;'>💡 Desarrollado con Python & Streamlit</p>
        <p style='margin: 0.3rem 0;'>📅 2026 | v2.0</p>
    </div>
    """, unsafe_allow_html=True)

# Navegación mejorada
if selected == "🏠 Inicio":
    Main_page()

elif selected == "📊 Explorar Datos":
    show_dataframe()

elif selected == "🔍 Análisis Detallado":
    analyze_data()

elif selected == "🎯 Clustering":
    Clustering()
