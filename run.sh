#!/bin/bash

# ============================================================
# Country Clustering Dashboard - Launcher
# ============================================================
# Script unificado para ejecutar la aplicación Streamlit
# ============================================================

clear

echo "╔════════════════════════════════════════════════════════╗"
echo "║                                                        ║"
echo "║       🌍 Country Clustering Dashboard v2.0            ║"
echo "║                                                        ║"
echo "╚════════════════════════════════════════════════════════╝"
echo ""

# Verificar que estamos en el directorio correcto
if [ ! -f "App.py" ]; then
    echo "❌ Error: No se encuentra App.py"
    echo "   Por favor, ejecuta este script desde el directorio del proyecto"
    exit 1
fi

# Verificar si el entorno virtual existe
if [ -d ".venv" ]; then
    echo "🔄 Activando entorno virtual..."
    source .venv/bin/activate

    # Verificar si las dependencias están instaladas
    if ! python3 -c "import streamlit" 2>/dev/null; then
        echo "📦 Instalando dependencias..."
        pip3 install -r requirements.txt
        echo ""
    fi
else
    echo "⚠️  Entorno virtual no encontrado"
    echo "   Usando Python del sistema"
    echo ""

    # Verificar si streamlit está instalado
    if ! python3 -c "import streamlit" 2>/dev/null; then
        echo "❌ Error: Streamlit no está instalado"
        echo "   Instala las dependencias con: pip3 install -r requirements.txt"
        exit 1
    fi
fi

echo "✅ Archivos verificados"
echo "✅ Dependencias instaladas"
echo ""
echo "🎨 Características de la aplicación:"
echo "   • Análisis de clustering K-Means"
echo "   • Visualizaciones interactivas"
echo "   • 4 clusters de países"
echo "   • 167 países analizados"
echo "   • 9 variables socioeconómicas"
echo ""
echo "🚀 Iniciando aplicación Streamlit..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Ejecutar Streamlit
python3 -m streamlit run App.py

# Si falla, intentar con python
if [ $? -ne 0 ]; then
    echo ""
    echo "⚠️  Intentando con 'python' en lugar de 'python3'..."
    python -m streamlit run App.py
fi
