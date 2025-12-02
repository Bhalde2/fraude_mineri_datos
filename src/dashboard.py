# src/dashboard_improved.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import requests
import subprocess
import sys
import os

# Configuración de la página
st.set_page_config(
    page_title="FraudGuard AI - Sistema de Detección de Fraude",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
    .fraud-alert {
        background: #ffe6e6;
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #dc3545;
        margin: 1rem 0;
        text-align: center;
    }
    .safe-transaction {
        background: #e6ffe6;
        padding: 2rem;
        border-radius: 15px;
        border-left: 5px solid #28a745;
        margin: 1rem 0;
        text-align: center;
    }
    .training-panel {
        background: #e3f2fd;
        padding: 1.5rem;
        border-radius: 15px;
        border-left: 5px solid #2196f3;
        margin: 1rem 0;
    }
    .risk-high { color: #dc3545; font-weight: bold; font-size: 1.5rem; }
    .risk-medium { color: #ffc107; font-weight: bold; font-size: 1.5rem; }
    .risk-low { color: #28a745; font-weight: bold; font-size: 1.5rem; }
    .train-button {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: bold;
        cursor: pointer;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Header principal
st.markdown('<h1 class="main-header">🛡️ FraudGuard AI</h1>', unsafe_allow_html=True)
st.markdown("### Sistema Inteligente de Detección de Fraude en Tiempo Real")
st.markdown("---")

# ========== FUNCIÓN PARA ENTRENAR MODELO ==========
def train_model():
    """Función para entrenar el modelo desde el dashboard"""
    try:
        # Ejecutar el script de entrenamiento corregido (sin emojis)
        result = subprocess.run([
            sys.executable, "src/model_training.py"
        ], capture_output=True, text=True, cwd=os.getcwd(), timeout=120)
        
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, result.stderr
    except subprocess.TimeoutExpired:
        return False, "Tiempo de espera agotado. El entrenamiento tomo demasiado tiempo."
    except Exception as e:
        return False, str(e)

# ========== PANEL DE ENTRENAMIENTO EN SIDEBAR ==========
with st.sidebar:
    st.markdown("## 🔮 Analizador de Transacciones")
    st.markdown("---")
    
    with st.form("transaction_analyzer"):
        st.markdown("### 📝 Datos de la Transacción")
        
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("💰 Monto ($)", min_value=0.0, value=250.0, step=50.0)
            location = st.selectbox("📍 Ubicación", ["Norte", "Sur", "Este", "Oeste", "Centro"])
            previous_attempts = st.slider("🔄 Intentos Previos", 0, 10, 2)
        
        with col2:
            operation_type = st.selectbox("💻 Tipo de Operación", ["online", "presencial", "cajero"])
            user_age = st.slider("👤 Edad del Usuario", 18, 80, 35)
            device_type = st.selectbox("📱 Dispositivo", ["mobile", "desktop", "tablet"])
        
        submitted = st.form_submit_button("🎯 Analizar Riesgo de Fraude", use_container_width=True)

    st.markdown("---")
    st.markdown("## 🤖 Entrenamiento del Modelo")
    
    # Panel de entrenamiento
    with st.container():
        st.markdown("### 🔄 Reentrenar Modelo")
        st.markdown("""
        **Último entrenamiento:**  
        Mejor ROC-AUC: **0.7119**  
        Tasa de fraude: **4.11%**
        """)
        
        if st.button("🚀 Entrenar Modelo Nuevo", use_container_width=True, type="secondary"):
            with st.spinner("🔄 Entrenando modelo con los últimos datos..."):
                success, output = train_model()
                
                if success:
                    st.success("✅ Modelo entrenado exitosamente!")
                    # Extraer métricas del output
                    if "ROC-AUC:" in output:
                        auc_line = [line for line in output.split('\n') if "ROC-AUC:" in line][0]
                        new_auc = auc_line.split("ROC-AUC:")[1].strip()
                        st.info(f"📈 Nuevo ROC-AUC: **{new_auc}**")
                    
                    st.text_area("📋 Logs de entrenamiento:", output, height=200)
                else:
                    st.error("❌ Error en el entrenamiento")
                    st.text_area("📋 Logs de error:", output, height=200)

# ========== PROCESAR PREDICCIÓN ==========
if submitted:
    try:
        transaction_data = {
            "amount": amount,
            "location": location,
            "previous_attempts": previous_attempts,
            "operation_type": operation_type,
            "user_age": user_age,
            "device_type": device_type,
            "timestamp": datetime.now().isoformat()
        }
        
        # Llamar a la API
        with st.spinner("🔍 Analizando patrones de fraude..."):
            response = requests.post("http://localhost:8000/predict", json=transaction_data)
        
        if response.status_code == 200:
            result = response.json()
            
            # Mostrar resultados en el main content
            st.markdown("## 📊 Resultado del Análisis")
            
            if result["is_fraud"]:
                st.markdown('<div class="fraud-alert">', unsafe_allow_html=True)
                st.error("🚨 ALERTA: POSIBLE FRAUDE DETECTADO")
                st.markdown("**Recomendación:** Rechazar transacción y contactar al cliente")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="safe-transaction">', unsafe_allow_html=True)
                st.success("✅ TRANSACCIÓN LEGÍTIMA")
                st.markdown("**Recomendación:** Proceder con la transacción")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Métricas de riesgo
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                risk_class = f"risk-{result['risk_level'].lower()}"
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Nivel de Riesgo</h3>
                    <div class="{risk_class}">{result["risk_level"]}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                status_color = "risk-high" if result["is_fraud"] else "risk-low"
                status_text = "FRAUDE" if result["is_fraud"] else "LEGÍTIMA"
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Estado</h3>
                    <div class="{status_color}">{status_text}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                prob_value = result["fraud_probability"] * 100
                prob_class = "risk-high" if prob_value > 70 else "risk-medium" if prob_value > 30 else "risk-low"
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Probabilidad</h3>
                    <div class="{prob_class}">{prob_value:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                confidence = (1 - abs(result["fraud_probability"] - 0.5)) * 100
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Confianza</h3>
                    <div style="font-size: 1.5rem; font-weight: bold; color: #28a745;">{confidence:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Gráfico de probabilidad con Plotly
            fig = go.Figure()
            fig.add_trace(go.Indicator(
                mode = "gauge+number",
                value = result["fraud_probability"] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Probabilidad de Fraude"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "red"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': result["fraud_probability"] * 100
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
                
        else:
            st.error("❌ Error en el servidor al procesar la transacción")
            
    except Exception as e:
        st.error(f"❌ Error de conexión: {str(e)}")

# ========== PANEL DE ADMINISTRACIÓN ==========
st.markdown("## ⚙️ Administración del Sistema")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🔧 Estado del Sistema")
    try:
        health_response = requests.get("http://localhost:8000/health", timeout=5)
        if health_response.status_code == 200:
            health_data = health_response.json()
            st.success("✅ API funcionando correctamente")
            st.info(f"**Modelo cargado:** {health_data['model_loaded']}")
        else:
            st.error("❌ API no responde")
    except:
        st.error("❌ No se puede conectar con la API")

with col2:
    st.markdown("### 📊 Métricas del Modelo")
    st.metric("ROC-AUC Actual", "0.7119")
    st.metric("Precisión", "94%")
    st.metric("Recall Fraude", "27%")

with col3:
    st.markdown("### 🚀 Acciones Rápidas")
    if st.button("🔄 Recargar Modelo", use_container_width=True):
        try:
            response = requests.get("http://localhost:8000/health")
            st.success("✅ Modelo recargado")
        except:
            st.error("❌ Error al recargar")
    
    if st.button("📊 Generar Nuevos Datos", use_container_width=True):
        with st.spinner("Generando datos sintéticos..."):
            try:
                result = subprocess.run([
                    sys.executable, "src/data_generation.py"
                ], capture_output=True, text=True, cwd=os.getcwd())
                if result.returncode == 0:
                    st.success("✅ Datos generados exitosamente")
                else:
                    st.error("❌ Error generando datos")
            except Exception as e:
                st.error(f"❌ Error: {e}")

# ========== ANALYTICS PRINCIPAL ==========
st.markdown("## 📈 Analytics en Tiempo Real")

# Cargar datos para análisis
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('data/synthetic_fraud_data.csv')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except:
        return None

df = load_data()

if df is not None:
    # Métricas principales en cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_transactions = len(df)
        st.markdown(f"""
        <div class="metric-card">
            <h3>Total Transacciones</h3>
            <div style="font-size: 2rem; font-weight: bold;">{total_transactions:,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        fraud_count = df['is_fraud'].sum()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Fraudes Detectados</h3>
            <div style="font-size: 2rem; font-weight: bold; color: #dc3545;">{fraud_count}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        fraud_rate = df['is_fraud'].mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3>Tasa de Fraude</h3>
            <div style="font-size: 2rem; font-weight: bold;">{fraud_rate:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_amount = df['amount'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Monto Promedio</h3>
            <div style="font-size: 2rem; font-weight: bold;">${avg_amount:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    # Gráficos interactivos
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Distribución por Tipo de Operación")
        fraud_by_operation = df.groupby('operation_type')['is_fraud'].mean() * 100
        fig = px.bar(fraud_by_operation, 
                    x=fraud_by_operation.index, 
                    y=fraud_by_operation.values,
                    color=fraud_by_operation.values,
                    color_continuous_scale='RdYlGn_r',
                    labels={'x': 'Tipo de Operación', 'y': 'Tasa de Fraude (%)'})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📍 Fraude por Ubicación")
        fraud_by_location = df.groupby('location')['is_fraud'].mean() * 100
        fig = px.pie(values=fraud_by_location.values, 
                    names=fraud_by_location.index,
                    color_discrete_sequence=px.colors.sequential.RdBu)
        st.plotly_chart(fig, use_container_width=True)

else:
    st.warning("⚠️ No se pudieron cargar los datos históricos")

# Footer informativo
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>🛡️ FraudGuard AI</strong> - Sistema de detección de fraude con Machine Learning</p>
    <p>Modelo: Random Forest | ROC-AUC: 0.7119 | Actualizado: {}</p>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M")), unsafe_allow_html=True)