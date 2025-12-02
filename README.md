# 🕵️ Sistema de Detección de Fraudes - Minería de Datos

Proyecto de machine learning para detección de transacciones fraudulentas en tiempo real.

## 📁 Estructura del Proyecto

\\\
fraude_mineri_datos/
├── src/                    # Código fuente principal
│   ├── api.py             # API FastAPI para predicciones
│   ├── dashboard.py       # Dashboard Streamlit
│   ├── preprocessing.py   # Preprocesamiento de datos
│   ├── model_training.py  # Entrenamiento de modelos
│   └── data_generation.py # Generación de datos sintéticos
├── tests/                  # Pruebas unitarias
│   ├── test_api.py        # Tests para la API
│   ├── test_model.py      # Tests para el modelo
│   └── test_preprocessing.py # Tests de preprocesamiento
├── models/                 # Modelos entrenados (git-ignored)
├── requirements.txt        # Dependencias de Python
└── .gitignore             # Archivos excluidos de Git
\\\

## 🚀 Instalación

1. **Clonar repositorio:**
\\\ash
git clone https://github.com/Bhalde2/fraude_mineri_datos.git
cd fraude_mineri_datos
\\\

2. **Crear entorno virtual (recomendado):**
\\\ash
python -m venv fraud_env
fraud_env\Scripts\activate  # Windows
# source fraud_env/bin/activate  # Linux/Mac
\\\

3. **Instalar dependencias:**
\\\ash
pip install -r requirements.txt
\\\

## 📊 Uso

### 🔌 API de Predicción (FastAPI)
\\\ash
# Iniciar servidor de API
uvicorn src.api:app --reload --port 8000
\\\

Acceder a: http://localhost:8000/docs

### 📈 Dashboard (Streamlit)
\\\ash
# Iniciar dashboard
streamlit run src/dashboard.py
\\\

### 🧪 Ejecutar Tests
\\\ash
# Todos los tests
pytest tests/

# Tests específicos
pytest tests/test_api.py -v
pytest tests/test_model.py -v
\\\

## 🧠 Características del Modelo

- **Algoritmo:** Random Forest Classifier
- **Características:** amount, location, previous_attempts, operation_type, user_age, device_type
- **Salida:** Probabilidad de fraude (0-1) y clasificación binaria

## 📋 Endpoints de la API

- \GET /health\ - Verificar estado del servicio
- \POST /predict\ - Predecir si una transacción es fraudulenta

### Ejemplo de solicitud:
\\\json
{
  \"amount\": 150.0,
  \"location\": \"Norte\",
  \"previous_attempts\": 2,
  \"operation_type\": \"online\",
  \"user_age\": 35,
  \"device_type\": \"mobile\",
  \"timestamp\": \"2024-01-15T14:30:00\"
}
\\\

## 🛠️ Tecnologías Utilizadas

- **Python 3.11**
- **FastAPI** - Framework web rápido
- **Streamlit** - Dashboard interactivo
- **Scikit-learn** - Machine Learning
- **Pandas & NumPy** - Manipulación de datos
- **Pytest** - Testing
- **Joblib** - Serialización de modelos

## 📝 Licencia

MIT
