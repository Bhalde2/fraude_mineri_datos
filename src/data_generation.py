# src/data_generation_fixed.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_fraud_data(n=15000):
    np.random.seed(42)
    
    print("Generando datos de fraude...")
    
    # Generar fechas realistas
    start_date = datetime.now() - timedelta(days=30)
    dates = []
    for i in range(n):
        random_hours = np.random.randint(0, 24*30)
        dates.append(start_date + timedelta(hours=random_hours))
    
    # Generar montos con distribución realista
    amounts = np.round(np.random.exponential(150, n), 2)
    
    # Asegurar algunos montos altos
    high_amount_indices = np.random.choice(n, size=int(n*0.1), replace=False)
    amounts[high_amount_indices] = np.round(np.random.uniform(500, 2000, len(high_amount_indices)), 2)
    
    data = {
        'timestamp': dates,
        'amount': amounts,
        'location': np.random.choice(['Norte', 'Sur', 'Este', 'Oeste', 'Centro'], n),
        'previous_attempts': np.random.poisson(1.5, n),
        'operation_type': np.random.choice(['online', 'presencial', 'cajero'], n, p=[0.6, 0.3, 0.1]),
        'user_age': np.random.randint(18, 80, n),
        'device_type': np.random.choice(['mobile', 'desktop', 'tablet'], n, p=[0.7, 0.2, 0.1])
    }
    
    df = pd.DataFrame(data)
    
    print("Creando patrones de fraude...")
    
    # Crear fraudes basados en reglas
    fraud_probability = np.zeros(n)
    
    # Regla 1: Montos altos + múltiples intentos + online
    mask1 = (df['amount'] > 500) & (df['previous_attempts'] > 3) & (df['operation_type'] == 'online')
    fraud_probability[mask1] += 0.4
    
    # Regla 2: Transacciones nocturnas altas
    hour = pd.to_datetime(df['timestamp']).dt.hour
    mask2 = (df['amount'] > 800) & ((hour >= 22) | (hour <= 6))
    fraud_probability[mask2] += 0.3
    
    # Regla 3: Usuarios jóvenes + mobile + montos medios-altos
    mask3 = (df['amount'] > 300) & (df['user_age'] < 25) & (df['device_type'] == 'mobile')
    fraud_probability[mask3] += 0.2
    
    # Regla 4: Ubicaciones específicas + online
    mask4 = (df['amount'] > 600) & (df['location'].isin(['Este', 'Norte'])) & (df['operation_type'] == 'online')
    fraud_probability[mask4] += 0.2
    
    # Ruido aleatorio
    fraud_probability += np.random.uniform(-0.1, 0.1, n)
    fraud_probability = np.clip(fraud_probability, 0, 0.8)
    
    # Generar fraudes
    df['is_fraud'] = (np.random.random(n) < fraud_probability).astype(int)
    
    # Asegurar mínimo 3% de fraudes
    current_fraud_rate = df['is_fraud'].mean()
    if current_fraud_rate < 0.03:
        needed_frauds = int(n * 0.03) - df['is_fraud'].sum()
        if needed_frauds > 0:
            # Convertir las transacciones más sospechosas en fraudes
            suspicious_indices = fraud_probability.argsort()[-needed_frauds:]
            df.loc[suspicious_indices, 'is_fraud'] = 1
    
    # Añadir características de tiempo
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    
    return df

if __name__ == "__main__":
    try:
        # Asegurar que el directorio existe
        os.makedirs('data', exist_ok=True)
        
        output_path = 'data/synthetic_fraud_data.csv'
        
        print("Generando dataset de 15,000 transacciones...")
        df = generate_fraud_data(15000)
        
        # Guardar datos
        print(f"Guardando en {output_path}...")
        df.to_csv(output_path, index=False)
        
        # Verificar que se guardó
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"Archivo guardado: {file_size} bytes")
            
            # Mostrar estadísticas
            print("\nESTADISTICAS GENERADAS:")
            print(f"Total registros: {len(df):,}")
            print(f"Fraudes: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.2f}%)")
            print(f"Monto promedio: ${df['amount'].mean():.2f}")
            print(f"Monto maximo: ${df['amount'].max():.2f}")
            
            print("\nDistribucion por ubicacion:")
            print(df['location'].value_counts())
            
        else:
            print("ERROR: No se pudo crear el archivo")
            
    except Exception as e:
        print(f"ERROR: {e}")