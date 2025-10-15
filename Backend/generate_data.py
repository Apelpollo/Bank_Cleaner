import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configurar seed para reproducibilidad
np.random.seed(42)

# Generar 1000 transacciones
n_transactions = 1000

# Generar datos
data = {
    'transaction_id': [f'TXN{str(i).zfill(6)}' for i in range(1, n_transactions + 1)],
    'customer_id': np.random.randint(1000, 9999, n_transactions),
    'amount': np.random.exponential(scale=100, size=n_transactions).round(2),
    'merchant': np.random.choice([
        'Amazon', 'Walmart', 'Target', 'Starbucks', 'McDonalds',
        'Shell Gas', 'Uber', 'Netflix', 'Apple Store', 'Best Buy',
        'Home Depot', 'CVS Pharmacy', 'Walgreens', 'Costco', 'Whole Foods'
    ], n_transactions),
    'category': np.random.choice([
        'Shopping', 'Food & Dining', 'Gas', 'Entertainment',
        'Travel', 'Healthcare', 'Utilities', 'Groceries'
    ], n_transactions),
    'location': np.random.choice([
        'New York, NY', 'Los Angeles, CA', 'Chicago, IL', 'Houston, TX',
        'Phoenix, AZ', 'Philadelphia, PA', 'San Antonio, TX', 'San Diego, CA',
        'Dallas, TX', 'San Jose, CA', 'Austin, TX', 'Jacksonville, FL'
    ], n_transactions),
}

# Añadir timestamps
start_date = datetime.now() - timedelta(days=30)
data['timestamp'] = [start_date + timedelta(
    days=np.random.randint(0, 30),
    hours=np.random.randint(0, 24),
    minutes=np.random.randint(0, 60)
) for _ in range(n_transactions)]

# Crear DataFrame
df = pd.DataFrame(data)

# Generar etiquetas de fraude (10% fraude)
fraud_indices = np.random.choice(df.index, size=int(n_transactions * 0.1), replace=False)
df['is_fraud'] = 0
df.loc[fraud_indices, 'is_fraud'] = 1

# Para transacciones fraudulentas, hacer montos más altos
df.loc[fraud_indices, 'amount'] = np.random.uniform(500, 5000, len(fraud_indices)).round(2)

# Añadir algunas columnas con datos "sucios" que necesiten limpieza
df['notes'] = np.random.choice([
    'Normal transaction', 'Verified purchase', 'Customer called to confirm',
    'Suspicious activity!!!', 'URGENT - check this', 'possible fraud?',
    'Transaction OK', 'User verified', 'All good', 'Check ASAP'
], n_transactions)

# Ordenar por timestamp
df = df.sort_values('timestamp').reset_index(drop=True)

# Guardar CSV
output_path = '../data/raw/synthetic_fraud_data.csv'
df.to_csv(output_path, index=False)

print(f"✅ Datos generados exitosamente: {output_path}")
print(f"📊 Total transacciones: {len(df)}")
print(f"🚨 Transacciones fraudulentas: {df['is_fraud'].sum()}")
print(f"✅ Transacciones legítimas: {len(df) - df['is_fraud'].sum()}")
print(f"\nPrimeras filas:")
print(df.head())


