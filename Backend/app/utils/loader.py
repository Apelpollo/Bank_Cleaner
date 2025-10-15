import pandas as pd
from pathlib import Path

# Rutas relativas al directorio raíz del proyecto (un nivel arriba de Backend)
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "synthetic_fraud_data.csv"
CLEANED_PATH = BASE_DIR / "data" / "cleaned" / "cleaned_transactions.csv"

def load_raw_data():
    return pd.read_csv(RAW_PATH)

def save_cleaned_data(df):
    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED_PATH, index=False)
    print(f"✅ Datos guardados en: {CLEANED_PATH}")
