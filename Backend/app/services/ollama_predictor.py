import pandas as pd
from app.services.cleaner import clean_text_with_ollama

# Cargar dataset
DATA_PATH = "data/synthetic_fraud_data.csv"
df = pd.read_csv(DATA_PATH)

def query_fraud_dataset(question: str) -> str:
    """
    Recibe una pregunta sobre fraude y responde usando los datos del CSV.
    """
    # Convertimos las primeras filas en texto para no saturar el prompt
    dataset_text = df.head(100).to_string()

    prompt = f"""
    Dataset de transacciones financieras (las primeras 100 filas):

    {dataset_text}

    Pregunta: {question}

    Responde de forma clara y concisa, enfocándote en fraude o patrones sospechosos.
    """

    response = clean_text_with_ollama(prompt)
    return response
