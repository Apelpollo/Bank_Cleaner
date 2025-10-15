import pandas as pd
import duckdb

df = pd.read_csv("synthetic_fraud_data.csv")
duckdb.sql("CREATE TABLE IF NOT EXISTS transactions AS SELECT * FROM df")
duckdb.sql("COPY transactions TO 'transactions.parquet' (FORMAT PARQUET)")

from ollama import Ollama
ollama = Ollama()

cleaned_df = ollama.clean_data(df)  # Limpieza automática
lineage_log = []
for col in df.columns:
    changes = df[col] != cleaned_df[col]
    lineage_log.append({"column": col, "changes": changes.sum()})
