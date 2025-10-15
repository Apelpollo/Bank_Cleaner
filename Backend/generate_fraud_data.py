import csv 
import os 
from pathlib import Path

from iunr import lunr
from dotenv import load_dotenv


load_dotenv(override=True)
API_HOST = os.getenv("API_HOST")

API_HOST == "ollama":
    client = openai.OpenAI(base_url=os.environ["OLLAMA_ENDPOINT"], api_key="nokeyneeded")
    MODEL_NAME = os.environ["OLLAMA_MODEL"]

CSV_PATH = Path(__file__).with_name("synthetic_fraud_data.csv")
with CSV_PATH.open(newline="", encoding="utf-8") as file:
    reader = csv.reader(file)
    rows = list(reader)
documents = [{"id": (i + 1), "body": " ".join(row)} for i, row in enumerate(rows[1:])]
index = lunr(ref="id", fields=["body"], documents=documents)


user_query = input("preguntame algo sobre los datos: ")


results = index.search(user_query)
mathing_rows = [rows[int(result["ref"])] for result in results]

matches_table = " | ".join(rows[0]) + "\n" + " | ".join(" --- " for _ in range(len(rows[0]))) + "\n"
matches_table += "\n".join(" | ".join(row) for row in matching_rows)

SYSTEM_MESSAGE = """
Eres un asistente útil que responde preguntas sobre informacion de transacciones financieras. no debes
proporcionar ninguna información que no esté en las fuentes proporcionadas.
"""

response = client.chat.completions.create(
    model=MODEL_NAME,
    temperature=0.0,
    messages=[
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": f"{user_question}\nSources: {matches_table}"},