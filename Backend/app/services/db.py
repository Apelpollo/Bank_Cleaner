from sqlalchemy import create_engine
import pandas as pd
from app.config import settings

engine = create_engine(settings.DATABASE_URL)

def upload_to_postgres(df: pd.DataFrame, table_name="transactions_clean"):
    df.to_sql(table_name, con=engine, if_exists="append", index=False)
    print(f"✅ Datos subidos a PostgreSQL en {table_name}")
