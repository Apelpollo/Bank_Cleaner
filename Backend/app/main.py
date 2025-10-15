from fastapi import FastAPI
from pydantic import BaseModel
from app.services.cleaner import clean_text_with_ollama
from app.utils.loader import load_raw_data, save_cleaned_data
from app.services.lineage_tracker import track_lineage
from app.services.db import upload_to_postgres
from app.services.data_lakehouse import lakehouse
from app.services.data_warehouse import dw
from app.services.vector_db import vector_db
from app.services.mlops import mlops
from app.services.monitoring import monitoring, monitor_execution_time
from app.models.database import prisma
from app.routers import database
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import time
import math

app = FastAPI(
    title="Modelo Banco - Data Platform",
    description="Plataforma completa de datos con Data Lakehouse, DW, Vector DB y MLOps",
    version="2.0.0"
)

origins = [
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # or ["*"] para todos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Incluir routers
app.include_router(database.router)

# Inicializar sistema al arrancar
@app.on_event("startup")
async def startup_event():
    try:
        # Crear tablas SQLModel (estilo Prisma)
        prisma.create_all_tables()
        print("✅ Base de datos Prisma-style inicializada")
        
        # Crear schema del Data Warehouse
        dw.create_schema()
        
        monitoring.log_event("startup", {"message": "Sistema iniciado correctamente"})
    except Exception as e:
        monitoring.log_event("startup_error", {"error": str(e)})

@app.get("/")
def root():
    return {
        "message": "Data Platform Backend - Running",
        "version": "3.0.0",
        "features": {
            "prisma_style_orm": "SQLModel para operaciones CRUD",
            "data_lakehouse": "Bronze/Silver/Gold layers",
            "data_warehouse": "Dimensional schema",
            "vector_db": "Semantic search",
            "mlops": "Model training & deployment",
            "monitoring": "Prometheus metrics"
        },
        "endpoints": {
            "database": "/db/* - Operaciones CRUD estilo Prisma",
            "docs": "/docs - Documentación interactiva"
        }
    }

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return monitoring.get_health_status()

@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint"""
    return Response(
        content=monitoring.get_metrics(),
        media_type="text/plain"
    )

@app.post("/clean_all")
@monitor_execution_time("cleaning")
def clean_all_data():
    """Pipeline completo de procesamiento de datos"""
    start_time = time.time()
    
    print("🚀 Iniciando pipeline completo de datos...")
    monitoring.log_event("pipeline_start", {"type": "full_cleaning"})
    
    # 1. Cargar datos crudos
    df_raw = load_raw_data()
    print(f"📊 Datos cargados: {len(df_raw)} filas")
    
    # 2. Guardar en capa Bronze (Data Lakehouse)
    lakehouse.save_to_bronze(df_raw, "transactions")
    
    # 3. Limpiar datos
    df_cleaned = df_raw.copy()
    text_columns = ['notes']
    
    for col in text_columns:
        if col in df_cleaned.columns:
            print(f"🧹 Limpiando columna: {col}")
            df_cleaned[col] = df_cleaned[col].astype(str).apply(clean_text_with_ollama)
    
    # 4. Registrar lineage
    print("📝 Registrando lineage...")
    lineage = track_lineage(df_raw, df_cleaned)
    
    # 5. Guardar en capa Silver (Data Lakehouse)
    lakehouse.save_to_silver(df_cleaned, "transactions", lineage)
    
    # 6. Subir a Data Warehouse
    try:
        print("📤 Subiendo a Data Warehouse...")
        dw.load_from_dataframe(df_cleaned)
        print("✅ Datos cargados al DW")
    except Exception as e:
        print(f"⚠️ Error al cargar al DW: {e}")
    
    # 7. Indexar en Vector DB
    try:
        print("🔍 Indexando en Vector DB...")
        vector_db.index_transactions(df_cleaned)
        print("✅ Datos indexados en Vector DB")
    except Exception as e:
        print(f"⚠️ Error al indexar: {e}")
    
    # 8. Guardar también en PostgreSQL legacy
    try:
        upload_to_postgres(df_cleaned)
    except Exception as e:
        print(f"⚠️ Error al subir a PostgreSQL: {e}")
    
    # 9. Actualizar métricas
    for _, row in df_cleaned.iterrows():
        monitoring.record_transaction(
            amount=row.get('amount', 0),
            is_fraud=row.get('is_fraud', False)
        )
    
    duration = time.time() - start_time
    monitoring.log_event("pipeline_complete", {
        "duration_seconds": duration,
        "rows_processed": len(df_cleaned)
    })
    
    print(f"✅ Pipeline completado en {duration:.2f}s")
    
    # Limpiar lineage de valores NaN/infinitos para JSON
    clean_lineage = {}
    for key, value in lineage.items():
        if isinstance(value, (int, float)):
            # Reemplazar NaN e infinitos con 0
            if math.isnan(value) or math.isinf(value):
                clean_lineage[key] = 0
            else:
                clean_lineage[key] = value
        else:
            clean_lineage[key] = value
    
    return {
        "message": "Pipeline completo ejecutado",
        "lineage": clean_lineage,
        "rows_processed": len(df_cleaned),
        "duration_seconds": round(duration, 2),
        "layers": {
            "bronze": "✅ Datos crudos almacenados",
            "silver": "✅ Datos limpios almacenados",
            "data_warehouse": "✅ Cargado en esquema dimensional",
            "vector_db": "✅ Indexado para búsquedas semánticas"
        }
    }

 
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    """Chat inteligente con búsqueda semántica"""
    # Buscar en Vector DB
    try:
        results = vector_db.semantic_search(req.message, n_results=3)
        
        if results:
            context = "\n".join([r['document'] for r in results])
            prompt = f"Basándote en estos datos:\n{context}\n\nResponde a: {req.message}"
            response = clean_text_with_ollama(prompt)
        else:
            response = clean_text_with_ollama(req.message)
        
        return {"reply": response}
    except Exception as e:
        response = clean_text_with_ollama(req.message)
        return {"reply": response}

# ==================== VECTOR DB ENDPOINTS ====================

class SearchRequest(BaseModel):
    query: str
    n_results: int = 10
    filter_fraud: bool = None

@app.post("/vector/search")
def semantic_search(req: SearchRequest):
    """Búsqueda semántica en transacciones"""
    start_time = time.time()
    
    results = vector_db.semantic_search(
        req.query,
        n_results=req.n_results,
        filter_fraud=req.filter_fraud
    )
    
    duration = time.time() - start_time
    monitoring.record_vector_search_duration(duration)
    
    return {
        "query": req.query,
        "results": results,
        "count": len(results),
        "duration_seconds": duration
    }

@app.get("/vector/fraud_patterns")
def get_fraud_patterns():
    """Obtiene patrones de fraude detectados"""
    patterns = vector_db.get_fraud_patterns()
    return {
        "patterns": patterns,
        "count": len(patterns)
    }

@app.get("/vector/similar/{transaction_id}")
def find_similar(transaction_id: str, n_results: int = 5):
    """Encuentra transacciones similares"""
    similar = vector_db.find_similar_transactions(transaction_id, n_results)
    return {
        "transaction_id": transaction_id,
        "similar_transactions": similar,
        "count": len(similar)
    }

# ==================== MLOPS ENDPOINTS ====================

class TrainRequest(BaseModel):
    model_type: str = "random_forest"

@app.post("/mlops/train")
def train_model(req: TrainRequest):
    """Entrena un modelo de detección de fraude"""
    monitoring.log_event("model_training_start", {"model_type": req.model_type})
    
    try:
        # Cargar datos desde Silver layer
        df = lakehouse.get_latest_from_layer("silver", "transactions")
        
        # Entrenar modelo
        result = mlops.train_model(df, model_type=req.model_type)
        
        # Actualizar métricas
        monitoring.update_model_metrics(
            accuracy=result['metrics']['accuracy'],
            f1_score=result['metrics']['f1_score']
        )
        
        monitoring.log_event("model_training_complete", {
            "model_type": req.model_type,
            "metrics": result['metrics']
        })
        
        return result
        
    except Exception as e:
        monitoring.log_event("model_training_error", {"error": str(e)})
        raise

class PredictRequest(BaseModel):
    transaction_data: dict

@app.post("/mlops/predict")
def predict_fraud(req: PredictRequest):
    """Predice si una transacción es fraudulenta"""
    start_time = time.time()
    
    try:
        explanation = mlops.explain_prediction(req.transaction_data)
        
        duration = time.time() - start_time
        monitoring.record_prediction_duration(duration)
        
        return {
            **explanation,
            "duration_seconds": duration
        }
    except Exception as e:
        return {
            "error": str(e),
            "message": "Error al predecir. Asegúrate de que hay un modelo entrenado."
        }

@app.post("/mlops/predict_batch")
def predict_batch():
    """Predice fraude en un lote de transacciones"""
    try:
        # Cargar datos desde Silver
        df = lakehouse.get_latest_from_layer("silver", "transactions")
        
        # Predecir
        df_predictions = mlops.predict(df)
        
        # Guardar en capa Gold
        lakehouse.save_to_gold(df_predictions, "fraud_predictions")
        
        summary = {
            "total": len(df_predictions),
            "predicted_fraud": int(df_predictions['fraud_prediction'].sum()),
            "fraud_rate": float(df_predictions['fraud_prediction'].mean() * 100)
        }
        
        return {
            "message": "Predicciones completadas",
            "summary": summary,
            "sample_predictions": df_predictions[['transaction_id', 'fraud_prediction', 'fraud_score', 'fraud_risk']].head(10).to_dict('records')
        }
        
    except Exception as e:
        return {"error": str(e)}

@app.get("/mlops/models")
def list_models():
    """Lista todos los modelos entrenados"""
    comparison = mlops.compare_models()
    return {
        "models": comparison.to_dict('records') if not comparison.empty else []
    }

# ==================== DATA WAREHOUSE ENDPOINTS ====================

@app.post("/dw/aggregate_fraud")
def calculate_fraud_aggregates():
    """Calcula métricas agregadas de fraude"""
    try:
        dw.calculate_fraud_aggregates()
        return {"message": "Agregados calculados exitosamente"}
    except Exception as e:
        return {"error": str(e)}

@app.get("/dw/stats")
def get_warehouse_stats():
    """Obtiene estadísticas del Data Warehouse"""
    try:
        from sqlalchemy import text
        
        with dw.engine.connect() as conn:
            # Contar registros en cada tabla
            stats = {}
            
            tables = ['dim_cliente', 'dim_merchant', 'dim_tiempo', 'dim_ubicacion', 
                     'fact_transaccion', 'fact_fraude_agregado']
            
            for table in tables:
                try:
                    result = conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                    count = result.scalar()
                    stats[table] = count
                except:
                    stats[table] = 0
            
            return {"warehouse_stats": stats}
    except Exception as e:
        return {"error": str(e)}

# ==================== MONITORING ENDPOINTS ====================

@app.get("/monitoring/report")
def get_monitoring_report():
    """Genera reporte de monitoreo"""
    return monitoring.generate_report()

@app.get("/monitoring/events")
def get_recent_events(n: int = 50):
    """Obtiene eventos recientes"""
    events = monitoring.get_recent_events(n)
    return {
        "events": events,
        "count": len(events)
    }

# ==================== DATA LAKEHOUSE ENDPOINTS ====================

@app.get("/lakehouse/layers")
def get_lakehouse_info():
    """Información sobre las capas del Data Lakehouse"""
    import os
    
    def count_files(path):
        try:
            return len([f for f in os.listdir(path) if f.endswith('.parquet')])
        except:
            return 0
    
    return {
        "bronze": {
            "description": "Datos crudos sin procesar",
            "files": count_files("data/lakehouse/bronze")
        },
        "silver": {
            "description": "Datos limpios y validados",
            "files": count_files("data/lakehouse/silver")
        },
        "gold": {
            "description": "Datos agregados y optimizados",
            "files": count_files("data/lakehouse/gold")
        }
    }