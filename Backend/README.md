# 🏦 Modelo Banco - Plataforma de Datos Completa

Plataforma integral de datos para detección de fraude bancario con arquitectura moderna de Data Lakehouse, Data Warehouse, Vector DB y MLOps.

## 🎯 Requisitos Cumplidos

### ✅ 1. Data Lakehouse
Almacena datos en arquitectura de tres capas:
- **Bronze**: Datos crudos sin procesar (formato Parquet)
- **Silver**: Datos limpios y validados con lineage
- **Gold**: Datos agregados y optimizados para análisis

### ✅ 2. Data Warehouse
Esquema dimensional tipo estrella con:
- **Dimensiones**: Cliente, Merchant, Tiempo, Ubicación
- **Hechos**: Transacciones, Agregados de Fraude
- Base de datos: PostgreSQL

### ✅ 3. Vector Database
Búsquedas vectoriales inteligentes usando ChromaDB:
- Búsqueda semántica en lenguaje natural
- Detección de patrones de fraude
- Búsqueda de transacciones similares

### ✅ 4. MLOps
Pipeline completo de Machine Learning:
- Entrenamiento de modelos (Random Forest, Gradient Boosting)
- Versionado de modelos
- Predicciones en batch y tiempo real
- Métricas y comparación de modelos
- Explicabilidad de predicciones

### ✅ 5. Trazabilidad (Lineage)
Sistema automatizado de trazabilidad:
- Tracking de transformaciones de datos
- Registro de cambios por columna
- Metadata completa en cada capa

### ✅ 6. Monitoreo y Observabilidad
Sistema completo de observabilidad:
- Métricas de Prometheus
- Health checks
- Logging estructurado
- Métricas de sistema (CPU, memoria, disco)
- Métricas de negocio (transacciones, fraude)
- Reportes automáticos

## 📋 Requisitos

```bash
Python 3.8+
PostgreSQL 12+
Ollama (para LLM y embeddings)
```

## 🚀 Instalación

### 1. Instalar dependencias

```bash
cd Backend
pip install -r requirements.txt
```

### 2. Configurar variables de entorno

Crear archivo `.env`:

```env
# Aplicación
APP_NAME=ModeloBanco
APP_ENV=development
APP_PORT=8000

# Base de datos
DB_USER=postgres
DB_PASSWORD=tu_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=modelo_banco
DATABASE_URL=postgresql://postgres:tu_password@localhost:5432/modelo_banco

# Ollama
OLLAMA_MODEL=llama2
OLLAMA_URL=http://localhost:11434

# Seguridad
SECRET_KEY=tu_secret_key_aqui
```

### 3. Iniciar Ollama

```bash
# Instalar modelo para embeddings
ollama pull nomic-embed-text

# Instalar modelo para chat
ollama pull llama2
```

### 4. Crear base de datos

```sql
CREATE DATABASE modelo_banco;
```

### 5. Iniciar servidor

```bash
uvicorn app.main:app --reload --port 8000
```

## 📚 API Endpoints

### Sistema

- `GET /` - Información del sistema
- `GET /health` - Health check
- `GET /metrics` - Métricas Prometheus

### Pipeline de Datos

- `POST /clean_all` - Ejecuta pipeline completo de procesamiento

### Data Lakehouse

- `GET /lakehouse/layers` - Info de capas Bronze/Silver/Gold

### Data Warehouse

- `GET /dw/stats` - Estadísticas del DW
- `POST /dw/aggregate_fraud` - Calcula agregados de fraude

### Vector DB (Búsquedas Inteligentes)

- `POST /vector/search` - Búsqueda semántica
  ```json
  {
    "query": "transacciones sospechosas de más de $5000",
    "n_results": 10,
    "filter_fraud": true
  }
  ```

- `GET /vector/fraud_patterns` - Patrones de fraude
- `GET /vector/similar/{transaction_id}` - Transacciones similares

### MLOps

- `POST /mlops/train` - Entrena modelo
  ```json
  {
    "model_type": "random_forest"
  }
  ```

- `POST /mlops/predict` - Predice fraude individual
  ```json
  {
    "transaction_data": {
      "amount": 1500.0,
      "merchant": "Amazon",
      "payment_method": "credit_card"
    }
  }
  ```

- `POST /mlops/predict_batch` - Predicciones en batch
- `GET /mlops/models` - Lista modelos entrenados

### Chat Inteligente

- `POST /chat` - Chat con búsqueda semántica
  ```json
  {
    "message": "¿Cuáles son las transacciones más sospechosas?"
  }
  ```

### Monitoreo

- `GET /monitoring/report` - Reporte completo del sistema
- `GET /monitoring/events` - Eventos recientes

## 🏗️ Arquitectura

```
┌─────────────────────────────────────────────────────────┐
│                    API REST (FastAPI)                   │
└─────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
┌───────▼────────┐  ┌──────▼──────┐  ┌────────▼─────────┐
│  Data Lakehouse│  │ Vector DB   │  │   Data Warehouse │
│  (Parquet)     │  │ (ChromaDB)  │  │   (PostgreSQL)   │
│                │  │             │  │                  │
│ ┌────────────┐ │  │ - Semantic  │  │ ┌──────────────┐ │
│ │  Bronze    │ │  │   Search    │  │ │ Dim_Cliente  │ │
│ │  (Raw)     │ │  │ - Embeddings│  │ │ Dim_Merchant │ │
│ └────────────┘ │  │ - Patterns  │  │ │ Dim_Tiempo   │ │
│ ┌────────────┐ │  └─────────────┘  │ │ Dim_Ubicacion│ │
│ │  Silver    │ │                   │ └──────────────┘ │
│ │  (Clean)   │ │  ┌──────────────┐ │ ┌──────────────┐ │
│ └────────────┘ │  │    MLOps     │ │ │Fact_Transac  │ │
│ ┌────────────┐ │  │              │ │ │Fact_Agregado │ │
│ │  Gold      │ │  │ - Training   │ │ └──────────────┘ │
│ │  (Curated) │ │  │ - Prediction │ └──────────────────┘
│ └────────────┘ │  │ - Versioning │
└────────────────┘  └──────────────┘
        │                   │
        └───────────────────┼───────────────────┐
                            │                   │
                ┌───────────▼────────┐  ┌──────▼──────┐
                │   Monitoring       │  │  Lineage    │
                │   (Prometheus)     │  │  Tracker    │
                └────────────────────┘  └─────────────┘
```

## 🔧 Flujo de Trabajo Típico

### 1. Procesar Datos

```bash
curl -X POST http://localhost:8000/clean_all
```

Esto:
- ✅ Guarda datos crudos en Bronze
- ✅ Limpia datos con Ollama
- ✅ Guarda datos limpios en Silver
- ✅ Carga al Data Warehouse dimensional
- ✅ Indexa en Vector DB
- ✅ Registra lineage y métricas

### 2. Entrenar Modelo

```bash
curl -X POST http://localhost:8000/mlops/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "random_forest"}'
```

### 3. Hacer Predicciones

```bash
curl -X POST http://localhost:8000/mlops/predict_batch
```

### 4. Búsqueda Inteligente

```bash
curl -X POST http://localhost:8000/vector/search \
  -H "Content-Type: application/json" \
  -d '{"query": "transacciones fraudulentas en Amazon", "n_results": 5}'
```

### 5. Monitorear Sistema

```bash
# Health check
curl http://localhost:8000/health

# Métricas Prometheus
curl http://localhost:8000/metrics

# Reporte completo
curl http://localhost:8000/monitoring/report
```

## 📊 Métricas Disponibles

### Métricas de Negocio
- `transactions_total` - Total de transacciones por estado
- `fraud_detections_total` - Total de fraudes detectados
- `transaction_amount_usd` - Distribución de montos

### Métricas de Sistema
- `system_cpu_usage_percent` - Uso de CPU
- `system_memory_usage_percent` - Uso de memoria
- `system_disk_usage_percent` - Uso de disco

### Métricas de Procesamiento
- `data_cleaning_duration_seconds` - Duración de limpieza
- `model_prediction_duration_seconds` - Duración de predicciones
- `vector_search_duration_seconds` - Duración de búsquedas

### Métricas de Modelo
- `model_accuracy` - Accuracy del modelo
- `model_f1_score` - F1 Score del modelo

### Métricas de Calidad
- `data_quality_score` - Score de calidad de datos (0-100)

## 🐳 Docker

```bash
docker build -t modelo-banco .
docker run -p 8000:8000 modelo-banco
```

## 📈 Integración con Grafana

Para visualizar las métricas:

1. Instalar Prometheus
2. Configurar scraping de `http://localhost:8000/metrics`
3. Crear dashboards en Grafana

Ejemplo de configuración Prometheus:

```yaml
scrape_configs:
  - job_name: 'modelo_banco'
    scrape_interval: 15s
    static_configs:
      - targets: ['localhost:8000']
```

## 🧪 Testing

```bash
# Tests unitarios
pytest tests/

# Tests de integración
pytest tests/integration/
```

## 📝 Logs

Los logs se guardan en:
- `data/logs/app.log` - Logs de aplicación
- `data/logs/events.jsonl` - Eventos del sistema
- `data/logs/reports/` - Reportes de monitoreo

## 🔐 Seguridad

- Autenticación JWT (implementar según necesidad)
- Rate limiting
- Validación de inputs con Pydantic
- Variables de entorno para secretos

## 🚀 Próximos Pasos

- [ ] Implementar autenticación
- [ ] Agregar tests automatizados
- [ ] Configurar CI/CD
- [ ] Deploy en Kubernetes
- [ ] Dashboard web para visualización
- [ ] Alertas automáticas

## 📞 Soporte

Para problemas o preguntas, crear un issue en el repositorio.

## 📄 Licencia

MIT

