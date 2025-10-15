"""
Sistema de Monitoreo y Observabilidad
Métricas, logging y health checks
"""
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry, generate_latest
from datetime import datetime
import time
import json
from pathlib import Path
from typing import Dict, Any
import psutil
import logging
from functools import wraps

# Crear directorio de logs si no existe
Path("data/logs").mkdir(parents=True, exist_ok=True)

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/logs/app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

class MonitoringSystem:
    """
    Sistema completo de monitoreo y observabilidad
    """
    
    def __init__(self):
        # Crear directorio de logs
        Path("data/logs").mkdir(parents=True, exist_ok=True)
        
        # Registry de Prometheus
        self.registry = CollectorRegistry()
        
        # Métricas de transacciones
        self.transactions_total = Counter(
            'transactions_total',
            'Total de transacciones procesadas',
            ['status'],
            registry=self.registry
        )
        
        self.fraud_detections = Counter(
            'fraud_detections_total',
            'Total de fraudes detectados',
            registry=self.registry
        )
        
        self.transaction_amount = Histogram(
            'transaction_amount_usd',
            'Monto de transacciones en USD',
            buckets=[10, 50, 100, 500, 1000, 5000, 10000],
            registry=self.registry
        )
        
        # Métricas de procesamiento
        self.cleaning_duration = Histogram(
            'data_cleaning_duration_seconds',
            'Duración de limpieza de datos',
            registry=self.registry
        )
        
        self.model_prediction_duration = Histogram(
            'model_prediction_duration_seconds',
            'Duración de predicciones del modelo',
            registry=self.registry
        )
        
        self.vector_search_duration = Histogram(
            'vector_search_duration_seconds',
            'Duración de búsquedas vectoriales',
            registry=self.registry
        )
        
        # Métricas de sistema
        self.cpu_usage = Gauge(
            'system_cpu_usage_percent',
            'Uso de CPU del sistema',
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'system_memory_usage_percent',
            'Uso de memoria del sistema',
            registry=self.registry
        )
        
        self.disk_usage = Gauge(
            'system_disk_usage_percent',
            'Uso de disco del sistema',
            registry=self.registry
        )
        
        # Métricas de calidad de datos
        self.data_quality_score = Gauge(
            'data_quality_score',
            'Score de calidad de datos (0-100)',
            registry=self.registry
        )
        
        # Métricas de modelo
        self.model_accuracy = Gauge(
            'model_accuracy',
            'Accuracy del modelo actual',
            registry=self.registry
        )
        
        self.model_f1_score = Gauge(
            'model_f1_score',
            'F1 Score del modelo actual',
            registry=self.registry
        )
    
    def record_transaction(self, amount: float, is_fraud: bool, status: str = "completed"):
        """
        Registra una transacción procesada
        """
        self.transactions_total.labels(status=status).inc()
        self.transaction_amount.observe(amount)
        
        if is_fraud:
            self.fraud_detections.inc()
        
        logger.info(f"Transacción registrada: amount=${amount}, fraud={is_fraud}, status={status}")
    
    def record_cleaning_duration(self, duration: float):
        """
        Registra duración de limpieza de datos
        """
        self.cleaning_duration.observe(duration)
        logger.info(f"Limpieza completada en {duration:.2f} segundos")
    
    def record_prediction_duration(self, duration: float):
        """
        Registra duración de predicción
        """
        self.model_prediction_duration.observe(duration)
    
    def record_vector_search_duration(self, duration: float):
        """
        Registra duración de búsqueda vectorial
        """
        self.vector_search_duration.observe(duration)
    
    def update_system_metrics(self):
        """
        Actualiza métricas del sistema
        """
        self.cpu_usage.set(psutil.cpu_percent(interval=1))
        self.memory_usage.set(psutil.virtual_memory().percent)
        self.disk_usage.set(psutil.disk_usage('/').percent)
    
    def update_data_quality(self, score: float):
        """
        Actualiza score de calidad de datos
        """
        self.data_quality_score.set(score)
        logger.info(f"Calidad de datos: {score:.2f}%")
    
    def update_model_metrics(self, accuracy: float, f1_score: float):
        """
        Actualiza métricas del modelo
        """
        self.model_accuracy.set(accuracy)
        self.model_f1_score.set(f1_score)
        logger.info(f"Métricas del modelo actualizadas: accuracy={accuracy:.4f}, f1={f1_score:.4f}")
    
    def get_metrics(self) -> str:
        """
        Obtiene métricas en formato Prometheus
        """
        return generate_latest(self.registry)
    
    def get_health_status(self) -> Dict[str, Any]:
        """
        Obtiene estado de salud del sistema
        """
        self.update_system_metrics()
        
        health = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "system": {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').percent
            },
            "services": {
                "database": self._check_database(),
                "vector_db": self._check_vector_db(),
                "ollama": self._check_ollama()
            }
        }
        
        # Determinar estado general
        if health["system"]["cpu_percent"] > 90 or health["system"]["memory_percent"] > 90:
            health["status"] = "degraded"
        
        if not all(health["services"].values()):
            health["status"] = "unhealthy"
        
        return health
    
    def _check_database(self) -> bool:
        """Verifica conexión a base de datos"""
        try:
            from app.services.db import engine
            with engine.connect() as conn:
                return True
        except:
            return False
    
    def _check_vector_db(self) -> bool:
        """Verifica Vector DB"""
        try:
            from app.services.vector_db import vector_db
            return vector_db.client is not None
        except:
            return False
    
    def _check_ollama(self) -> bool:
        """Verifica servicio Ollama"""
        try:
            import ollama
            ollama.list()
            return True
        except:
            return False
    
    def log_event(self, event_type: str, details: Dict[str, Any]):
        """
        Registra un evento importante
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "details": details
        }
        
        # Log a archivo
        logger.info(f"EVENT: {event_type} - {json.dumps(details)}")
        
        # Guardar en archivo de eventos
        events_file = Path("data/logs/events.jsonl")
        with open(events_file, 'a') as f:
            f.write(json.dumps(event) + '\n')
    
    def get_recent_events(self, n: int = 100) -> list:
        """
        Obtiene eventos recientes
        """
        events_file = Path("data/logs/events.jsonl")
        
        if not events_file.exists():
            return []
        
        events = []
        with open(events_file, 'r') as f:
            for line in f:
                events.append(json.loads(line))
        
        return events[-n:]
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Genera reporte de estado del sistema
        """
        health = self.get_health_status()
        recent_events = self.get_recent_events(20)
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "health": health,
            "recent_events": recent_events,
            "system_info": {
                "cpu_count": psutil.cpu_count(),
                "total_memory_gb": psutil.virtual_memory().total / (1024**3),
                "total_disk_gb": psutil.disk_usage('/').total / (1024**3)
            }
        }
        
        # Guardar reporte
        report_file = Path("data/logs/reports") / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Reporte generado: {report_file}")
        
        return report

# Instancia global
monitoring = MonitoringSystem()

# Decorador para medir tiempo de ejecución
def monitor_execution_time(metric_name: str):
    """
    Decorador para monitorear tiempo de ejecución
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                duration = time.time() - start_time
                
                if metric_name == "cleaning":
                    monitoring.record_cleaning_duration(duration)
                elif metric_name == "prediction":
                    monitoring.record_prediction_duration(duration)
                elif metric_name == "vector_search":
                    monitoring.record_vector_search_duration(duration)
                
                return result
            except Exception as e:
                duration = time.time() - start_time
                logger.error(f"Error en {func.__name__}: {e}")
                raise
        
        return wrapper
    return decorator

