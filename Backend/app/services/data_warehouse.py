"""
Data Warehouse - Esquema dimensional para análisis de transacciones
"""
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import pandas as pd
from app.config import settings
from datetime import datetime

Base = declarative_base()

# ==================== DIMENSIONES ====================

class DimCliente(Base):
    """Dimensión de clientes"""
    __tablename__ = 'dim_cliente'
    
    cliente_id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id_original = Column(String(50), unique=True)
    customer_name = Column(String(200))
    customer_segment = Column(String(50))  # retail, corporate, premium
    fecha_creacion = Column(DateTime, default=datetime.now)

class DimMerchant(Base):
    """Dimensión de comerciantes"""
    __tablename__ = 'dim_merchant'
    
    merchant_id = Column(Integer, primary_key=True, autoincrement=True)
    merchant_name = Column(String(200))
    merchant_category = Column(String(100))
    merchant_country = Column(String(50))
    fecha_creacion = Column(DateTime, default=datetime.now)

class DimTiempo(Base):
    """Dimensión de tiempo"""
    __tablename__ = 'dim_tiempo'
    
    tiempo_id = Column(Integer, primary_key=True, autoincrement=True)
    fecha = Column(DateTime)
    año = Column(Integer)
    mes = Column(Integer)
    dia = Column(Integer)
    dia_semana = Column(String(20))
    trimestre = Column(Integer)
    es_fin_semana = Column(Boolean)

class DimUbicacion(Base):
    """Dimensión de ubicación"""
    __tablename__ = 'dim_ubicacion'
    
    ubicacion_id = Column(Integer, primary_key=True, autoincrement=True)
    pais = Column(String(50))
    ciudad = Column(String(100))
    codigo_postal = Column(String(20))
    latitud = Column(Float)
    longitud = Column(Float)

# ==================== HECHOS ====================

class FactTransaccion(Base):
    """Tabla de hechos de transacciones"""
    __tablename__ = 'fact_transaccion'
    
    transaccion_id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id_original = Column(String(100), unique=True)
    
    # Foreign Keys a dimensiones
    cliente_id = Column(Integer, ForeignKey('dim_cliente.cliente_id'))
    merchant_id = Column(Integer, ForeignKey('dim_merchant.merchant_id'))
    tiempo_id = Column(Integer, ForeignKey('dim_tiempo.tiempo_id'))
    ubicacion_id = Column(Integer, ForeignKey('dim_ubicacion.ubicacion_id'))
    
    # Métricas
    amount = Column(Float)
    is_fraud = Column(Boolean)
    fraud_score = Column(Float)  # Score de probabilidad de fraude
    
    # Atributos adicionales
    payment_method = Column(String(50))
    device_type = Column(String(50))
    transaction_status = Column(String(50))
    notes = Column(Text)
    
    fecha_carga = Column(DateTime, default=datetime.now)
    
    # Relationships
    cliente = relationship("DimCliente")
    merchant = relationship("DimMerchant")
    tiempo = relationship("DimTiempo")
    ubicacion = relationship("DimUbicacion")

class FactFraudeAgregado(Base):
    """Tabla de hechos agregada para métricas de fraude"""
    __tablename__ = 'fact_fraude_agregado'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    tiempo_id = Column(Integer, ForeignKey('dim_tiempo.tiempo_id'))
    merchant_id = Column(Integer, ForeignKey('dim_merchant.merchant_id'))
    
    total_transacciones = Column(Integer)
    total_fraudes = Column(Integer)
    tasa_fraude = Column(Float)
    monto_total = Column(Float)
    monto_fraude = Column(Float)
    
    fecha_calculo = Column(DateTime, default=datetime.now)

# ==================== DATA WAREHOUSE MANAGER ====================

class DataWarehouse:
    """Gestiona el Data Warehouse dimensional"""
    
    def __init__(self):
        self.engine = create_engine(settings.DATABASE_URL)
        self.Session = sessionmaker(bind=self.engine)
    
    def create_schema(self):
        """Crea todas las tablas del DW"""
        Base.metadata.create_all(self.engine)
        print("✅ Esquema del Data Warehouse creado")
    
    def load_from_dataframe(self, df: pd.DataFrame):
        """
        Carga datos desde un DataFrame al DW dimensional
        """
        session = self.Session()
        
        try:
            # Procesar cada transacción
            for _, row in df.iterrows():
                # 1. Insertar/obtener dimensión cliente
                cliente = self._get_or_create_cliente(session, row)
                
                # 2. Insertar/obtener dimensión merchant
                merchant = self._get_or_create_merchant(session, row)
                
                # 3. Insertar/obtener dimensión tiempo
                tiempo = self._get_or_create_tiempo(session, row)
                
                # 4. Insertar/obtener dimensión ubicación
                ubicacion = self._get_or_create_ubicacion(session, row)
                
                # 5. Insertar hecho de transacción
                self._insert_fact_transaccion(session, row, cliente, merchant, tiempo, ubicacion)
            
            session.commit()
            print(f"✅ {len(df)} transacciones cargadas al Data Warehouse")
            
        except Exception as e:
            session.rollback()
            print(f"❌ Error al cargar al DW: {e}")
            raise
        finally:
            session.close()
    
    def _get_or_create_cliente(self, session, row):
        customer_id = str(row.get('customer_id', 'UNKNOWN'))
        cliente = session.query(DimCliente).filter_by(customer_id_original=customer_id).first()
        
        if not cliente:
            cliente = DimCliente(
                customer_id_original=customer_id,
                customer_name=row.get('customer_name', 'Unknown'),
                customer_segment=row.get('customer_segment', 'retail')
            )
            session.add(cliente)
            session.flush()
        
        return cliente
    
    def _get_or_create_merchant(self, session, row):
        merchant_name = str(row.get('merchant', 'UNKNOWN'))
        merchant = session.query(DimMerchant).filter_by(merchant_name=merchant_name).first()
        
        if not merchant:
            merchant = DimMerchant(
                merchant_name=merchant_name,
                merchant_category=row.get('merchant_category', 'retail'),
                merchant_country=row.get('merchant_country', 'Unknown')
            )
            session.add(merchant)
            session.flush()
        
        return merchant
    
    def _get_or_create_tiempo(self, session, row):
        fecha = pd.to_datetime(row.get('timestamp', datetime.now()))
        
        tiempo = session.query(DimTiempo).filter_by(
            fecha=fecha.date()
        ).first()
        
        if not tiempo:
            tiempo = DimTiempo(
                fecha=fecha,
                año=fecha.year,
                mes=fecha.month,
                dia=fecha.day,
                dia_semana=fecha.strftime('%A'),
                trimestre=(fecha.month - 1) // 3 + 1,
                es_fin_semana=fecha.weekday() >= 5
            )
            session.add(tiempo)
            session.flush()
        
        return tiempo
    
    def _get_or_create_ubicacion(self, session, row):
        pais = str(row.get('country', 'Unknown'))
        ciudad = str(row.get('city', 'Unknown'))
        
        ubicacion = session.query(DimUbicacion).filter_by(
            pais=pais,
            ciudad=ciudad
        ).first()
        
        if not ubicacion:
            ubicacion = DimUbicacion(
                pais=pais,
                ciudad=ciudad,
                codigo_postal=row.get('postal_code', ''),
                latitud=row.get('latitude', 0.0),
                longitud=row.get('longitude', 0.0)
            )
            session.add(ubicacion)
            session.flush()
        
        return ubicacion
    
    def _insert_fact_transaccion(self, session, row, cliente, merchant, tiempo, ubicacion):
        transaction_id = str(row.get('transaction_id', f"TXN_{datetime.now().timestamp()}"))
        
        # Verificar si ya existe
        existing = session.query(FactTransaccion).filter_by(
            transaction_id_original=transaction_id
        ).first()
        
        if not existing:
            fact = FactTransaccion(
                transaction_id_original=transaction_id,
                cliente_id=cliente.cliente_id,
                merchant_id=merchant.merchant_id,
                tiempo_id=tiempo.tiempo_id,
                ubicacion_id=ubicacion.ubicacion_id,
                amount=float(row.get('amount', 0.0)),
                is_fraud=bool(row.get('is_fraud', False)),
                fraud_score=float(row.get('fraud_score', 0.0)),
                payment_method=str(row.get('payment_method', 'card')),
                device_type=str(row.get('device_type', 'web')),
                transaction_status=str(row.get('status', 'completed')),
                notes=str(row.get('notes', ''))
            )
            session.add(fact)
    
    def calculate_fraud_aggregates(self):
        """Calcula y guarda métricas agregadas de fraude"""
        session = self.Session()
        
        try:
            query = """
            INSERT INTO fact_fraude_agregado 
                (tiempo_id, merchant_id, total_transacciones, total_fraudes, 
                 tasa_fraude, monto_total, monto_fraude, fecha_calculo)
            SELECT 
                t.tiempo_id,
                m.merchant_id,
                COUNT(*) as total_transacciones,
                SUM(CASE WHEN f.is_fraud THEN 1 ELSE 0 END) as total_fraudes,
                AVG(CASE WHEN f.is_fraud THEN 1.0 ELSE 0.0 END) * 100 as tasa_fraude,
                SUM(f.amount) as monto_total,
                SUM(CASE WHEN f.is_fraud THEN f.amount ELSE 0 END) as monto_fraude,
                NOW() as fecha_calculo
            FROM fact_transaccion f
            JOIN dim_tiempo t ON f.tiempo_id = t.tiempo_id
            JOIN dim_merchant m ON f.merchant_id = m.merchant_id
            GROUP BY t.tiempo_id, m.merchant_id
            ON CONFLICT DO NOTHING
            """
            
            session.execute(query)
            session.commit()
            print("✅ Agregados de fraude calculados")
            
        except Exception as e:
            session.rollback()
            print(f"⚠️ Error al calcular agregados: {e}")
        finally:
            session.close()

dw = DataWarehouse()

