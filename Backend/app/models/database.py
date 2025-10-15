"""
Models de base de datos usando SQLModel (estilo Prisma)
SQLModel es el ORM recomendado para FastAPI
"""
from sqlmodel import SQLModel, Field, Relationship, create_engine, Session, select
from typing import Optional, List
from datetime import datetime
from pydantic import ConfigDict


# ==================== MODELOS ====================

class Cliente(SQLModel, table=True):
    """Modelo de Cliente"""
    __tablename__ = "clientes"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: str = Field(unique=True, index=True)
    customer_name: str
    customer_segment: str = "retail"
    created_at: datetime = Field(default_factory=datetime.now)
    
    # Relaciones
    transacciones: List["Transaccion"] = Relationship(back_populates="cliente")


class Merchant(SQLModel, table=True):
    """Modelo de Merchant"""
    __tablename__ = "merchants"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    merchant_name: str = Field(unique=True, index=True)
    merchant_category: str
    merchant_country: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    
    # Relaciones
    transacciones: List["Transaccion"] = Relationship(back_populates="merchant")


class Transaccion(SQLModel, table=True):
    """Modelo de Transacción"""
    __tablename__ = "transacciones"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    transaction_id: str = Field(unique=True, index=True)
    
    # Foreign Keys
    cliente_id: Optional[int] = Field(default=None, foreign_key="clientes.id")
    merchant_id: Optional[int] = Field(default=None, foreign_key="merchants.id")
    
    # Datos de la transacción
    amount: float
    payment_method: str = "card"
    device_type: str = "web"
    timestamp: datetime = Field(default_factory=datetime.now)
    
    # Fraude
    is_fraud: bool = False
    fraud_score: Optional[float] = None
    fraud_risk: Optional[str] = None  # Bajo, Medio, Alto
    
    # Metadata
    notes: Optional[str] = None
    status: str = "completed"
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: Optional[datetime] = None
    
    # Relaciones
    cliente: Optional[Cliente] = Relationship(back_populates="transacciones")
    merchant: Optional[Merchant] = Relationship(back_populates="transacciones")


class ModeloML(SQLModel, table=True):
    """Registro de modelos ML entrenados"""
    __tablename__ = "modelos_ml"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    model_name: str
    model_type: str  # random_forest, gradient_boosting
    version: str
    
    # Métricas
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    
    # Metadata
    training_samples: int
    features_used: str  # JSON string
    model_path: str
    
    # Estado
    is_active: bool = False
    
    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now)


class EventoSistema(SQLModel, table=True):
    """Log de eventos del sistema"""
    __tablename__ = "eventos_sistema"
    
    id: Optional[int] = Field(default=None, primary_key=True)
    event_type: str  # pipeline_start, model_training, prediction, error
    description: str
    details: Optional[str] = None  # JSON string
    severity: str = "info"  # info, warning, error
    timestamp: datetime = Field(default_factory=datetime.now)


# ==================== DATABASE MANAGER (estilo Prisma) ====================

class PrismaClient:
    """
    Cliente de base de datos estilo Prisma
    Proporciona una API limpia para operaciones CRUD
    """
    
    def __init__(self, database_url: str = None):
        # Usar DATABASE_URL del entorno o default a SQLite
        if database_url is None:
            import os
            database_url = os.getenv("DATABASE_URL", "postgresql://postgres:paconseguirjale@localhost:5432/bankclean")
        
        self.engine = create_engine(
            database_url,
            echo=False,  # True para debug SQL
            connect_args={"check_same_thread": False} if "sqlite" in database_url else {}
        )
        self.database_url = database_url
        print(f"🗄️ Conectado a: {database_url.split('@')[-1] if '@' in database_url else database_url}")
    
    def create_all_tables(self):
        """Crea todas las tablas (equivalente a prisma migrate)"""
        SQLModel.metadata.create_all(self.engine)
        print("✅ Tablas creadas exitosamente")
    
    def get_session(self) -> Session:
        """Obtiene una sesión de base de datos"""
        return Session(self.engine)
    
    # ==================== CLIENTES ====================
    
    def create_cliente(self, customer_id: str, customer_name: str, 
                      customer_segment: str = "retail") -> Cliente:
        """Crea un nuevo cliente"""
        with self.get_session() as session:
            cliente = Cliente(
                customer_id=customer_id,
                customer_name=customer_name,
                customer_segment=customer_segment
            )
            session.add(cliente)
            session.commit()
            session.refresh(cliente)
            return cliente
    
    def get_cliente(self, cliente_id: int) -> Optional[Cliente]:
        """Obtiene un cliente por ID"""
        with self.get_session() as session:
            return session.get(Cliente, cliente_id)
    
    def get_cliente_by_customer_id(self, customer_id: str) -> Optional[Cliente]:
        """Obtiene un cliente por customer_id"""
        with self.get_session() as session:
            statement = select(Cliente).where(Cliente.customer_id == customer_id)
            return session.exec(statement).first()
    
    def get_all_clientes(self, limit: int = 100, offset: int = 0) -> List[Cliente]:
        """Obtiene todos los clientes con paginación"""
        with self.get_session() as session:
            statement = select(Cliente).offset(offset).limit(limit)
            return list(session.exec(statement).all())
    
    def update_cliente(self, cliente_id: int, **kwargs) -> Optional[Cliente]:
        """Actualiza un cliente"""
        with self.get_session() as session:
            cliente = session.get(Cliente, cliente_id)
            if cliente:
                for key, value in kwargs.items():
                    setattr(cliente, key, value)
                session.add(cliente)
                session.commit()
                session.refresh(cliente)
            return cliente
    
    def delete_cliente(self, cliente_id: int) -> bool:
        """Elimina un cliente"""
        with self.get_session() as session:
            cliente = session.get(Cliente, cliente_id)
            if cliente:
                session.delete(cliente)
                session.commit()
                return True
            return False
    
    # ==================== MERCHANTS ====================
    
    def create_merchant(self, merchant_name: str, merchant_category: str,
                       merchant_country: Optional[str] = None) -> Merchant:
        """Crea un nuevo merchant"""
        with self.get_session() as session:
            merchant = Merchant(
                merchant_name=merchant_name,
                merchant_category=merchant_category,
                merchant_country=merchant_country
            )
            session.add(merchant)
            session.commit()
            session.refresh(merchant)
            return merchant
    
    def get_merchant(self, merchant_id: int) -> Optional[Merchant]:
        """Obtiene un merchant por ID"""
        with self.get_session() as session:
            return session.get(Merchant, merchant_id)
    
    def get_merchant_by_name(self, merchant_name: str) -> Optional[Merchant]:
        """Obtiene un merchant por nombre"""
        with self.get_session() as session:
            statement = select(Merchant).where(Merchant.merchant_name == merchant_name)
            return session.exec(statement).first()
    
    def get_all_merchants(self, limit: int = 100, offset: int = 0) -> List[Merchant]:
        """Obtiene todos los merchants"""
        with self.get_session() as session:
            statement = select(Merchant).offset(offset).limit(limit)
            return list(session.exec(statement).all())
    
    # ==================== TRANSACCIONES ====================
    
    def create_transaccion(self, transaction_id: str, cliente_id: int,
                          merchant_id: int, amount: float, **kwargs) -> Transaccion:
        """Crea una nueva transacción"""
        with self.get_session() as session:
            transaccion = Transaccion(
                transaction_id=transaction_id,
                cliente_id=cliente_id,
                merchant_id=merchant_id,
                amount=amount,
                **kwargs
            )
            session.add(transaccion)
            session.commit()
            session.refresh(transaccion)
            return transaccion
    
    def get_transaccion(self, transaccion_id: int) -> Optional[Transaccion]:
        """Obtiene una transacción por ID"""
        with self.get_session() as session:
            return session.get(Transaccion, transaccion_id)
    
    def get_transaccion_by_transaction_id(self, transaction_id: str) -> Optional[Transaccion]:
        """Obtiene una transacción por transaction_id"""
        with self.get_session() as session:
            statement = select(Transaccion).where(Transaccion.transaction_id == transaction_id)
            return session.exec(statement).first()
    
    def get_all_transacciones(self, limit: int = 100, offset: int = 0,
                             include_cliente: bool = False,
                             include_merchant: bool = False) -> List[Transaccion]:
        """Obtiene todas las transacciones con paginación"""
        with self.get_session() as session:
            statement = select(Transaccion).offset(offset).limit(limit)
            transacciones = list(session.exec(statement).all())
            
            # Eager loading si se solicita
            if include_cliente or include_merchant:
                for t in transacciones:
                    if include_cliente and t.cliente_id:
                        t.cliente = session.get(Cliente, t.cliente_id)
                    if include_merchant and t.merchant_id:
                        t.merchant = session.get(Merchant, t.merchant_id)
            
            return transacciones
    
    def get_transacciones_by_cliente(self, cliente_id: int, 
                                     limit: int = 100) -> List[Transaccion]:
        """Obtiene transacciones de un cliente"""
        with self.get_session() as session:
            statement = select(Transaccion).where(
                Transaccion.cliente_id == cliente_id
            ).limit(limit)
            return list(session.exec(statement).all())
    
    def get_transacciones_fraudulentas(self, limit: int = 100) -> List[Transaccion]:
        """Obtiene solo transacciones fraudulentas"""
        with self.get_session() as session:
            statement = select(Transaccion).where(
                Transaccion.is_fraud == True
            ).limit(limit)
            return list(session.exec(statement).all())
    
    def update_transaccion(self, transaccion_id: int, **kwargs) -> Optional[Transaccion]:
        """Actualiza una transacción"""
        with self.get_session() as session:
            transaccion = session.get(Transaccion, transaccion_id)
            if transaccion:
                for key, value in kwargs.items():
                    setattr(transaccion, key, value)
                transaccion.updated_at = datetime.now()
                session.add(transaccion)
                session.commit()
                session.refresh(transaccion)
            return transaccion
    
    def count_transacciones(self) -> int:
        """Cuenta total de transacciones"""
        with self.get_session() as session:
            statement = select(Transaccion)
            return len(list(session.exec(statement).all()))
    
    # ==================== MODELOS ML ====================
    
    def create_modelo_ml(self, model_name: str, model_type: str, version: str,
                        accuracy: float, precision: float, recall: float,
                        f1_score: float, roc_auc: float, training_samples: int,
                        features_used: str, model_path: str) -> ModeloML:
        """Registra un nuevo modelo ML"""
        with self.get_session() as session:
            modelo = ModeloML(
                model_name=model_name,
                model_type=model_type,
                version=version,
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                roc_auc=roc_auc,
                training_samples=training_samples,
                features_used=features_used,
                model_path=model_path
            )
            session.add(modelo)
            session.commit()
            session.refresh(modelo)
            return modelo
    
    def get_modelo_activo(self) -> Optional[ModeloML]:
        """Obtiene el modelo activo actual"""
        with self.get_session() as session:
            statement = select(ModeloML).where(ModeloML.is_active == True)
            return session.exec(statement).first()
    
    def set_modelo_activo(self, modelo_id: int) -> bool:
        """Activa un modelo (desactiva los demás)"""
        with self.get_session() as session:
            # Desactivar todos
            statement = select(ModeloML)
            modelos = session.exec(statement).all()
            for m in modelos:
                m.is_active = False
                session.add(m)
            
            # Activar el seleccionado
            modelo = session.get(ModeloML, modelo_id)
            if modelo:
                modelo.is_active = True
                session.add(modelo)
                session.commit()
                return True
            return False
    
    # ==================== EVENTOS ====================
    
    def create_evento(self, event_type: str, description: str,
                     details: Optional[str] = None, severity: str = "info") -> EventoSistema:
        """Registra un evento del sistema"""
        with self.get_session() as session:
            evento = EventoSistema(
                event_type=event_type,
                description=description,
                details=details,
                severity=severity
            )
            session.add(evento)
            session.commit()
            session.refresh(evento)
            return evento
    
    def get_eventos_recientes(self, limit: int = 50) -> List[EventoSistema]:
        """Obtiene eventos recientes"""
        with self.get_session() as session:
            statement = select(EventoSistema).order_by(
                EventoSistema.timestamp.desc()
            ).limit(limit)
            return list(session.exec(statement).all())


# Instancia global (singleton)
prisma = PrismaClient()

