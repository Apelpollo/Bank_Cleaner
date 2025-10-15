"""
Endpoints REST para operaciones de base de datos estilo Prisma
"""
from fastapi import APIRouter, HTTPException, Query
from typing import List, Optional
from pydantic import BaseModel
from app.models.database import prisma, Cliente, Merchant, Transaccion, ModeloML
from datetime import datetime

router = APIRouter(prefix="/db", tags=["Database"])

# ==================== SCHEMAS ====================

class ClienteCreate(BaseModel):
    customer_id: str
    customer_name: str
    customer_segment: str = "retail"

class ClienteUpdate(BaseModel):
    customer_name: Optional[str] = None
    customer_segment: Optional[str] = None

class MerchantCreate(BaseModel):
    merchant_name: str
    merchant_category: str
    merchant_country: Optional[str] = None

class TransaccionCreate(BaseModel):
    transaction_id: str
    customer_id: str  # Se buscará o creará
    merchant_name: str  # Se buscará o creará
    amount: float
    payment_method: str = "card"
    device_type: str = "web"
    is_fraud: bool = False
    fraud_score: Optional[float] = None
    notes: Optional[str] = None

class TransaccionUpdate(BaseModel):
    is_fraud: Optional[bool] = None
    fraud_score: Optional[float] = None
    fraud_risk: Optional[str] = None
    status: Optional[str] = None

# ==================== CLIENTES ====================

@router.post("/clientes", response_model=Cliente)
def create_cliente(data: ClienteCreate):
    """Crea un nuevo cliente"""
    try:
        cliente = prisma.create_cliente(
            customer_id=data.customer_id,
            customer_name=data.customer_name,
            customer_segment=data.customer_segment
        )
        return cliente
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/clientes", response_model=List[Cliente])
def get_clientes(
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0)
):
    """Obtiene lista de clientes con paginación"""
    return prisma.get_all_clientes(limit=limit, offset=offset)

@router.get("/clientes/{cliente_id}", response_model=Cliente)
def get_cliente(cliente_id: int):
    """Obtiene un cliente por ID"""
    cliente = prisma.get_cliente(cliente_id)
    if not cliente:
        raise HTTPException(status_code=404, detail="Cliente no encontrado")
    return cliente

@router.put("/clientes/{cliente_id}", response_model=Cliente)
def update_cliente(cliente_id: int, data: ClienteUpdate):
    """Actualiza un cliente"""
    update_data = data.model_dump(exclude_unset=True)
    cliente = prisma.update_cliente(cliente_id, **update_data)
    if not cliente:
        raise HTTPException(status_code=404, detail="Cliente no encontrado")
    return cliente

@router.delete("/clientes/{cliente_id}")
def delete_cliente(cliente_id: int):
    """Elimina un cliente"""
    success = prisma.delete_cliente(cliente_id)
    if not success:
        raise HTTPException(status_code=404, detail="Cliente no encontrado")
    return {"message": "Cliente eliminado exitosamente"}

# ==================== MERCHANTS ====================

@router.post("/merchants", response_model=Merchant)
def create_merchant(data: MerchantCreate):
    """Crea un nuevo merchant"""
    try:
        merchant = prisma.create_merchant(
            merchant_name=data.merchant_name,
            merchant_category=data.merchant_category,
            merchant_country=data.merchant_country
        )
        return merchant
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/merchants", response_model=List[Merchant])
def get_merchants(
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0)
):
    """Obtiene lista de merchants"""
    return prisma.get_all_merchants(limit=limit, offset=offset)

@router.get("/merchants/{merchant_id}", response_model=Merchant)
def get_merchant(merchant_id: int):
    """Obtiene un merchant por ID"""
    merchant = prisma.get_merchant(merchant_id)
    if not merchant:
        raise HTTPException(status_code=404, detail="Merchant no encontrado")
    return merchant

# ==================== TRANSACCIONES ====================

@router.post("/transacciones", response_model=Transaccion)
def create_transaccion(data: TransaccionCreate):
    """
    Crea una nueva transacción
    Crea automáticamente cliente y merchant si no existen
    """
    try:
        # Buscar o crear cliente
        cliente = prisma.get_cliente_by_customer_id(data.customer_id)
        if not cliente:
            cliente = prisma.create_cliente(
                customer_id=data.customer_id,
                customer_name=f"Cliente {data.customer_id}"
            )
        
        # Buscar o crear merchant
        merchant = prisma.get_merchant_by_name(data.merchant_name)
        if not merchant:
            merchant = prisma.create_merchant(
                merchant_name=data.merchant_name,
                merchant_category="retail"
            )
        
        # Crear transacción
        transaccion = prisma.create_transaccion(
            transaction_id=data.transaction_id,
            cliente_id=cliente.id,
            merchant_id=merchant.id,
            amount=data.amount,
            payment_method=data.payment_method,
            device_type=data.device_type,
            is_fraud=data.is_fraud,
            fraud_score=data.fraud_score,
            notes=data.notes
        )
        return transaccion
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/transacciones", response_model=List[Transaccion])
def get_transacciones(
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0),
    fraud_only: bool = Query(False, description="Solo transacciones fraudulentas"),
    include_relations: bool = Query(False, description="Incluir cliente y merchant")
):
    """Obtiene lista de transacciones"""
    if fraud_only:
        return prisma.get_transacciones_fraudulentas(limit=limit)
    
    return prisma.get_all_transacciones(
        limit=limit,
        offset=offset,
        include_cliente=include_relations,
        include_merchant=include_relations
    )

@router.get("/transacciones/{transaccion_id}", response_model=Transaccion)
def get_transaccion(transaccion_id: int):
    """Obtiene una transacción por ID"""
    transaccion = prisma.get_transaccion(transaccion_id)
    if not transaccion:
        raise HTTPException(status_code=404, detail="Transacción no encontrada")
    return transaccion

@router.get("/transacciones/by-transaction-id/{transaction_id}", response_model=Transaccion)
def get_transaccion_by_transaction_id(transaction_id: str):
    """Obtiene una transacción por transaction_id"""
    transaccion = prisma.get_transaccion_by_transaction_id(transaction_id)
    if not transaccion:
        raise HTTPException(status_code=404, detail="Transacción no encontrada")
    return transaccion

@router.put("/transacciones/{transaccion_id}", response_model=Transaccion)
def update_transaccion(transaccion_id: int, data: TransaccionUpdate):
    """Actualiza una transacción"""
    update_data = data.model_dump(exclude_unset=True)
    transaccion = prisma.update_transaccion(transaccion_id, **update_data)
    if not transaccion:
        raise HTTPException(status_code=404, detail="Transacción no encontrada")
    return transaccion

@router.get("/transacciones/cliente/{cliente_id}", response_model=List[Transaccion])
def get_transacciones_by_cliente(
    cliente_id: int,
    limit: int = Query(100, le=1000)
):
    """Obtiene transacciones de un cliente específico"""
    return prisma.get_transacciones_by_cliente(cliente_id, limit=limit)

# ==================== ESTADÍSTICAS ====================

@router.get("/stats")
def get_database_stats():
    """Obtiene estadísticas de la base de datos"""
    with prisma.get_session() as session:
        from sqlmodel import select, func
        
        total_clientes = len(prisma.get_all_clientes(limit=100000))
        total_merchants = len(prisma.get_all_merchants(limit=100000))
        total_transacciones = prisma.count_transacciones()
        
        # Transacciones fraudulentas
        fraud_transacciones = len(prisma.get_transacciones_fraudulentas(limit=100000))
        fraud_rate = (fraud_transacciones / total_transacciones * 100) if total_transacciones > 0 else 0
        
        return {
            "total_clientes": total_clientes,
            "total_merchants": total_merchants,
            "total_transacciones": total_transacciones,
            "transacciones_fraudulentas": fraud_transacciones,
            "tasa_fraude": round(fraud_rate, 2),
            "modelo_activo": prisma.get_modelo_activo()
        }

# ==================== MODELOS ML ====================

@router.get("/modelos", response_model=List[ModeloML])
def get_modelos():
    """Lista todos los modelos ML registrados"""
    with prisma.get_session() as session:
        from sqlmodel import select
        statement = select(ModeloML)
        return list(session.exec(statement).all())

@router.get("/modelos/activo", response_model=Optional[ModeloML])
def get_modelo_activo():
    """Obtiene el modelo activo actual"""
    return prisma.get_modelo_activo()

@router.post("/modelos/{modelo_id}/activate")
def activate_modelo(modelo_id: int):
    """Activa un modelo específico"""
    success = prisma.set_modelo_activo(modelo_id)
    if not success:
        raise HTTPException(status_code=404, detail="Modelo no encontrado")
    return {"message": "Modelo activado exitosamente"}

# ==================== EVENTOS ====================

@router.get("/eventos")
def get_eventos(limit: int = Query(50, le=500)):
    """Obtiene eventos recientes del sistema"""
    return prisma.get_eventos_recientes(limit=limit)

@router.post("/eventos")
def create_evento(
    event_type: str,
    description: str,
    details: Optional[str] = None,
    severity: str = "info"
):
    """Registra un nuevo evento"""
    evento = prisma.create_evento(event_type, description, details, severity)
    return evento

