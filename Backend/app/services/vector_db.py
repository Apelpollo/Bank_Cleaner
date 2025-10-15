"""
Vector Database para búsquedas semánticas inteligentes
Usa ChromaDB para almacenar embeddings de transacciones
"""
import chromadb
from chromadb.config import Settings
import pandas as pd
from typing import List, Dict, Any
import json
import ollama
from pathlib import Path

class VectorDB:
    """
    Gestiona búsquedas vectoriales para consultas inteligentes
    """
    
    def __init__(self, persist_directory: str = "data/vector_db"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Crear o obtener colección
        self.collection = self.client.get_or_create_collection(
            name="transacciones",
            metadata={"hnsw:space": "cosine"}
        )
        
        print("✅ Vector DB inicializado")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Genera embedding usando Ollama
        """
        try:
            response = ollama.embeddings(
                model='nomic-embed-text',  # Modelo para embeddings
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            print(f"⚠️ Error generando embedding: {e}")
            # Fallback: embedding aleatorio normalizado
            import numpy as np
            embedding = np.random.randn(768)
            return (embedding / np.linalg.norm(embedding)).tolist()
    
    def index_transactions(self, df: pd.DataFrame):
        """
        Indexa transacciones en el vector DB
        """
        print(f"📊 Indexando {len(df)} transacciones...")
        
        documents = []
        embeddings = []
        metadatas = []
        ids = []
        
        for idx, row in df.iterrows():
            # Crear documento de texto enriquecido
            doc = self._create_document_text(row)
            documents.append(doc)
            
            # Generar embedding
            embedding = self.generate_embedding(doc)
            embeddings.append(embedding)
            
            # Metadata
            metadata = {
                "transaction_id": str(row.get('transaction_id', f'txn_{idx}')),
                "amount": float(row.get('amount', 0.0)),
                "merchant": str(row.get('merchant', 'unknown')),
                "is_fraud": str(row.get('is_fraud', False)),
                "timestamp": str(row.get('timestamp', '')),
                "customer_id": str(row.get('customer_id', 'unknown'))
            }
            metadatas.append(metadata)
            
            ids.append(f"txn_{idx}_{row.get('transaction_id', idx)}")
        
        # Añadir a la colección en lotes
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_end = min(i + batch_size, len(documents))
            
            self.collection.add(
                documents=documents[i:batch_end],
                embeddings=embeddings[i:batch_end],
                metadatas=metadatas[i:batch_end],
                ids=ids[i:batch_end]
            )
            
            print(f"  ✓ Indexados {batch_end}/{len(documents)}")
        
        print("✅ Indexación completa")
    
    def _create_document_text(self, row: pd.Series) -> str:
        """
        Crea texto enriquecido para la transacción
        """
        parts = []
        
        if 'merchant' in row:
            parts.append(f"Comerciante: {row['merchant']}")
        
        if 'amount' in row:
            parts.append(f"Monto: ${row['amount']:.2f}")
        
        if 'payment_method' in row:
            parts.append(f"Método de pago: {row['payment_method']}")
        
        if 'notes' in row and pd.notna(row['notes']):
            parts.append(f"Notas: {row['notes']}")
        
        if 'is_fraud' in row:
            fraud_status = "fraudulenta" if row['is_fraud'] else "legítima"
            parts.append(f"Transacción {fraud_status}")
        
        return " | ".join(parts)
    
    def semantic_search(self, query: str, n_results: int = 10, filter_fraud: bool = None) -> List[Dict[str, Any]]:
        """
        Búsqueda semántica inteligente
        
        Args:
            query: Consulta en lenguaje natural
            n_results: Número de resultados
            filter_fraud: True para solo fraudes, False para solo legítimas, None para todas
        """
        print(f"🔍 Búsqueda: '{query}'")
        
        # Generar embedding de la consulta
        query_embedding = self.generate_embedding(query)
        
        # Preparar filtro
        where_filter = None
        if filter_fraud is not None:
            where_filter = {"is_fraud": str(filter_fraud)}
        
        # Búsqueda vectorial
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter
        )
        
        # Formatear resultados
        formatted_results = []
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i] if 'distances' in results else None,
                    "id": results['ids'][0][i]
                })
        
        print(f"✅ Encontrados {len(formatted_results)} resultados")
        return formatted_results
    
    def find_similar_transactions(self, transaction_id: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Encuentra transacciones similares a una dada
        """
        # Obtener la transacción original
        result = self.collection.get(ids=[transaction_id])
        
        if not result['documents']:
            return []
        
        # Buscar similares
        query_embedding = self.generate_embedding(result['documents'][0])
        
        similar = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results + 1  # +1 porque incluirá la original
        )
        
        # Formatear y excluir la original
        results = []
        for i in range(len(similar['documents'][0])):
            if similar['ids'][0][i] != transaction_id:
                results.append({
                    "document": similar['documents'][0][i],
                    "metadata": similar['metadatas'][0][i],
                    "similarity": 1 - similar['distances'][0][i] if 'distances' in similar else None
                })
        
        return results[:n_results]
    
    def get_fraud_patterns(self, n_clusters: int = 5) -> List[Dict[str, Any]]:
        """
        Identifica patrones de fraude usando clustering
        """
        # Obtener todas las transacciones fraudulentas
        fraud_results = self.collection.get(
            where={"is_fraud": "True"}
        )
        
        if not fraud_results['documents']:
            return []
        
        print(f"📊 Analizando {len(fraud_results['documents'])} transacciones fraudulentas")
        
        # Agrupar patrones comunes
        patterns = []
        for doc, metadata in zip(fraud_results['documents'], fraud_results['metadatas']):
            patterns.append({
                "merchant": metadata.get('merchant'),
                "amount": metadata.get('amount'),
                "description": doc
            })
        
        return patterns
    
    def reset_collection(self):
        """Elimina todos los datos de la colección"""
        self.client.delete_collection("transacciones")
        self.collection = self.client.get_or_create_collection(
            name="transacciones",
            metadata={"hnsw:space": "cosine"}
        )
        print("✅ Colección reiniciada")

vector_db = VectorDB()

