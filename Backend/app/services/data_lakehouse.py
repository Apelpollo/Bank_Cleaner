"""
Data Lakehouse Manager - Arquitectura de capas Bronze/Silver/Gold
"""
from pathlib import Path
import pandas as pd
import json
from datetime import datetime
from typing import Dict, Any

class DataLakehouse:
    """
    Gestiona la arquitectura de Data Lakehouse con tres capas:
    - Bronze: Datos crudos sin procesar
    - Silver: Datos limpios y validados
    - Gold: Datos agregados y optimizados para análisis
    """
    
    def __init__(self, base_path: str = "data/lakehouse"):
        self.base_path = Path(base_path)
        self.bronze_path = self.base_path / "bronze"
        self.silver_path = self.base_path / "silver"
        self.gold_path = self.base_path / "gold"
        
        # Crear directorios
        for path in [self.bronze_path, self.silver_path, self.gold_path]:
            path.mkdir(parents=True, exist_ok=True)
    
    def save_to_bronze(self, df: pd.DataFrame, source: str) -> str:
        """
        Guarda datos crudos en capa Bronze
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{source}_{timestamp}.parquet"
        filepath = self.bronze_path / filename
        
        # Guardar en formato Parquet (más eficiente que CSV)
        df.to_parquet(filepath, index=False, compression='snappy')
        
        # Guardar metadata
        metadata = {
            "source": source,
            "timestamp": timestamp,
            "rows": len(df),
            "columns": list(df.columns),
            "file": str(filepath)
        }
        
        metadata_path = self.bronze_path / f"{source}_{timestamp}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Datos guardados en Bronze: {filepath}")
        return str(filepath)
    
    def save_to_silver(self, df: pd.DataFrame, source: str, lineage: Dict[str, Any]) -> str:
        """
        Guarda datos limpios en capa Silver
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{source}_cleaned_{timestamp}.parquet"
        filepath = self.silver_path / filename
        
        df.to_parquet(filepath, index=False, compression='snappy')
        
        # Guardar metadata con lineage
        metadata = {
            "source": source,
            "timestamp": timestamp,
            "rows": len(df),
            "columns": list(df.columns),
            "file": str(filepath),
            "lineage": lineage,
            "quality_score": self._calculate_quality_score(df)
        }
        
        metadata_path = self.silver_path / f"{source}_cleaned_{timestamp}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Datos guardados en Silver: {filepath}")
        return str(filepath)
    
    def save_to_gold(self, df: pd.DataFrame, analysis_type: str) -> str:
        """
        Guarda datos agregados en capa Gold
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{analysis_type}_{timestamp}.parquet"
        filepath = self.gold_path / filename
        
        df.to_parquet(filepath, index=False, compression='snappy')
        
        metadata = {
            "analysis_type": analysis_type,
            "timestamp": timestamp,
            "rows": len(df),
            "columns": list(df.columns),
            "file": str(filepath)
        }
        
        metadata_path = self.gold_path / f"{analysis_type}_{timestamp}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Datos guardados en Gold: {filepath}")
        return str(filepath)
    
    def _calculate_quality_score(self, df: pd.DataFrame) -> float:
        """
        Calcula score de calidad de datos
        """
        total_cells = df.shape[0] * df.shape[1]
        null_cells = df.isnull().sum().sum()
        completeness = 1 - (null_cells / total_cells)
        return round(completeness * 100, 2)
    
    def get_latest_from_layer(self, layer: str, source: str = None) -> pd.DataFrame:
        """
        Obtiene el archivo más reciente de una capa
        """
        layer_map = {
            "bronze": self.bronze_path,
            "silver": self.silver_path,
            "gold": self.gold_path
        }
        
        path = layer_map.get(layer)
        if not path:
            raise ValueError(f"Capa inválida: {layer}")
        
        # Buscar archivos parquet
        pattern = f"{source}*.parquet" if source else "*.parquet"
        files = list(path.glob(pattern))
        
        if not files:
            raise FileNotFoundError(f"No se encontraron archivos en {layer}")
        
        # Obtener el más reciente
        latest_file = max(files, key=lambda x: x.stat().st_mtime)
        return pd.read_parquet(latest_file)

lakehouse = DataLakehouse()

