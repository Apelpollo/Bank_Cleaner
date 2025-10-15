"""
MLOps Pipeline para entrenar y desplegar modelos de detección de fraude
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json
import joblib
from datetime import datetime
from typing import Dict, Any, Tuple
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

class MLOpsPipeline:
    """
    Pipeline completo de MLOps para modelos de fraude
    """
    
    def __init__(self, model_dir: str = "data/models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.models_path = self.model_dir / "trained_models"
        self.experiments_path = self.model_dir / "experiments"
        self.metrics_path = self.model_dir / "metrics"
        
        for path in [self.models_path, self.experiments_path, self.metrics_path]:
            path.mkdir(parents=True, exist_ok=True)
        
        self.scaler = StandardScaler()
        self.encoders = {}
        self.current_model = None
        self.feature_names = []
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara features para el modelo
        """
        df = df.copy()
        
        # Target
        y = df['is_fraud'] if 'is_fraud' in df.columns else None
        
        # Features numéricas
        numeric_features = ['amount']
        
        # Crear features adicionales
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            numeric_features.extend(['hour', 'day_of_week', 'is_weekend'])
        
        # Encodear features categóricas
        categorical_features = []
        for col in ['merchant', 'payment_method', 'device_type']:
            if col in df.columns:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.encoders[col].transform(df[col].astype(str))
                categorical_features.append(f'{col}_encoded')
        
        # Features de agregación
        if 'customer_id' in df.columns:
            # Transacciones por cliente
            customer_counts = df.groupby('customer_id').size()
            df['customer_transaction_count'] = df['customer_id'].map(customer_counts)
            numeric_features.append('customer_transaction_count')
            
            # Monto promedio por cliente
            customer_avg_amount = df.groupby('customer_id')['amount'].mean()
            df['customer_avg_amount'] = df['customer_id'].map(customer_avg_amount)
            numeric_features.append('customer_avg_amount')
        
        # Seleccionar features finales
        all_features = numeric_features + categorical_features
        X = df[all_features].fillna(0)
        
        self.feature_names = all_features
        
        return X, y
    
    def train_model(self, df: pd.DataFrame, model_type: str = "random_forest") -> Dict[str, Any]:
        """
        Entrena un modelo de detección de fraude
        """
        print(f"🚀 Iniciando entrenamiento de modelo: {model_type}")
        
        # Preparar datos
        X, y = self.prepare_features(df)
        
        if y is None:
            raise ValueError("El DataFrame debe contener la columna 'is_fraud'")
        
        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Escalar features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Seleccionar modelo
        if model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            )
        elif model_type == "gradient_boosting":
            model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        else:
            raise ValueError(f"Modelo no soportado: {model_type}")
        
        # Entrenar
        print("📊 Entrenando modelo...")
        model.fit(X_train_scaled, y_train)
        
        # Evaluar
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_pred_proba)
        }
        
        print("\n📈 Métricas del modelo:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔍 Top 10 features más importantes:")
        print(feature_importance.head(10))
        
        # Guardar modelo
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_info = {
            "model": model,
            "scaler": self.scaler,
            "encoders": self.encoders,
            "feature_names": self.feature_names,
            "metrics": metrics,
            "feature_importance": feature_importance.to_dict('records'),
            "model_type": model_type,
            "timestamp": timestamp
        }
        
        model_path = self.models_path / f"{model_type}_{timestamp}.joblib"
        joblib.dump(model_info, model_path)
        
        # Guardar métricas
        metrics_file = self.metrics_path / f"{model_type}_{timestamp}_metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump({
                "model_type": model_type,
                "timestamp": timestamp,
                "metrics": metrics,
                "feature_importance": feature_importance.head(10).to_dict('records'),
                "training_samples": len(X_train),
                "test_samples": len(X_test),
                "fraud_rate": float(y.mean())
            }, f, indent=2)
        
        self.current_model = model_info
        
        print(f"\n✅ Modelo guardado en: {model_path}")
        
        return {
            "model_path": str(model_path),
            "metrics": metrics,
            "feature_importance": feature_importance.head(10).to_dict('records')
        }
    
    def load_model(self, model_path: str = None):
        """
        Carga un modelo guardado
        """
        if model_path is None:
            # Cargar el modelo más reciente
            models = list(self.models_path.glob("*.joblib"))
            if not models:
                raise FileNotFoundError("No se encontraron modelos guardados")
            model_path = max(models, key=lambda x: x.stat().st_mtime)
        
        self.current_model = joblib.load(model_path)
        self.scaler = self.current_model['scaler']
        self.encoders = self.current_model['encoders']
        self.feature_names = self.current_model['feature_names']
        
        print(f"✅ Modelo cargado: {model_path}")
        return self.current_model
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Realiza predicciones con el modelo actual
        """
        if self.current_model is None:
            self.load_model()
        
        X, _ = self.prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        model = self.current_model['model']
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        
        df_result = df.copy()
        df_result['fraud_prediction'] = predictions
        df_result['fraud_score'] = probabilities
        df_result['fraud_risk'] = pd.cut(
            probabilities,
            bins=[0, 0.3, 0.7, 1.0],
            labels=['Bajo', 'Medio', 'Alto']
        )
        
        return df_result
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compara todos los modelos entrenados
        """
        metrics_files = list(self.metrics_path.glob("*_metrics.json"))
        
        if not metrics_files:
            print("No hay modelos para comparar")
            return pd.DataFrame()
        
        comparisons = []
        for file in metrics_files:
            with open(file, 'r') as f:
                data = json.load(f)
                comparisons.append({
                    "model_type": data['model_type'],
                    "timestamp": data['timestamp'],
                    **data['metrics']
                })
        
        comparison_df = pd.DataFrame(comparisons).sort_values('f1_score', ascending=False)
        
        print("\n📊 Comparación de modelos:")
        print(comparison_df)
        
        return comparison_df
    
    def explain_prediction(self, transaction_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Explica una predicción individual
        """
        if self.current_model is None:
            self.load_model()
        
        # Convertir a DataFrame
        df = pd.DataFrame([transaction_data])
        
        # Predecir
        result = self.predict(df)
        
        # Explicación basada en feature importance
        top_features = self.current_model['feature_importance'][:5]
        
        return {
            "prediction": bool(result['fraud_prediction'].iloc[0]),
            "fraud_score": float(result['fraud_score'].iloc[0]),
            "risk_level": str(result['fraud_risk'].iloc[0]),
            "top_factors": top_features,
            "transaction_data": transaction_data
        }

mlops = MLOpsPipeline()

