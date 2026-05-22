"""
Layer 6: Inference API
FastAPI endpoints для предсказаний в реальном времени
"""

import torch
import numpy as np
import logging
from typing import List, Dict, Optional
import json
import redis

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Движок для инференса с кэшированием"""
    
    def __init__(self, model_path: str, scaler_path: str, device: str = 'cpu',
                 cache_ttl: int = 300,
                 n_nodes: int = 50, hidden_dim: int = 32, n_layers: int = 2,
                 input_dim: int = 3, output_horizon: int = 6, window_size: int = 12):
        self.device = device
        self.cache_ttl = cache_ttl
        self.model = None
        self.scaler = None
        # Model config
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.input_dim = input_dim
        self.output_horizon = output_horizon
        self.window_size = window_size
        
        # Redis для кэширования
        try:
            self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
            self.redis_client.ping()
            logger.info("Redis подключён")
        except:
            self.redis_client = None
            logger.warning("Redis недоступен, кэширование отключено")
    
    def load_model(self, model_path: str):
        """Загрузить модель"""
        try:
            if model_path.endswith('.onnx'):
                import onnxruntime
                self.model = onnxruntime.InferenceSession(model_path)
                logger.info(f"ONNX модель загружена: {model_path}")
            else:
                # Try loading full model first, fall back to state_dict
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                if isinstance(checkpoint, dict):
                    # It's a state_dict — reconstruct model architecture
                    from model import GraphWaveNet
                    self.model = GraphWaveNet(
                        n_nodes=self.n_nodes,
                        input_dim=self.input_dim,
                        output_dim=self.input_dim,
                        hidden_dim=self.hidden_dim,
                        n_layers=self.n_layers,
                        window_size=self.window_size,
                        horizon=self.output_horizon
                    )
                    self.model.load_state_dict(checkpoint)
                    logger.info(f"State dict загружен в GraphWaveNet: {model_path}")
                else:
                    self.model = checkpoint
                    logger.info(f"PyTorch модель загружена: {model_path}")
                self.model.eval()
                self.model.to(self.device)
        except Exception as e:
            logger.error(f"Ошибка при загрузке модели: {e}")
    
    def load_scaler(self, scaler_path: str):
        """Загрузить нормализаторы"""
        import pickle
        try:
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            logger.info(f"Scalers загружены: {scaler_path}")
        except Exception as e:
            logger.error(f"Ошибка при загрузке scalers: {e}")
    
    def predict(self, X: np.ndarray, node_ids: Optional[List[int]] = None) -> Dict:
        """
        Сделать предсказание
        
        Args:
            X: input data (1, N, T, F) или (N, T, F)
            node_ids: список ID узлов для фильтра (если None - все узлы)
        
        Returns:
            dict с predictions и метаданными
        """
        # Проверить кэш
        cache_key = f"predictions:{hash(X.tobytes())}"
        if self.redis_client:
            cached = self.redis_client.get(cache_key)
            if cached:
                logger.info("Использован кэшированный результат")
                return json.loads(cached)
        
        # Подготовка входа
        if len(X.shape) == 3:
            X = np.expand_dims(X, 0)  # Add batch dim
        
        # Инференс
        with torch.no_grad():
            X_torch = torch.from_numpy(X).float().to(self.device)
            predictions = self.model(X_torch)
            predictions = predictions.cpu().numpy()
        
        # Денормализация
        if self.scaler:
            predictions = self._denormalize(predictions)
        
        # Фильтр по узлам
        if node_ids:
            predictions = predictions[:, node_ids, :]
        
        result = {
            'predictions': predictions.tolist(),
            'shape': predictions.shape,
            'timestamp': str(np.datetime64('now'))
        }
        
        # Кэшировать результат
        if self.redis_client:
            self.redis_client.setex(cache_key, self.cache_ttl, 
                                   json.dumps(result, default=str))
        
        return result
    
    def _denormalize(self, predictions: np.ndarray) -> np.ndarray:
        """Денормализировать предсказания"""
        # Реализация зависит от структуры scalers
        # predictions: (B, N, H)
        for node_id in range(predictions.shape[1]):
            if node_id in self.scaler:
                mean = self.scaler[node_id]['mean'][0]  # Скорость
                std = self.scaler[node_id]['std'][0] + 1e-8
                predictions[:, node_id, :] = predictions[:, node_id, :] * std + mean
        
        return predictions


class PredictionResponse:
    """Модель ответа API"""
    
    def __init__(self, node_id: int, horizon_steps: int, predictions: List[float],
                 confidence: float = 0.95):
        self.node_id = node_id
        self.horizon_steps = horizon_steps
        self.predictions = predictions
        self.confidence = confidence
    
    def to_dict(self) -> Dict:
        return {
            'node_id': self.node_id,
            'horizon_steps': self.horizon_steps,
            'predictions': self.predictions,
            'confidence': self.confidence,
            'unit': 'km/h'
        }


def format_predictions(raw_predictions: np.ndarray, node_ids: List[int]) -> List[Dict]:
    """Форматировать сырые предсказания для API"""
    results = []
    
    for i, node_id in enumerate(node_ids):
        pred = raw_predictions[0, i, :].tolist()
        results.append({
            'node_id': int(node_id),
            'predictions': pred,
            'horizon_minutes': [5 * (j + 1) for j in range(len(pred))]
        })
    
    return results


__all__ = ['InferenceEngine', 'PredictionResponse', 'format_predictions']
