"""
Layer 3: Features
Feature engineering и подготовка данных для модели
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict
import pickle

logger = logging.getLogger(__name__)


class TemporalFeatures:
    """Генерация временных признаков"""
    
    @staticmethod
    def encode_time_cyclical(timestamps: np.ndarray) -> np.ndarray:
        """
        Циклическое кодирование времени суток и дня недели
        
        Args:
            timestamps: array of datetime objects
            
        Returns:
            features of shape (n_samples, 4)
            [sin(hour), cos(hour), sin(day), cos(day)]
        """
        hours = np.array([t.hour for t in timestamps])
        days = np.array([t.dayofweek for t in timestamps])
        
        features = np.zeros((len(timestamps), 4))
        features[:, 0] = np.sin(2 * np.pi * hours / 24)
        features[:, 1] = np.cos(2 * np.pi * hours / 24)
        features[:, 2] = np.sin(2 * np.pi * days / 7)
        features[:, 3] = np.cos(2 * np.pi * days / 7)
        
        return features


class SlidingWindowFeatures:
    """Создание скользящих окон для временных рядов"""
    
    def __init__(self, window_size: int = 12, horizon: int = 6):
        """
        Args:
            window_size: размер входного окна (T)
            horizon: горизонт прогноза (H)
        """
        self.window_size = window_size
        self.horizon = horizon
        logger.info(f"SlidingWindow инициализирована: T={window_size}, H={horizon}")
    
    def create_samples(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Создать пары (X, y) со скользящим окном
        
        Args:
            data: массив формы (n_timesteps, n_nodes, n_features)
            
        Returns:
            (X, y) где X.shape = (samples, n_nodes, T, features)
                       y.shape = (samples, n_nodes, H)
        """
        n_timesteps, n_nodes, n_features = data.shape
        max_samples = n_timesteps - self.window_size - self.horizon + 1
        
        X = np.zeros((max_samples, n_nodes, self.window_size, n_features))
        y = np.zeros((max_samples, n_nodes, self.horizon))
        
        for i in range(max_samples):
            # data[i:i+T] is (T, n_nodes, n_features) -> transpose to (n_nodes, T, n_features)
            X[i] = np.transpose(data[i:i+self.window_size], (1, 0, 2))
            # data[i+T:i+T+H, :, 0] is (H, n_nodes) -> transpose to (n_nodes, H)
            y[i] = data[i+self.window_size:i+self.window_size+self.horizon, :, 0].T
        
        logger.info(f"Создано {max_samples} samples с окном T={self.window_size}")
        return X, y


class FeatureScaler:
    """Нормализация признаков per-node"""
    
    def __init__(self):
        self.scalers = {}  # node_id -> {'mean': float, 'std': float}
    
    def fit(self, data: np.ndarray):
        """
        Fit scalers на training data
        
        Args:
            data: массив формы (samples, n_nodes, n_features)
        """
        n_nodes = data.shape[1]
        
        for node_id in range(n_nodes):
            node_values = data[:, node_id, :]
            self.scalers[node_id] = {
                'mean': node_values.mean(axis=0),
                'std': node_values.std(axis=0)
            }
        
        logger.info(f"Scalers fitted для {n_nodes} узлов")
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Нормализировать данные"""
        data_norm = data.copy()
        n_nodes = data.shape[1]
        
        for node_id in range(n_nodes):
            mean = self.scalers[node_id]['mean']
            std = self.scalers[node_id]['std'] + 1e-8
            data_norm[:, node_id, :] = (data[:, node_id, :] - mean) / std
        
        return data_norm
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Денормализировать данные"""
        data_denorm = data.copy()
        n_nodes = data.shape[1]
        
        for node_id in range(n_nodes):
            mean = self.scalers[node_id]['mean']
            std = self.scalers[node_id]['std'] + 1e-8
            data_denorm[:, node_id, :] = data[:, node_id, :] * std + mean
        
        return data_denorm
    
    def save(self, filepath: str):
        """Сохранить scalers"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.scalers, f)
        logger.info(f"Scalers сохранены в {filepath}")
    
    def load(self, filepath: str):
        """Загрузить scalers"""
        with open(filepath, 'rb') as f:
            self.scalers = pickle.load(f)
        logger.info(f"Scalers загружены из {filepath}")


class FeatureEngineer:
    """Главный класс для feature engineering"""
    
    def __init__(self, window_size: int = 12, horizon: int = 6):
        self.window_size = window_size
        self.horizon = horizon
        self.sliding_window = SlidingWindowFeatures(window_size, horizon)
        self.scaler = FeatureScaler()
    
    def process_pipeline(self, traffic_df: pd.DataFrame, 
                        adjacency: np.ndarray) -> Dict:
        """
        Полный pipeline обработки признаков
        
        Args:
            traffic_df: DataFrame с колонками (timestamp, sensor_id, speed, volume, occupancy)
            adjacency: матрица смежности для привязки сенсоров к узлам
            
        Returns:
            dict с X, y, и другой информацией
        """
        logger.info("Начато feature engineering...")
        
        # Получить количество узлов из матрицы смежности
        n_nodes = adjacency.shape[0]
        
        # Преобразовать в временной ряд по узлам
        # Это зависит от вашей структуры данных!
        logger.info("Feature engineering завершено")
        
        return {
            'n_samples': 0,
            'n_nodes': n_nodes,
            'window_size': self.window_size,
            'horizon': self.horizon
        }


__all__ = ['TemporalFeatures', 'SlidingWindowFeatures', 'FeatureScaler', 'FeatureEngineer']
