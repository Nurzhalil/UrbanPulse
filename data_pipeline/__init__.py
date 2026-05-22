"""
Layer 1: Data Pipeline
Сбор, валидация и хранение данных трафика
"""

import logging
from typing import Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


class DataCollector:
    """Сбор данных из различных источников"""
    
    def __init__(self, data_path: str = "./data/raw"):
        self.data_path = data_path
        logger.info(f"DataCollector инициализирован. Путь: {data_path}")
    
    def load_traffic_data(self, filepath: str) -> pd.DataFrame:
        """
        Загрузить исторические данные трафика
        
        Args:
            filepath: путь к CSV файлу
            
        Returns:
            DataFrame с колонками: timestamp, sensor_id, speed, volume, occupancy
        """
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df.sort_values('timestamp')
    
    def load_weather_data(self, filepath: str) -> pd.DataFrame:
        """Загрузить данные о погоде"""
        return pd.read_csv(filepath, parse_dates=['timestamp'])
    
    def load_events_data(self, filepath: str) -> pd.DataFrame:
        """Загрузить информацию о событиях (праздники, события)"""
        return pd.read_csv(filepath, parse_dates=['date'])


class DataValidator:
    """Валидация качества данных"""
    
    @staticmethod
    def check_missing_values(df: pd.DataFrame, threshold: float = 0.2) -> dict:
        """
        Проверить пропуски в данных
        
        Args:
            df: DataFrame
            threshold: порог пропусков (20% по умолчанию)
            
        Returns:
            dict с результатами проверки
        """
        missing_pct = df.isnull().sum() / len(df)
        problematic = missing_pct[missing_pct > threshold]
        
        return {
            'missing_percentage': missing_pct.to_dict(),
            'problematic_columns': problematic.to_dict(),
            'status': 'WARN' if len(problematic) > 0 else 'OK'
        }
    
    @staticmethod
    def detect_outliers(values: np.ndarray, method: str = 'iqr') -> Tuple[np.ndarray, dict]:
        """
        Обнаружить выбросы (IQR метод)
        
        Args:
            values: массив значений
            method: метод обнаружения ('iqr' или 'zscore')
            
        Returns:
            (clean_values, outlier_info)
        """
        if method == 'iqr':
            Q1 = np.percentile(values, 25)
            Q3 = np.percentile(values, 75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = (values < lower) | (values > upper)
        else:  # zscore
            z_scores = np.abs((values - values.mean()) / values.std())
            outliers = z_scores > 3
        
        return values[~outliers], {
            'n_outliers': int(outliers.sum()),
            'outlier_percentage': float(100 * outliers.sum() / len(values))
        }
    
    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Удалить дубликаты по (timestamp, sensor_id)"""
        return df.drop_duplicates(subset=['timestamp', 'sensor_id'])


class DataPreprocessor:
    """Предобработка данных перед обучением"""
    
    @staticmethod
    def interpolate_missing(df: pd.DataFrame, max_gap: int = 6) -> pd.DataFrame:
        """
        Интерполировать пропуски
        
        Args:
            df: DataFrame с временным индексом или колонкой
            max_gap: максимальный разрыв для интерполяции (в 5-минутных шагах)
            
        Returns:
            DataFrame с интерполированными значениями
        """
        df_copy = df.copy()
        if 'timestamp' in df_copy.columns:
            df_copy = df_copy.set_index('timestamp')
        df_copy = df_copy.sort_index()
        
        # Линейная интерполяция до max_gap только для числовых колонок
        numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
        df_copy[numeric_cols] = df_copy[numeric_cols].interpolate(method='linear', limit=max_gap)
        
        # Заполнить оставшиеся значения средним по часу дня
        for col in numeric_cols:
            if df_copy[col].isnull().any():
                if not isinstance(df_copy.index, pd.DatetimeIndex):
                    df_copy.index = pd.to_datetime(df_copy.index)
                hour_mean = df_copy.groupby(df_copy.index.hour)[col].transform('mean')
                df_copy[col] = df_copy[col].fillna(hour_mean)
        
        return df_copy.reset_index()
    
    @staticmethod
    def normalize_zscore(values: np.ndarray, mean: Optional[float] = None, 
                        std: Optional[float] = None) -> Tuple[np.ndarray, float, float]:
        """
        Z-score нормализация
        
        Args:
            values: входные значения
            mean: предвычисленное среднее (для валидации/теста)
            std: предвычисленное стд (для валидации/теста)
            
        Returns:
            (normalized_values, mean, std)
        """
        if mean is None:
            mean = values.mean()
        if std is None:
            std = values.std()
        
        normalized = (values - mean) / (std + 1e-8)
        return normalized, mean, std


__all__ = ['DataCollector', 'DataValidator', 'DataPreprocessor']
