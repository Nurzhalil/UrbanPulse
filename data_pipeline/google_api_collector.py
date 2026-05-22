"""
Google API Data Collector for Traffic Data
Сборка данных трафика из Google Maps Distance Matrix API
"""

import os
import time
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GoogleMapsTrafficCollector:
    """Сборщик данных трафика через Google Maps API"""
    
    def __init__(self, api_key: str):
        """
        Args:
            api_key: Google Maps API ключ (нужен Distance Matrix API + Maps API)
        """
        self.api_key = api_key
        self.distance_matrix_url = "https://maps.googleapis.com/maps/api/distancematrix/json"
        self.logger = logging.getLogger(__name__)
    
    # Основные перекрёстки Бишкека (координаты lat, lon)
    BISHKEK_SENSORS = {
        'ala_archa_chui': (42.8746, 74.5698),           # Алаарча & Чуй
        'chui_bokonbaeva': (42.8751, 74.5705),          # Чуй & Боконбаева
        'bokonbaeva_prospect': (42.8735, 74.5720),      # Боконбаева & Проспект
        'prospect_erkindik': (42.8720, 74.5735),        # Проспект & Эркиндик
        'erkindik_panfilova': (42.8710, 74.5750),       # Эркиндик & Панфилова
        'panfilova_logvinenko': (42.8695, 74.5765),     # Панфилова & Логвиненко
        'logvinenko_kyrgyzstan': (42.8680, 74.5780),    # Логвиненко & Кыргызстан
        'kyrgyzstan_toktogulova': (42.8665, 74.5795),   # Кыргызстан & Токтогулова
        'toktogulova_sovietskaya': (42.8650, 74.5810),  # Токтогулова & Советская
        'sovietskaya_abdrakhmanova': (42.8635, 74.5825), # Советская & Абдрахманова
    }
    
    def collect_traffic_speed(self, 
                             origin_coords: Tuple[float, float],
                             dest_coords: Tuple[float, float],
                             departure_time: datetime = None) -> Dict:
        """
        Получить данные трафика между двумя точками
        
        Args:
            origin_coords: (lat, lon) начальная точка
            dest_coords: (lat, lon) конечная точка
            departure_time: время отправления (default: сейчас)
            
        Returns:
            dict с данными трафика
        """
        if departure_time is None:
            departure_time = datetime.now()
        
        params = {
            'origins': f"{origin_coords[0]},{origin_coords[1]}",
            'destinations': f"{dest_coords[0]},{dest_coords[1]}",
            'key': self.api_key,
            'departure_time': int(departure_time.timestamp()),
            'traffic_model': 'best_guess'  # или pessimistic, optimistic
        }
        
        try:
            response = requests.get(self.distance_matrix_url, params=params)
            data = response.json()
            
            if data['status'] != 'OK':
                self.logger.warning(f"API error: {data['status']}")
                return None
            
            # Извлечь информацию о трафике
            element = data['rows'][0]['elements'][0]
            
            if element['status'] != 'OK':
                return None
            
            distance_m = element['distance']['value']  # в метрах
            duration_s = element['duration']['value']  # в секундах
            
            # Вычислить скорость
            speed_kmh = (distance_m / 1000) / (duration_s / 3600) if duration_s > 0 else 0
            
            return {
                'timestamp': departure_time,
                'distance_m': distance_m,
                'duration_s': duration_s,
                'speed_kmh': speed_kmh,
                'origin': origin_coords,
                'destination': dest_coords
            }
        
        except Exception as e:
            self.logger.error(f"Error collecting traffic data: {e}")
            return None
    
    def collect_bishkek_network(self) -> pd.DataFrame:
        """
        Собрать данные трафика для сетки Бишкека
        
        Returns:
            DataFrame с данными трафика
        """
        self.logger.info("Начинаем сбор данных трафика Бишкека...")
        
        traffic_data = []
        sensor_ids = list(self.BISHKEK_SENSORS.keys())
        
        # Собрать данные между соседними точками
        for i in range(len(sensor_ids) - 1):
            origin_id = sensor_ids[i]
            dest_id = sensor_ids[i + 1]
            
            origin_coords = self.BISHKEK_SENSORS[origin_id]
            dest_coords = self.BISHKEK_SENSORS[dest_id]
            
            self.logger.info(f"Собираю данные: {origin_id} → {dest_id}")
            
            # Текущее время + несколько точек в истории
            for hours_back in range(24):
                departure_time = datetime.now() - timedelta(hours=hours_back)
                
                result = self.collect_traffic_speed(origin_coords, dest_coords, departure_time)
                
                if result:
                    result['sensor_id'] = origin_id
                    result['destination_sensor'] = dest_id
                    traffic_data.append(result)
                
                time.sleep(0.1)  # Rate limiting
        
        df = pd.DataFrame(traffic_data)
        self.logger.info(f"Собрано {len(df)} записей трафика")
        
        return df


class SyntheticTrafficGenerator:
    """Генератор синтетических данных трафика для Бишкека (если нет API ключа)"""
    
    @staticmethod
    def generate_realistic_traffic(n_sensors: int = 50,
                                   n_timesteps: int = 720,  # 30 дней в часах
                                   seed: int = 42) -> pd.DataFrame:
        """
        Генерировать реалистичные данные трафика Бишкека
        
        Args:
            n_sensors: количество сенсоров
            n_timesteps: количество временных шагов (часов)
            seed: для reproducibility
            
        Returns:
            DataFrame с данными трафика
        """
        np.random.seed(seed)
        logger.info(f"Генерирую синтетические данные: {n_sensors} сенсоров, {n_timesteps} часов")
        
        data = []
        base_time = datetime(2024, 1, 1)
        
        for sensor_idx in range(n_sensors):
            for hour in range(n_timesteps):
                timestamp = base_time + timedelta(hours=hour)
                
                # Реалистичный паттерн трафика
                hour_of_day = timestamp.hour
                day_of_week = timestamp.weekday()
                
                # Базовая скорость (в км/ч)
                base_speed = 40
                
                # Час дня (утренний пик 7-9, вечерний 17-19)
                if 7 <= hour_of_day <= 9:
                    hour_factor = 0.5  # 50% скорости
                elif 17 <= hour_of_day <= 19:
                    hour_factor = 0.6  # 60% скорости
                elif 22 <= hour_of_day or hour_of_day <= 6:
                    hour_factor = 1.2  # 120% скорости (ночь, свободно)
                else:
                    hour_factor = 0.9  # 90% скорости
                
                # День недели (выходные - свободнее)
                if day_of_week >= 5:  # Сб-Вс
                    week_factor = 1.1
                else:
                    week_factor = 1.0
                
                # Сезонность (зима медленнее)
                month = timestamp.month
                if 12 <= month or month <= 2:
                    season_factor = 0.8
                elif 6 <= month <= 8:
                    season_factor = 0.9
                else:
                    season_factor = 1.0
                
                # Итоговая скорость со случайным шумом
                speed = base_speed * hour_factor * week_factor * season_factor
                speed += np.random.normal(0, 2)  # Шум ±2 км/ч
                speed = max(5, min(120, speed))  # Клип 5-120
                
                # Объем (кол-во авто за 5 мин)
                volume = int(100 * hour_factor + np.random.normal(0, 20))
                volume = max(0, volume)
                
                # Занятость (%)
                occupancy = min(100, max(0, speed / 1.2 + np.random.normal(0, 5)))
                
                data.append({
                    'timestamp': timestamp,
                    'sensor_id': f'sensor_{sensor_idx:03d}',
                    'speed': round(speed, 1),
                    'volume': volume,
                    'occupancy': round(occupancy, 1)
                })
        
        df = pd.DataFrame(data)
        logger.info(f"Сгенерировано {len(df)} записей")
        
        return df


def collect_and_save_traffic_data(api_key: str = None, 
                                  output_path: str = './data/raw') -> str:
    """
    Главная функция сбора данных
    
    Args:
        api_key: Google Maps API ключ (если None - синтетические данные)
        output_path: путь для сохранения
        
    Returns:
        путь к сохранённому файлу
    """
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, 'traffic_data.csv')
    
    if api_key:
        logger.info("Использую Google Maps API")
        collector = GoogleMapsTrafficCollector(api_key)
        df = collector.collect_bishkek_network()
    else:
        logger.info("API ключ не предоставлен - использую синтетические данные")
        df = SyntheticTrafficGenerator.generate_realistic_traffic(
            n_sensors=50,
            n_timesteps=720  # 30 дней
        )
    
    # Сохранить
    df.to_csv(output_file, index=False)
    logger.info(f"Данные сохранены в {output_file}")
    
    return output_file


__all__ = ['GoogleMapsTrafficCollector', 'SyntheticTrafficGenerator', 'collect_and_save_traffic_data']
