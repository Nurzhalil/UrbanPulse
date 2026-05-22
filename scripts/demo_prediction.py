#!/usr/bin/env python3
"""
Пример использования обученной модели для прогнозирования трафика Бишкека
"""

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrafficPredictor:
    """Класс для работы с API прогноза трафика"""
    
    def __init__(self, api_url: str = "http://localhost:8000"):
        self.api_url = api_url
        logger.info(f"Подключаюсь к API: {api_url}")
        
        # Проверить здоровье API
        try:
            response = requests.get(f"{api_url}/health")
            logger.info(f"✓ API здоров: {response.status_code}")
        except:
            logger.error("❌ API недоступен! Запустите: python -m uvicorn inference.api:app --reload")
            raise
    
    def predict_traffic(self, 
                       horizon_minutes: int = 30,
                       n_nodes: int = 200) -> dict:
        """
        Получить прогноз трафика
        
        Args:
            horizon_minutes: горизонт прогноза
            n_nodes: количество узлов (сенсоров)
            
        Returns:
            dict с прогнозами
        """
        # Генерировать входные данные (в реальности из системы мониторинга)
        input_data = np.random.rand(1, n_nodes, 12, 3).tolist()
        
        payload = {
            'input_data': input_data,
            'horizon_minutes': horizon_minutes
        }
        
        response = requests.post(
            f"{self.api_url}/predict",
            json=payload
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            logger.error(f"Ошибка API: {response.status_code}")
            return None
    
    def predict_single_node(self, node_id: int, horizon: int = 30) -> dict:
        """Прогноз для отдельного узла"""
        response = requests.get(
            f"{self.api_url}/predict/node/{node_id}",
            params={'horizon': horizon}
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            logger.error(f"Ошибка API: {response.status_code}")
            return None
    
    def get_metrics(self) -> dict:
        """Получить метрики модели"""
        response = requests.get(f"{self.api_url}/metrics")
        return response.json()


def visualize_predictions(predictions: list, title: str = "Traffic Speed Forecast"):
    """Визуализировать прогнозы"""
    
    if not predictions or len(predictions) == 0:
        logger.warning("Нет данных для визуализации")
        return
    
    # Взять первые 5 узлов для графика
    fig, axes = plt.subplots(5, 1, figsize=(12, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    for idx, pred in enumerate(predictions[:5]):
        node_id = pred['node_id']
        speeds = pred['predictions']
        horizon = pred.get('horizon_minutes', [5, 10, 15, 20, 25, 30])
        
        ax = axes[idx]
        ax.plot(horizon, speeds, marker='o', linewidth=2, markersize=8, color='#0066cc')
        ax.fill_between(horizon, speeds, alpha=0.3, color='#0066cc')
        ax.set_title(f"Node {node_id}: Predicted Speed (km/h)")
        ax.set_xlabel("Time into future (minutes)")
        ax.set_ylabel("Speed (km/h)")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 120)
    
    plt.tight_layout()
    plt.savefig('./predictions_visualization.png', dpi=100)
    logger.info("✓ График сохранен: predictions_visualization.png")
    plt.show()


def print_prediction_report(result: dict):
    """Вывести отчет о прогнозах"""
    
    if not result or not result.get('success'):
        logger.error("Ошибка при получении прогноза")
        return
    
    predictions = result.get('data', [])
    metadata = result.get('metadata', {})
    
    print("\n" + "=" * 70)
    print("🚦 ОТЧЕТ О ПРОГНОЗЕ ТРАФИКА БИШКЕКА")
    print("=" * 70)
    
    print(f"\nМетаданные:")
    print(f"  Горизонт: {metadata.get('horizon_minutes')} мин")
    print(f"  Время прогноза: {metadata.get('timestamp')}")
    print(f"  Количество узлов: {len(predictions)}")
    
    print(f"\n📊 Прогнозы для первых 5 узлов:")
    print("-" * 70)
    
    for pred in predictions[:5]:
        node_id = pred['node_id']
        speeds = pred['predictions']
        horizon = pred.get('horizon_minutes', [5, 10, 15, 20, 25, 30])
        
        avg_speed = np.mean(speeds)
        trend = "📈" if speeds[-1] > speeds[0] else "📉"
        
        print(f"\n  Node {node_id}: {trend}")
        print(f"    Текущая скорость: {speeds[0]:.1f} км/ч")
        print(f"    Средняя скорость: {avg_speed:.1f} км/ч")
        print(f"    Максимальная: {max(speeds):.1f} км/ч")
        print(f"    Минимальная: {min(speeds):.1f} км/ч")
        
        # Прогноз
        print(f"    Прогноз:")
        for t, speed in zip(horizon, speeds):
            print(f"      +{t} мин: {speed:.1f} км/ч", end="")
            
            # Статус трафика
            if speed > 60:
                status = "✅ Свободно"
            elif speed > 40:
                status = "⚠️ Средне"
            else:
                status = "🔴 Пробка"
            print(f" {status}")
    
    print("\n" + "=" * 70 + "\n")


def main():
    """Главная функция"""
    
    logger.info("=" * 70)
    logger.info("🚦 Демонстрация: Прогнозирование трафика Бишкека")
    logger.info("=" * 70)
    
    # Создать predictor
    try:
        predictor = TrafficPredictor(api_url="http://localhost:8000")
    except Exception as e:
        logger.error(f"Не удалось подключиться к API: {e}")
        logger.info("\nЗапустите API сервер:")
        logger.info("  python -m uvicorn inference.api:app --reload")
        return
    
    # Получить прогноз
    logger.info("\n📊 Запрашиваю прогноз трафика...")
    result = predictor.predict_traffic(horizon_minutes=30, n_nodes=200)
    
    if result and result.get('success'):
        # Вывести отчет
        print_prediction_report(result)
        
        # Визуализация
        logger.info("\n📈 Создаю график...")
        visualize_predictions(result['data'], 
                             title="Traffic Speed Forecast - Bishkek (Next 30 min)")
    else:
        logger.error("Не удалось получить прогноз")
    
    # Получить метрики
    logger.info("\n📊 Метрики модели:")
    metrics = predictor.get_metrics()
    
    print("\n" + "=" * 70)
    print("📊 МЕТРИКИ МОДЕЛИ")
    print("=" * 70)
    print(f"\nМодель: {metrics['model']['name']}")
    print(f"Версия: {metrics['model']['version']}")
    print(f"Входных признаков: {metrics['model']['input_dim']}")
    print(f"Горизонт прогноза: {metrics['model']['output_horizon']} шагов (30 мин)")
    
    print(f"\nAPI:")
    print(f"  Всего запросов: {metrics['api']['requests_total']}")
    print(f"  Ошибок: {metrics['api']['requests_errors']}")
    print(f"  Средняя задержка: {metrics['api']['avg_latency_ms']:.1f} ms")
    
    print("=" * 70 + "\n")
    
    # Примеры использования
    logger.info("\n💡 Примеры использования API:\n")
    
    print("""
1️⃣ В Python:
   import requests
   response = requests.post('http://localhost:8000/predict', json={
       'input_data': [[...]],
       'horizon_minutes': 30
   })
   print(response.json())

2️⃣ В curl:
   curl -X POST http://localhost:8000/predict \\
     -H "Content-Type: application/json" \\
     -d '{
       "input_data": [...],
       "horizon_minutes": 30
     }'

3️⃣ Для конкретного узла:
   curl http://localhost:8000/predict/node/5?horizon=30

4️⃣ Swagger UI:
   http://localhost:8000/docs
    """)


if __name__ == "__main__":
    main()
