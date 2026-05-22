#!/usr/bin/env python3
"""
Главный скрипт для запуска всей системы
Сбор данных → Обучение → API
"""

import os
import sys
import argparse
import logging
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Urban Pulse Traffic Forecasting System')
    parser.add_argument('--mode', choices=['collect', 'train', 'api', 'docker', 'all'], 
                       default='all', help='Режим работы')
    parser.add_argument('--api-key', type=str, default=None, 
                       help='Google Maps API ключ')
    parser.add_argument('--port', type=int, default=8000, 
                       help='Порт для API (default: 8000)')
    parser.add_argument('--epochs', type=int, default=30, 
                       help='Количество эпох обучения (default: 30)')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("🚦 UrbanPulse - Traffic Forecasting for Bishkek")
    logger.info("=" * 70)
    
    # Установить Google API ключ если предоставлен
    if args.api_key:
        os.environ['GOOGLE_MAPS_API_KEY'] = args.api_key
        logger.info(f"✓ Google Maps API ключ установлен")
    
    # Режим: COLLECT
    if args.mode in ['collect', 'all']:
        logger.info("\n📊 РЕЖИМ: Сбор данных")
        logger.info("-" * 70)
        
        try:
            from data_pipeline.google_api_collector import collect_and_save_traffic_data
            
            api_key = os.getenv('GOOGLE_MAPS_API_KEY')
            traffic_file = collect_and_save_traffic_data(
                api_key=api_key,
                output_path='./data/raw'
            )
            logger.info(f"✅ Данные собраны: {traffic_file}")
        
        except Exception as e:
            logger.error(f"❌ Ошибка при сборе данных: {e}")
            if args.mode == 'collect':
                sys.exit(1)
    
    # Режим: TRAIN
    if args.mode in ['train', 'all']:
        logger.info("\n🧠 РЕЖИМ: Обучение модели")
        logger.info("-" * 70)
        
        try:
            # Запустить скрипт обучения
            result = subprocess.run(
                [sys.executable, 'scripts/quick_train_bishkek.py'],
                check=True
            )
            logger.info("✅ Модель обучена")
        
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ Ошибка при обучении: {e}")
            if args.mode == 'train':
                sys.exit(1)
    
    # Режим: API
    if args.mode in ['api', 'all']:
        logger.info("\n🚀 РЕЖИМ: Запуск API сервера")
        logger.info("-" * 70)
        logger.info(f"Слушаю на http://localhost:{args.port}")
        logger.info(f"Docs:    http://localhost:{args.port}/docs")
        logger.info(f"Health:  http://localhost:{args.port}/health")
        logger.info("")
        
        try:
            os.system(f"python -m uvicorn inference.api:app --host 0.0.0.0 --port {args.port} --reload")
        except KeyboardInterrupt:
            logger.info("\n⏹️ API сервер остановлен")
    
    # Режим: DOCKER
    if args.mode == 'docker':
        logger.info("\n🐳 РЕЖИМ: Docker Compose")
        logger.info("-" * 70)
        
        logger.info("Запускаю все сервисы...")
        logger.info("Services:")
        logger.info("  API:       http://localhost:8000/docs")
        logger.info("  Grafana:   http://localhost:3000 (admin/admin)")
        logger.info("  MLflow:    http://localhost:5000")
        logger.info("  PgAdmin:   http://localhost:5050")
        logger.info("")
        
        os.system("docker-compose -f docker/docker-compose.yml up -d")
        logger.info("✅ Все сервисы запущены!")


if __name__ == "__main__":
    main()
