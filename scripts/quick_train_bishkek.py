#!/usr/bin/env python3
"""
Быстрый скрипт обучения модели для данных Бишкека
"""
import data_pipeline.google_api_collector

import os
import sys
import logging
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def quick_train_pipeline():
    """Быстрый pipeline обучения"""
    
    logger.info("=" * 70)
    logger.info("🚀 БЫСТРОЕ ОБУЧЕНИЕ МОДЕЛИ ТРАФИКА БИШКЕКА")
    logger.info("=" * 70)
    
    # Шаг 1: Сбор данных
    logger.info("\n📊 Шаг 1: Подготовка данных...")
    
    from data_pipeline.google_api_collector import collect_and_save_traffic_data
    
    # Попробуем получить API ключ из окружения
    google_api_key = os.getenv('GOOGLE_MAPS_API_KEY')
    
    if google_api_key:
        logger.info(f"✓ Использую Google Maps API ключ")
    else:
        logger.info("⚠ API ключ не найден - генерирую синтетические данные")
    
    # Собрать данные
    traffic_file = collect_and_save_traffic_data(
        api_key=google_api_key,
        output_path='./data/raw'
    )
    
    # Загрузить данные
    df = pd.read_csv(traffic_file)
    logger.info(f"✓ Загружено {len(df)} записей трафика")
    logger.info(f"  Датасет: {df['timestamp'].min()} → {df['timestamp'].max()}")
    logger.info(f"  Сенсоров: {df['sensor_id'].nunique()}")
    
    # Шаг 2: Подготовка данных
    logger.info("\n🔧 Шаг 2: Валидация и подготовка данных...")
    
    from data_pipeline import DataValidator, DataPreprocessor
    
    # Валидация
    validation_report = DataValidator.check_missing_values(df)
    logger.info(f"  Пропущенные значения: {validation_report['status']}")
    
    # Удалить дубли
    df = DataValidator.remove_duplicates(df)
    logger.info(f"  ✓ После удаления дублей: {len(df)} записей")
    
    # Обработка пропусков
    df = DataPreprocessor.interpolate_missing(df)
    logger.info(f"  ✓ Пропуски интерполированы")
    
    # Сохранить обработанные данные
    os.makedirs('./data/processed', exist_ok=True)
    df.to_parquet('./data/processed/traffic_normalized.parquet')
    logger.info(f"  ✓ Сохранено в ./data/processed/")
    
    # Шаг 3: Построение графа
    logger.info("\n🗺️ Шаг 3: Построение дорожного графа...")
    
    from graph_builder import GraphBuilder, GraphValidator
    
    n_sensors = df['sensor_id'].nunique()
    builder = GraphBuilder(n_nodes=n_sensors)
    
    adjacency = builder.create_adjacency_matrix(distance_threshold=1000)
    laplacian = builder.compute_normalized_laplacian(adjacency)
    
    # Валидация графа
    validator = GraphValidator()
    conn = validator.check_connectivity(adjacency)
    logger.info(f"  ✓ Граф: {n_sensors} узлов, {conn['n_components']} компонент")
    logger.info(f"  ✓ Связность: {'ДА' if conn['is_connected'] else 'НЕТ'}")
    
    # Сохранить граф
    np.save('./data/processed/adjacency_matrix.npy', adjacency)
    np.save('./data/processed/laplacian_matrix.npy', laplacian)
    logger.info(f"  ✓ Матрицы сохранены")
    
    # Шаг 4: Подготовка признаков
    logger.info("\n⚙️ Шаг 4: Инженерия признаков...")
    
    from features import FeatureEngineer, FeatureScaler
    
    # Преобразовать данные в формат (N, T, F)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # Пилот: получить матрицу признаков
    n_timesteps = len(df) // n_sensors
    sensor_ids = df['sensor_id'].unique()
    
    # Создать тензор (timesteps, n_sensors, n_features)
    feature_matrix = np.zeros((n_timesteps, n_sensors, 3))  # speed, volume, occupancy
    
    for i, sensor_id in enumerate(sensor_ids):
        sensor_data = df[df['sensor_id'] == sensor_id].sort_values('timestamp')
        
        for j, (_, row) in enumerate(sensor_data.iterrows()):
            if j < n_timesteps:
                feature_matrix[j, i, 0] = row['speed']
                feature_matrix[j, i, 1] = row['volume']
                feature_matrix[j, i, 2] = row['occupancy']
    
    logger.info(f"  ✓ Матрица признаков: {feature_matrix.shape}")
    
    # Скейлер
    scaler = FeatureScaler()
    scaler.fit(feature_matrix)
    os.makedirs('./models', exist_ok=True)
    scaler.save('./models/scalers.pkl')
    logger.info(f"  ✓ Scalers сохранены")
    
    # Создать скользящие окна
    from features import SlidingWindowFeatures
    window_maker = SlidingWindowFeatures(window_size=12, horizon=6)
    X, y = window_maker.create_samples(feature_matrix)
    
    logger.info(f"  ✓ Скользящие окна: X={X.shape}, y={y.shape}")
    
    # Нормализация
    X_norm = scaler.transform(X)
    
    # Нормализация для y (только по первому признаку - скорости)
    y_norm = np.zeros_like(y)
    for node_id in range(n_sensors):
        mean = scaler.scalers[node_id]['mean'][0]
        std = scaler.scalers[node_id]['std'][0] + 1e-8
        y_norm[:, node_id, :] = (y[:, node_id, :] - mean) / std
    
    # Шаг 5: Разбивка данных
    logger.info("\n📂 Шаг 5: Разбивка train/val/test...")
    
    n_samples = len(X_norm)
    train_idx = int(0.7 * n_samples)
    val_idx = int(0.8 * n_samples)
    
    X_train, y_train = X_norm[:train_idx], y_norm[:train_idx]
    X_val, y_val = X_norm[train_idx:val_idx], y_norm[train_idx:val_idx]
    X_test, y_test = X_norm[val_idx:], y_norm[val_idx:]
    
    logger.info(f"  Train: {X_train.shape[0]} samples")
    logger.info(f"  Val:   {X_val.shape[0]} samples")
    logger.info(f"  Test:  {X_test.shape[0]} samples")
    
    # Шаг 6: Обучение модели
    logger.info("\n🧠 Шаг 6: Обучение Graph WaveNet...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"  Устройство: {device.upper()}")
    
    from model import create_model
    from training import Trainer, TrafficDataModule
    
    # Создать модель
    config = {
        'n_nodes': n_sensors,
        'n_features': 3,
        'hidden_dim': 32,
        'num_layers': 2,
        'dropout': 0.5,
        'T_window': 12,
        'H_horizon': 6
    }
    
    model = create_model(config)
    logger.info(f"  ✓ Модель создана: {sum(p.numel() for p in model.parameters())} параметров")
    
    # DataModule
    dm = TrafficDataModule(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=32)
    train_loader, val_loader, test_loader = dm.get_dataloaders()
    
    # Trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=0.001,
        early_stopping_patience=10  # Меньше для быстроты
    )
    
    # Обучение
    logger.info("\n  Начинаю обучение (это может занять время)...")
    results = trainer.train(train_loader, val_loader, epochs=30)
    
    logger.info(f"  ✓ Обучение завершено!")
    logger.info(f"    Best Val Loss: {results['best_val_loss']:.6f}")
    logger.info(f"    Эпох: {results['final_epoch']}")
    
    # Шаг 7: Оценка на тесте
    logger.info("\n📊 Шаг 7: Оценка на тестовом наборе...")
    
    eval_results = trainer.evaluate(test_loader)
    logger.info(f"  MAE:  {eval_results['mae']:.4f}")
    logger.info(f"  RMSE: {eval_results['rmse']:.4f}")
    logger.info(f"  MAPE: {eval_results['mape']:.2f}%")
    
    # Шаг 8: Сохранение модели
    logger.info("\n💾 Шаг 8: Сохранение модели...")
    
    os.makedirs('./models', exist_ok=True)
    trainer.save_model('./models/graph_wavenet.pt')
    logger.info(f"  ✓ Модель сохранена в ./models/graph_wavenet.pt")
    
    # ONNX экспорт
    try:
        logger.info("  Экспортирую в ONNX...")
        dummy_input = torch.randn(1, n_sensors, 12, 3).to(device)
        torch.onnx.export(
            model,
            dummy_input,
            './models/graph_wavenet.onnx',
            opset_version=13,
            input_names=['input'],
            output_names=['output']
        )
        logger.info(f"  ✓ ONNX модель сохранена в ./models/graph_wavenet.onnx")
    except Exception as e:
        logger.warning(f"  ONNX экспорт не удался: {e}")
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    logger.info("=" * 70)
    logger.info("\n📈 Результаты:")
    logger.info(f"  MAE (тест):  {eval_results['mae']:.4f} км/ч")
    logger.info(f"  RMSE (тест): {eval_results['rmse']:.4f} км/ч")
    logger.info(f"  MAPE (тест): {eval_results['mape']:.2f}%")
    logger.info(f"\n🚀 Следующие шаги:")
    logger.info(f"  1. Запустить API: python -m uvicorn inference.api:app --reload")
    logger.info(f"  2. Тестировать: curl http://localhost:8000/health")
    logger.info(f"  3. Docker: docker-compose -f docker/docker-compose.yml up -d")
    logger.info("=" * 70 + "\n")


if __name__ == "__main__":
    try:
        quick_train_pipeline()
    except Exception as e:
        logger.error(f"Ошибка в pipeline: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
