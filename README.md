# 🚦 UrbanPulse: Traffic Forecasting System

## Прогнозирование пробок в городском трафике на основе графовых временных рядов

Полнофункциональная система машинного обучения для прогнозирования транспортных пробок в реальном времени, используя граф-сверточные нейронные сети и анализ временных рядов.

### 📊 Архитектура проекта (7 слоёв)

1. **Data Layer** - Сбор, валидация и хранение данных
2. **Graph Layer** - Построение графа дорожной сети
3. **Features Layer** - Инженерия признаков и подготовка данных
4. **Model Layer** - Graph WaveNet архитектура
5. **Training Layer** - Обучение и подбор гиперпараметров
6. **Inference Layer** - Предсказания в реальном времени
7. **Deployment Layer** - Контейнеризация и оркестрация

### 🛠️ Структура проекта

```
traffic_forecasting_project/
├── data_pipeline/          # Слой 1: Сбор и валидация данных
├── graph_builder/          # Слой 2: Построение графа
├── features/               # Слой 3: Feature engineering
├── model/                  # Слой 4: Graph WaveNet модель
├── training/               # Слой 5: Обучение и гиперпараметры
├── inference/              # Слой 6: Инференс и предсказания
├── deployment/             # Слой 7: Деплой и мониторинг
├── docker/                 # Docker контейнеры
├── kubernetes/             # K8s манифесты
├── tests/                  # Unit и интеграционные тесты
├── notebooks/              # Jupyter ноутбуки для EDA
├── scripts/                # Вспомогательные скрипты
├── configs/                # Конфигурационные файлы
└── requirements.txt        # Зависимости
```

### 🚀 Быстрый старт

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Конфигурация окружения
cp configs/.env.template configs/.env
# Отредактируйте configs/.env

# 3. Подготовка данных
python scripts/prepare_data.py

# 4. Построение графа
python scripts/build_graph.py

# 5. Обучение модели
python training/train.py --config configs/train_config.yaml

# 6. Запуск инференса
python -m uvicorn inference.api:app --reload
```

### 📦 Технологический стек

**ML/Data Science:**
- PyTorch, PyTorch Geometric
- Pandas, NumPy, scikit-learn
- osmnx (граф дорог)

**Training & Optimization:**
- Optuna (гиперпараметры)
- MLflow (эксперименты)
- PyTorch Lightning (обучение)

**API & Inference:**
- FastAPI
- ONNX Runtime
- Redis (кэширование)

**Visualization:**
- Streamlit / Dash
- Plotly

**Infrastructure:**
- Docker, Docker Compose
- Kubernetes
- GitHub Actions (CI/CD)
- Prometheus + Grafana (мониторинг)

### 📋 Требования к данным обучения

Для обучения модели нужны следующие данные:

#### 1. **Исторические данные трафика** (1+ год)
- **Источники:**
  - GPS-треки общественного транспорта
  - Петлевые детекторы на дорогах
  - Камеры с компьютерным зрением
  - Open data от Министерства транспорта города
  
- **Формат данных:**
  ```csv
  timestamp, sensor_id, speed (км/ч), volume (кол-во авто), occupancy (%)
  2024-01-01 08:00:00, sensor_001, 45.2, 150, 75.3
  2024-01-01 08:05:00, sensor_001, 42.1, 165, 82.1
  ```
  
- **Частота:** 5 минут на сенсор
- **Диапазон времени:** Минимум 12 месяцев для захвата сезонности

#### 2. **Граф дорожной сети**
- Топология улиц (от OpenStreetMap или локальных источников)
- Координаты узлов, расстояния рёбер
- Максимальные скорости
- Число полос движения

#### 3. **Внешние факторы**
- **Погода:** температура, влажность, осадки, ветер
  - API: OpenWeatherMap, Погода.яндекс и др.
- **События:** праздники, выходные, крупные события (концерты, спортивные матчи)
- **Календарь:** день недели, час суток (кодируются циклически)

#### 4. **Метаданные сенсоров**
- ID сенсора, координаты (лат, лон)
- Тип сенсора (GPS, loop detector, camera)
- Статус и история отказов

### 📊 Формат обучающей выборки

После обработки, данные хранятся как:
```python
X: torch.Tensor of shape (samples, N_nodes, T_window, F_features)
y: torch.Tensor of shape (samples, N_nodes, H_horizon)

# Пример:
# X: (10000, 200, 12, 3)  # 10K samples, 200 узлов, окно 12 шагов (1 час), 3 признака
# y: (10000, 200, 6)      # Прогноз на 6 шагов (30 минут)
```

**Признаки (F_features = 3 или больше):**
- Speed (скорость) [км/ч]
- Volume (поток) [авто/5мин]
- Occupancy (занятость) [%]
- Опционально: погода, праздники и т.д.

### ⚙️ Подготовка вашего датасета

Поместите ваши данные в структуру:

```
data/
├── raw/
│   ├── traffic_2024.csv       # Исторические данные трафика
│   ├── weather_2024.csv       # Данные о погоде
│   └── events_2024.csv        # События и выходные
├── processed/
│   ├── traffic_normalized.parquet
│   ├── graph_adjacency.npy
│   └── features_train.pt
└── splits/
    ├── train_indices.npy
    ├── val_indices.npy
    └── test_indices.npy
```

### 🔄 Workflow обучения

1. **Препроцессинг** → нормализация, интерполяция пропусков
2. **Построение графа** → матрица смежности, лапласиан
3. **Feature Engineering** → скользящие окна, временное кодирование
4. **Разбивка данных** → 70% train, 10% val, 20% test (по времени!)
5. **Гиперпараметризация** → Optuna с 50 trials
6. **Обучение** → Graph WaveNet с Adam + ReduceLROnPlateau
7. **Валидация** → Early stopping по MAE на val-сете
8. **Экспорт** → ONNX для быстрого инференса

### 📧 Контакты & Лицензия

MIT License - используйте свободно в учебных и коммерческих целях.

---

**Готово к использованию!** Следуйте инструкциям выше и предоставьте ваш датасет. 🚀
