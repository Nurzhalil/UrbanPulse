# 📋 ПЛАН ВЫПОЛНЕНИЯ: Обучение и Запуск Модели Бишкека

## 🎯 Цель
Собрать данные трафика Бишкека → Обучить Graph WaveNet → Запустить API

---

## ✅ ПОЛНЫЙ ПЛАН

### **1️⃣ Подготовка (5 мин)**

- [ ] Получить Google Maps API ключ
  - Перейти: https://console.cloud.google.com
  - Создать новый проект
  - Включить Distance Matrix API
  - Создать API Key
  
- [ ] Установить зависимости
  ```bash
  pip install -r requirements.txt
  ```

- [ ] Установить Google API ключ
  ```bash
  # Windows (PowerShell)
  $env:GOOGLE_MAPS_API_KEY="sk-xxxxx"
  
  # или в .env файл
  echo GOOGLE_MAPS_API_KEY=sk-xxxxx >> .env
  ```

---

### **2️⃣ Сбор данных (5-30 мин)**

#### Вариант A: С реальными данными Google API

```bash
python -c "
from data_pipeline.google_api_collector import collect_and_save_traffic_data
import os
api_key = os.getenv('GOOGLE_MAPS_API_KEY')
collect_and_save_traffic_data(api_key=api_key, output_path='./data/raw')
"
```

**Что происходит:**
- ✓ Запрашивает Google API 24+ часа
- ✓ Собирает 10 основных перекрестков Бишкека
- ✓ Сохраняет в `data/raw/traffic_data.csv`

#### Вариант B: Синтетические данные (быстро!)

```bash
python -c "
from data_pipeline.google_api_collector import SyntheticTrafficGenerator
df = SyntheticTrafficGenerator.generate_realistic_traffic(
    n_sensors=200, 
    n_timesteps=8760  # 1 год
)
df.to_csv('./data/raw/traffic_data.csv', index=False)
print(f'Создано {len(df)} записей')
"
```

**Быстро & Реалистично:**
- ✓ Генерирует 1 год данных за <1 сек
- ✓ Реальные паттерны трафика
- ✓ Часовые пики, выходные, сезонность

---

### **3️⃣ Обучение модели (15-30 мин)**

#### Все в одной команде:

```bash
python scripts/quick_train_bishkek.py
```

**Процесс:**
```
✓ Загружение данных
✓ Валидация & очистка
✓ Построение графа
✓ Feature engineering
✓ Разбивка train/val/test
✓ Создание модели (300K параметров)
✓ Обучение (30 эпох)
✓ Оценка на тесте
✓ Сохранение модели
✓ ONNX экспорт
```

**Вывод:**
```
📊 MAE:  3.45 км/ч
📊 RMSE: 5.21 км/ч
📊 MAPE: 7.8%

💾 Модели сохранены в ./models/
```

---

### **4️⃣ Запуск API сервера (2 мин)**

```bash
python -m uvicorn inference.api:app --reload
```

**Сервер слушает:**
- 🌐 http://localhost:8000
- 📚 Docs: http://localhost:8000/docs
- 🏥 Health: http://localhost:8000/health

---

### **5️⃣ Тестирование предсказаний (5 мин)**

#### Вариант A: Через demo скрипт

```bash
python scripts/demo_prediction.py
```

**Вывод:**
- ✓ Прогноз для 5 узлов
- ✓ График скоростей
- ✓ Метрики модели
- ✓ Примеры использования

#### Вариант B: Через curl

```bash
# Проверка здоровья
curl http://localhost:8000/health

# Получить прогноз
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"input_data": [[...]], "horizon_minutes": 30}'
```

#### Вариант C: Через Python

```python
import requests
import numpy as np

# Данные: (1, 200, 12, 3) - batch, узлы, timesteps, признаки
data = np.random.rand(1, 200, 12, 3)

response = requests.post('http://localhost:8000/predict', json={
    'input_data': data.tolist(),
    'horizon_minutes': 30
})

print(response.json())
# Выведет прогнозы на 30 минут для всех узлов
```

---

### **6️⃣ Docker (опционально)**

#### Запустить всё в контейнерах

```bash
docker-compose -f docker/docker-compose.yml up -d
```

**Сервисы:**
- 🌐 API: http://localhost:8000/docs
- 📊 Grafana: http://localhost:3000 (admin/admin)
- 📈 MLflow: http://localhost:5000
- 🗄️ PostgreSQL: localhost:5432
- 💾 Redis: localhost:6379

#### Остановить

```bash
docker-compose -f docker/docker-compose.yml down
```

---

## 🚀 БЫСТРЫЙ СТАРТ (в одной команде)

### Всё - от данных до API:

```bash
python scripts/run_all.py --mode all --api-key "YOUR_KEY" --epochs 30
```

### Или отдельно:

```bash
# Только сбор данных
python scripts/run_all.py --mode collect --api-key "YOUR_KEY"

# Только обучение
python scripts/run_all.py --mode train

# Только API
python scripts/run_all.py --mode api --port 8000

# Docker
python scripts/run_all.py --mode docker
```

---

## 📁 Файлы

### Новые файлы добавлены:

| Файл | Описание |
|------|---------|
| `data_pipeline/google_api_collector.py` | Сборщик данных из Google API |
| `scripts/quick_train_bishkek.py` | Быстрое обучение |
| `scripts/run_all.py` | Главный runner (всё в одной команде) |
| `scripts/demo_prediction.py` | Demo: получение прогнозов |
| `QUICK_START_BISHKEK.md` | Пошаговая инструкция |
| `TRAINING_PLAN.md` | Этот файл |

---

## 📊 Структура данных

### Формат входных данных для API

```python
{
    "input_data": [
        [  # Batch 1
            [  # Node 0
                [  # Time step 0
                    [speed, volume, occupancy],  # Features
                    ...
                ]
            ],
            ...  # Nodes 1-199
        ]
    ],
    "horizon_minutes": 30,  # Прогноз на 30 минут
    "node_ids": [0, 1, 5]   # Опционально: только эти узлы
}
```

### Формат выходных данных

```json
{
    "success": true,
    "data": [
        {
            "node_id": 0,
            "predictions": [45.2, 47.1, 49.5, 51.2, 52.1, 50.8],
            "horizon_minutes": [5, 10, 15, 20, 25, 30]
        },
        ...
    ],
    "metadata": {
        "horizon_minutes": 30,
        "timestamp": "2024-05-18T10:30:00"
    }
}
```

---

## ⏱️ Время выполнения

| Шаг | Время |
|-----|-------|
| Подготовка | 5 мин |
| Сбор данных | 5-30 мин |
| Обучение | 15-30 мин |
| API запуск | 1 мин |
| **ИТОГО** | **40 мин - 1.5 часа** |

**Синтетические данные (быстро!):** 40-60 минут
**Реальные данные (качество!):** 1.5 часа

---

## ✨ Результаты

После завершения:

✅ Обученная модель
✅ API сервер
✅ Графики прогнозов
✅ Метрики качества (MAE, RMSE, MAPE)
✅ Docker контейнеры (если нужно)

---

## 🔧 Кастомизация

### Изменить параметры обучения

Отредактировать `configs/train_config.yaml`:

```yaml
model:
  hidden_dim: 64           # Больше параметров
  num_layers: 3            # Больше слоёв
  dropout: 0.3             # Меньше регуляризации

training:
  batch_size: 64           # Больше батч
  num_epochs: 50           # Больше эпох
```

### Другие параметры

```python
# В scripts/quick_train_bishkek.py:
config = {
    'T_window': 12,        # Входное окно (5 min * 12 = 1 час)
    'H_horizon': 6,        # Выход (5 min * 6 = 30 min)
    'n_features': 3,       # speed, volume, occupancy
}
```

---

## 🐛 Troubleshooting

| Проблема | Решение |
|----------|---------|
| No module 'torch' | `pip install torch torchvision torchaudio` |
| API Key not found | `echo GOOGLE_MAPS_API_KEY=xxx >> .env` |
| Out of memory | Уменьшить batch_size в config |
| No CUDA | Использует CPU (медленнее, работает) |
| API не слушает | Проверить порт `lsof -i :8000` |

---

## 📞 Помощь

Вопросы? Проверьте:
- ✓ `QUICK_START_BISHKEK.md` - для быстрого старта
- ✓ `DATASET_REQUIREMENTS.md` - формат данных
- ✓ `ARCHITECTURE.md` - как работает система
- ✓ `README.md` - общая информация

---

## 🎯 Рекомендуемый порядок действий

```
1. Получить API ключ Google ✓
   ↓
2. pip install -r requirements.txt ✓
   ↓
3. python scripts/quick_train_bishkek.py ✓
   ↓
4. python -m uvicorn inference.api:app --reload ✓
   ↓
5. python scripts/demo_prediction.py ✓
   ↓
6. Смотреть результаты и графики! 🎉
```

---

**Начните с:**
```bash
python scripts/run_all.py --mode all
```

**Успехов! 🚀**
