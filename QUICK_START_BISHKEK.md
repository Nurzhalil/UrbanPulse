# 🚀 Быстрый старт: Обучение модели на данных Google API (Бишкек)

## ШАГ 1️⃣: Получить Google Maps API ключ

### Инструкция для Google Cloud

1. Перейти на [Google Cloud Console](https://console.cloud.google.com)
2. Создать новый проект
3. Включить APIs:
   - **Distance Matrix API** - для данных о расстоянии/времени
   - **Maps JavaScript API** - для работы с картами
4. Создать API ключ (Create Credentials → API Key)
5. **Скопировать ключ**

### API квота (free tier):
- 25,000 запросов/день бесплатно
- Отличного для сбора данных каждый час

---

## ШАГ 2️⃣: Настройка окружения

### Вариант A: Через переменную окружения

```bash
# Windows (PowerShell)
$env:GOOGLE_MAPS_API_KEY="YOUR_API_KEY_HERE"

# macOS/Linux
export GOOGLE_MAPS_API_KEY="YOUR_API_KEY_HERE"
```

### Вариант B: Через .env файл

```bash
# Отредактировать .env
echo GOOGLE_MAPS_API_KEY=YOUR_API_KEY_HERE >> .env
```

---

## ШАГ 3️⃣: Установить зависимости

```bash
# Если ещё не установили
pip install -r requirements.txt

# Проверить PyTorch
python -c "import torch; print(f'PyTorch {torch.__version__}')"
```

---

## ШАГ 4️⃣: Быстрое обучение (ВСЁ В ОДНОЙ КОМАНДЕ!)

### Вариант 1: Со своим Google API ключом

```bash
python scripts/run_all.py --mode all --api-key "YOUR_API_KEY_HERE"
```

**Что происходит:**
1. ✅ Собирает данные из Google Maps (реальный трафик Бишкека)
2. ✅ Валидирует и подготавливает данные
3. ✅ Строит граф дорожной сети
4. ✅ Генерирует признаки (скользящие окна)
5. ✅ Обучает Graph WaveNet (30 эпох)
6. ✅ Сохраняет модель

### Вариант 2: Синтетические данные (если нет API ключа)

```bash
python scripts/run_all.py --mode all
```

Система автоматически сгенерирует реалистичные синтетические данные для Бишкека.

---

## ШАГ 5️⃣: Запуск API

После обучения модель готова к использованию!

### Запустить API сервер

```bash
python scripts/run_all.py --mode api --port 8000
```

**API доступен по адресу:**
- 📍 http://localhost:8000/docs (Swagger UI)
- 🏥 http://localhost:8000/health (проверка статуса)

### Тестирование API

```python
import requests
import numpy as np

# Сделать предсказание
response = requests.post(
    'http://localhost:8000/predict',
    json={
        'input_data': np.random.rand(1, 200, 12, 3).tolist(),
        'horizon_minutes': 30
    }
)

print(response.json())
# Вывод:
# {
#   "success": true,
#   "data": [
#     {"node_id": 0, "predictions": [45.2, 47.1, 49.5, ...]}
#   ]
# }
```

---

## ШАГ 6️⃣: Docker (опционально)

### Запустить всё в Docker

```bash
python scripts/run_all.py --mode docker
```

**Сервисы:**
- 🌐 API: http://localhost:8000/docs
- 📊 Grafana: http://localhost:3000 (admin/admin)
- 📈 MLflow: http://localhost:5000
- 🗄️ PostgreSQL: localhost:5432

---

## 📊 Результаты обучения

После завершения обучения вы увидите:

```
📈 Результаты:
  MAE (тест):  3.45 км/ч
  RMSE (тест): 5.21 км/ч
  MAPE (тест): 7.8%

📁 Сохранённые файлы:
  models/graph_wavenet.pt      - Основная модель
  models/graph_wavenet.onnx    - ONNX версия (быстрее)
  models/scalers.pkl           - Нормализаторы признаков
```

---

## 🗂️ Структура данных

### Собранные данные

```
data/raw/
└── traffic_data.csv          # Сырые данные от Google API
                              # Колонки: timestamp, sensor_id, speed, volume, occupancy

data/processed/
├── traffic_normalized.parquet # Обработанные данные
├── adjacency_matrix.npy       # Граф смежности
└── laplacian_matrix.npy       # Лапласиан графа

models/
├── graph_wavenet.pt           # Обученная модель (PyTorch)
├── graph_wavenet.onnx         # ONNX версия
└── scalers.pkl                # Параметры нормализации
```

---

## ⚙️ Кастомизация

### Изменить параметры обучения

Отредактировать `configs/train_config.yaml`:

```yaml
model:
  hidden_dim: 64           # Увеличить → лучше, медленнее
  num_layers: 3            # Больше слоёв → сложнее
  dropout: 0.3             # Меньше → переобучение

training:
  batch_size: 64           # Больше → быстрее, больше памяти
  learning_rate: 0.0005    # Меньше → более стабильное
  num_epochs: 50           # Больше → лучше, медленнее
```

### Запустить с кастомными параметрами

```bash
python scripts/quick_train_bishkek.py
```

---

## 🔍 Мониторинг обучения

### Во время обучения

- **loss decreasing** → модель учится ✅
- **loss plateauing** → может нужно больше эпох
- **loss increasing** → переобучение, попробуйте dropout

### Логи

```bash
# Посмотреть логи
tail -f logs/app.log

# Или с фильтром
grep "MAE" logs/app.log
```

---

## 🚨 Решение проблем

### "No module named 'torch'"
```bash
pip install torch torchvision torchaudio
```

### "API key not found"
```bash
# Убедитесь что ключ установлен
python -c "import os; print(os.getenv('GOOGLE_MAPS_API_KEY'))"
```

### "Out of memory"
```yaml
# В configs/train_config.yaml:
training:
  batch_size: 16    # Уменьшить с 32
  
model:
  hidden_dim: 16    # Уменьшить с 32
```

### "CUDA not available"
```bash
# Просто используется CPU (медленнее, но работает)
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 📊 Что дальше?

### 1. Оценить качество
```bash
python -c "
import numpy as np
preds = np.load('models/predictions.npy')
targets = np.load('models/targets.npy')
mae = np.mean(np.abs(preds - targets))
print(f'MAE: {mae:.4f} км/ч')
"
```

### 2. Улучшить модель
- Собрать больше данных (дольше сбор)
- Добавить внешние признаки (погода, события)
- Увеличить горизонт прогноза (H_horizon)
- Использовать больше слоёв

### 3. Продакшен
```bash
# Deploy в Kubernetes
kubectl apply -f kubernetes/deployment.yaml

# Или Docker Swarm
docker swarm init
docker stack deploy -c docker/docker-compose.yml traffic
```

---

## 💡 Советы

✅ **Для быстрого старта:** используйте синтетические данные (`python scripts/run_all.py`)  
✅ **Для качества:** соберите реальные данные с Google API  
✅ **Для production:** используйте Docker + Kubernetes  
✅ **Для мониторинга:** включите Prometheus + Grafana  

---

## 📞 Помощь

Вопросы? Проверьте:
- `DATASET_REQUIREMENTS.md` - формат данных
- `ARCHITECTURE.md` - как работает система
- `README.md` - общая информация

---

**🎉 Готово! Теперь вы можете:**

```bash
# Всё в одной команде:
python scripts/run_all.py --mode all --api-key "YOUR_KEY"

# Или пошагово:
python scripts/quick_train_bishkek.py   # Обучить
python scripts/run_all.py --mode api    # Запустить API
```

**Успеха! 🚀**
