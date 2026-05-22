# Getting Started Guide

## Quick Start (5 minutes)

### Prerequisites
- Python 3.9+
- 8GB+ RAM
- 2GB+ disk space

### Installation

1. **Clone repository**
```bash
cd traffic_forecasting_project
```

2. **Create virtual environment**
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Copy environment template**
```bash
cp .env.example .env
```

## Step-by-Step Workflow

### Phase 1: Data Preparation (Your Input)

**What you need to provide:**
- Raw traffic data (CSV)
- Weather data (optional)
- Events calendar (optional)

**File structure:**
```
data/raw/
├── traffic.csv           # timestamp, sensor_id, speed, volume, occupancy
├── weather.csv           # timestamp, temperature, humidity, precipitation, wind
└── events.csv            # date, event_type, description
```

**Run data preparation:**
```bash
python scripts/prepare_data.py
```

Output:
- Data validation report
- Processed data: `data/processed/traffic_normalized.parquet`

---

### Phase 2: Graph Building

**Automatic:** The system loads road topology from OpenStreetMap

**Run:**
```bash
python scripts/build_graph.py
```

Output:
- Adjacency matrix: `data/processed/adjacency_matrix.npy`
- Laplacian matrix: `data/processed/laplacian_matrix.npy`

---

### Phase 3: Feature Engineering

**What happens:**
- Create sliding windows (T=12 timesteps)
- Temporal encoding (sin/cos for hour, day)
- Per-node normalization (z-score)
- Train/val/test split (70/10/20%)

**Built-in to training pipeline**

---

### Phase 4: Model Training

**Configure training:**
Edit `configs/train_config.yaml`:
- `num_epochs`: 100 (default)
- `batch_size`: 32 (default)
- `hidden_dim`: 32 (model capacity)
- `dropout`: 0.5 (regularization)

**Run training:**
```bash
python scripts/train.py --config configs/train_config.yaml
```

**Monitor:**
- Training loss decreases
- Validation loss stabilizes
- Early stopping after 20 epochs without improvement

**Output:**
- Model checkpoint: `models/graph_wavenet.pt`
- Scalers: `models/scalers.pkl`
- MLflow logs: `mlruns/`

---

### Phase 5: Inference & API

**Start API server:**
```bash
python -m uvicorn inference.api:app --reload
```

**Test endpoint:**
```bash
curl http://localhost:8000/health
```

**Make prediction:**
```python
import requests
import numpy as np

# Input: (1, 200, 12, 3) - batch, nodes, timesteps, features
data = np.random.rand(1, 200, 12, 3)

response = requests.post(
    'http://localhost:8000/predict',
    json={
        'input_data': data.tolist(),
        'horizon_minutes': 30,
        'node_ids': [0, 1, 5]
    }
)

print(response.json())
```

**Response format:**
```json
{
  "success": true,
  "data": [
    {
      "node_id": 0,
      "predictions": [45.2, 47.1, 49.5, ...],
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

## Using Docker

### All-in-one Docker Compose

```bash
# Start all services (API, DB, Redis, MLflow, Grafana)
docker-compose -f docker/docker-compose.yml up -d

# Services:
# - API: http://localhost:8000/docs
# - MLflow: http://localhost:5000
# - Grafana: http://localhost:3000 (user: admin, pass: admin)
# - PostgreSQL: localhost:5432
# - Redis: localhost:6379
```

### Build custom image

```bash
docker build -f docker/Dockerfile.api -t my-traffic-api .
docker run -p 8000:8000 my-traffic-api
```

---

## Kubernetes Deployment

### Prerequisites
- kubectl configured
- Kubernetes cluster
- Docker images in registry

### Deploy

```bash
# Create namespace
kubectl create namespace traffic

# Deploy services
kubectl apply -f kubernetes/deployment.yaml

# Check status
kubectl get pods -n traffic
kubectl get services -n traffic

# Access API
kubectl port-forward svc/urban-pulse-api-service 8000:80 -n traffic
# http://localhost:8000
```

---

## Development Workflow

### Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_data_pipeline.py::TestDataValidator::test_check_missing_values -v

# Coverage report
pytest tests/ --cov=. --cov-report=html
```

### Code Quality

```bash
# Lint
ruff check .

# Format
black .

# Type check
mypy . --ignore-missing-imports
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/
```

Then open `01_exploratory_analysis.ipynb`

---

## Project Structure Recap

```
traffic_forecasting_project/
│
├── Layer 1: data_pipeline/     # Data collection & validation
├── Layer 2: graph_builder/     # Road network graph
├── Layer 3: features/          # Feature engineering
├── Layer 4: model/             # Graph WaveNet architecture
├── Layer 5: training/          # Training & optimization
├── Layer 6: inference/         # Predictions & API
├── Layer 7: deployment/        # Docker, K8s, CI/CD
│
├── docker/                     # Docker configs
├── kubernetes/                 # K8s manifests
├── .github/workflows/          # GitHub Actions CI/CD
│
├── configs/                    # Configuration files
├── scripts/                    # Helper scripts
├── notebooks/                  # Jupyter notebooks
├── tests/                      # Unit tests
│
└── requirements.txt            # Dependencies
```

---

## Common Tasks

### Add custom monitoring metric

Edit `inference/api.py`:
```python
@app.get("/metrics")
async def get_metrics():
    # Your custom metrics
    return {"custom_metric": value}
```

### Retrain model weekly

Use Kubernetes CronJob (already in `kubernetes/deployment.yaml`):
```yaml
schedule: "0 2 * * 0"  # Every Sunday 2 AM
```

Or manually:
```bash
python scripts/train.py --config configs/train_config.yaml
```

### Change hyperparameters

Edit `configs/train_config.yaml` and retrain:
```yaml
model:
  hidden_dim: 64       # Increase model capacity
  num_layers: 3        # Add more layers
  dropout: 0.3         # Less regularization
```

---

## Troubleshooting

### No CUDA/GPU
```bash
# Check PyTorch sees GPU
python -c "import torch; print(torch.cuda.is_available())"

# If False, CPU will be used (slower but still works)
```

### Out of memory
```yaml
# In configs/train_config.yaml:
training:
  batch_size: 16  # Reduce from 32
  
model:
  hidden_dim: 16  # Reduce from 32
```

### Missing data errors
```bash
# Check data is in right location:
ls data/raw/
# Should have: traffic.csv, weather.csv, events.csv (optional)

# Re-run data prep:
python scripts/prepare_data.py
```

---

## Next Steps

1. **Provide your dataset** → Place in `data/raw/`
2. **Run pipeline** → `python scripts/prepare_data.py && python scripts/build_graph.py`
3. **Train model** → `python scripts/train.py`
4. **Deploy** → `docker-compose up` or `kubectl apply`
5. **Monitor** → Check Grafana at `http://localhost:3000`

---

**Need help?** Check DATASET_REQUIREMENTS.md for data format details.
