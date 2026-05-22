# Architecture Overview

This document explains the 7-layer architecture of the Urban Pulse traffic forecasting system.

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    INFERENCE LAYER (6)                          │
│           FastAPI + ONNX Runtime + Redis Cache                  │
└──────────────────────┬──────────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
   ┌────▼────┐  ┌─────▼────┐  ┌─────▼────┐
   │ Predict │  │ Aggregate│  │Dashboard │
   │ Endpoint│  │ Metrics  │  │(Streamlit)│
   └────┬────┘  └─────┬────┘  └─────┬────┘
        │              │              │
┌───────▼──────────────▼──────────────▼────────────────────────────┐
│              TRAINED MODEL (Serialized)                          │
│          PyTorch → ONNX (for speed)                              │
└───────┬──────────────────────────────────────────────────────────┘
        │
┌───────▼──────────────────────────────────────────────────────────┐
│                 TRAINING LAYER (5)                               │
│    PyTorch Lightning + Optuna + MLflow                           │
│  ┌─────────────────────────────────────────────┐                │
│  │  Graph WaveNet: Spatial + Temporal Blocks   │                │
│  │  - Diffusion Convolutions (GCN)             │                │
│  │  - Dilated Causal Convolutions (TCN)        │                │
│  │  - Adaptive Adjacency Matrix                │                │
│  └─────────────────────────────────────────────┘                │
└───────┬──────────────────────────────────────────────────────────┘
        │
┌───────▼──────────────────────────────────────────────────────────┐
│                 FEATURES LAYER (3)                               │
│  ┌────────────────────────────────────────────┐                 │
│  │ • Sliding Windows (T=12 timesteps)         │                 │
│  │ • Temporal Encoding (sin/cos)              │                 │
│  │ • Per-node Normalization (z-score)         │                 │
│  │ • Missing Data Interpolation               │                 │
│  │ Output: X ∈ ℝ^(samples × N × T × F)       │                 │
│  │         y ∈ ℝ^(samples × N × H)           │                 │
│  └────────────────────────────────────────────┘                 │
└───────┬──────────────────────────────────────────────────────────┘
        │
┌───────▼──────────────────────────────────────────────────────────┐
│                  GRAPH LAYER (2)                                 │
│  ┌────────────────────────────────────────────┐                 │
│  │ OSM Network → Adjacency Matrix A           │                 │
│  │                ↓                           │                 │
│  │ Gaussian Kernel: A[i,j] = exp(-d²/σ²)    │                 │
│  │                ↓                           │                 │
│  │ Normalized Laplacian: L̃ = I - D^-½AD^-½  │                 │
│  │                ↓                           │                 │
│  │ PyG Data Objects (edge_index, features)    │                 │
│  └────────────────────────────────────────────┘                 │
└───────┬──────────────────────────────────────────────────────────┘
        │
┌───────▼──────────────────────────────────────────────────────────┐
│                  DATA LAYER (1)                                  │
│  ┌────────────────────────────────────────────┐                 │
│  │ • Collect: GPS, Loop Detectors, Cameras   │                 │
│  │ • Real-time: Kafka streams (5-min freq)   │                 │
│  │ • Historical: 12+ months CSV/Parquet      │                 │
│  │ • External: Weather, Events API            │                 │
│  │ • Validate: IQR outliers, >20% missing    │                 │
│  │ • Store: PostgreSQL + Parquet              │                 │
│  └────────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

## Layer Details

### Layer 1: Data Pipeline
**Role:** Collect, validate, and store traffic data
- **Sources:** GPS, sensors, cameras, APIs
- **Frequency:** 5-minute intervals
- **Storage:** PostgreSQL (metadata) + Parquet (timeseries)
- **Quality:** >80% completeness, IQR outlier detection

### Layer 2: Graph Builder
**Role:** Model road network topology as a graph
- **Input:** OpenStreetMap or coordinate data
- **Output:** Adjacency matrix A ∈ ℝ^(N×N)
- **Processing:** Gaussian kernel distance weighting
- **Normalization:** Compute Laplacian for GCN

### Layer 3: Features
**Role:** Transform raw data into model inputs
- **Sliding windows:** Past 12 timesteps → future 6 steps
- **Temporal encoding:** Cyclic sin/cos for hour/day
- **Normalization:** Per-node z-score (separate for each sensor)
- **Output shape:** (samples, N_nodes, T_window, N_features)

### Layer 4: Model Architecture
**Role:** Graph WaveNet - spatio-temporal neural network

**Spatial Block (Graph Convolution):**
- Diffusion convolutions with K=2 diffusion steps
- Learns relationships between nearby nodes
- Output: H ∈ ℝ^(N×d)

**Temporal Block (WaveNet TCN):**
- Dilated causal convolutions (1,2,4,8,16)
- Gated activation (tanh + sigmoid)
- Captures long-range dependencies without RNN

**Adaptive Adjacency:**
- Learnable embeddings E1, E2 ∈ ℝ^(N×10)
- Ã = softmax(ReLU(E1·E2^T))
- Model discovers hidden dependencies

**Total:** ~300K parameters, 2-3 layers

### Layer 5: Training
**Role:** Optimize model on historical data

**Data Split:** 70% train (earliest) / 10% val / 20% test (latest)
**Time-based:** Never shuffle - preserves temporal structure

**Optimization:**
- Optimizer: Adam (lr=0.001)
- Loss: MAE on normalized values
- Schedule: ReduceLROnPlateau (factor=0.5, patience=5)
- Early stopping: patience=20 epochs

**Hyperparameter Search:**
- Tool: Optuna with 50 trials
- Search space: lr, dropout, n_layers, hidden_dim, T_window
- Budget: 2-3 GPU hours

**Metrics:** MAE, RMSE, MAPE (logged to MLflow)

### Layer 6: Inference
**Role:** Make real-time predictions

**Pipeline:**
1. Get latest T timesteps from Redis
2. Apply saved scalers for normalization
3. Run model → get predictions
4. Denormalize back to original scale
5. Cache results (TTL=5 min) → 10× speed improvement

**API (FastAPI):**
- `/predict` - POST for batch predictions
- `/predict/node/{id}` - GET for single node
- `/health` - Service health check
- `/metrics` - Performance statistics

**Export:** PyTorch → ONNX (30-50% faster CPU inference)

### Layer 7: Deployment
**Role:** Containerize, orchestrate, monitor

**Docker:**
- Dockerfile.api (FastAPI server)
- Dockerfile.trainer (batch training)
- docker-compose.yml (full stack: API + DB + Redis + MLflow + Grafana)

**Kubernetes:**
- Deployment with 3 replicas
- HPA: scale 2-10 based on CPU/memory
- CronJob: weekly retraining
- Persistent volumes for models

**CI/CD (GitHub Actions):**
- Lint + test on every PR
- Build Docker images on merge
- Deploy staging → production
- Automated smoke tests

**Monitoring:**
- Prometheus: API latency (p99), error rates, RPS
- Grafana: dashboards for performance
- Model monitoring: PSI drift detection, MAE tracking

---

## Data Flow Example

```
Raw Data (traffic_2024.csv)
    ↓
[Layer 1] Validation → Clean & normalize
    ↓
[Layer 2] Graph building → Adjacency matrix
    ↓
[Layer 3] Features → Sliding windows + encoding
    ↓
[Layer 5] Training → Graph WaveNet optimization
    ↓
Trained Model (graph_wavenet.pt)
    ↓
[Layer 6] Inference
    ├─ Input: Latest traffic data
    ├─ Forward pass through model
    └─ Output: Speed predictions (next 30 min)
    ↓
[Layer 7] API Response
    └─ HTTP: {"predictions": [...], "confidence": 0.95}
```

---

## Technology Stack by Layer

| Layer | Component | Tech |
|-------|-----------|------|
| 1 | Collection | Kafka, REST APIs |
| 1 | Storage | PostgreSQL, Parquet |
| 2 | Graph | osmnx, NetworkX |
| 3 | Processing | Pandas, NumPy, PyTorch |
| 4 | Model | PyTorch, PyTorch Geometric |
| 5 | Training | PyTorch Lightning, Optuna, MLflow |
| 6 | Inference | FastAPI, ONNX Runtime, Redis |
| 7 | Deployment | Docker, Kubernetes, GitHub Actions |
| 7 | Monitoring | Prometheus, Grafana |

---

## Performance Targets

| Metric | Target | Typical |
|--------|--------|---------|
| MAE (test) | <5 km/h | 3-4 km/h |
| RMSE | <8 km/h | 5-6 km/h |
| Inference latency | <100ms | 50-80ms |
| Throughput | 1000 req/s | 1500 req/s |
| Availability | 99.5% | 99.9% |
| Model retraining | Weekly | 2-3 hours |

---

**See individual layer directories for detailed implementation.**
