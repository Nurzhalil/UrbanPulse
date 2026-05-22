"""
FastAPI Application for Traffic Forecasting
Layer 6: Inference API Endpoints
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import logging
import os

# Import inference engine
from inference import InferenceEngine, format_predictions

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="UrbanPulse Traffic Forecasting API",
    description="Real-time traffic prediction using Graph WaveNet",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize inference engine
inference_engine = None

@app.on_event("startup")
async def startup():
    """Initialize inference engine on startup"""
    global inference_engine
    
    model_path = os.getenv("MODEL_PATH", "./models/graph_wavenet.pt")
    scaler_path = os.getenv("SCALER_PATH", "./models/scalers.pkl")
    
    inference_engine = InferenceEngine(model_path, scaler_path)
    inference_engine.load_model(model_path)
    inference_engine.load_scaler(scaler_path)
    
    logger.info("API запущена успешно")


# ===== Pydantic Models =====

class PredictionRequest(BaseModel):
    """Request model for predictions"""
    input_data: List[List[float]]
    horizon_minutes: int = 30
    node_ids: Optional[List[int]] = None


class PredictionResponse(BaseModel):
    """Response model"""
    node_id: int
    speed_predictions: List[float]
    horizon_minutes: List[int]
    confidence: float


# ===== API Endpoints =====

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "service": "UrbanPulse API"
    }


@app.post("/predict")
async def predict(request: PredictionRequest):
    """
    Make traffic speed predictions
    
    Example:
    ```
    POST /predict
    {
        "input_data": [[45.2, 150, 0.75], ...],  # [speed, volume, occupancy] for each node
        "horizon_minutes": 30,
        "node_ids": [0, 1, 5]
    }
    ```
    """
    try:
        # Convert input to numpy array
        X = np.array(request.input_data, dtype=np.float32)
        
        # Run inference
        result = inference_engine.predict(X, request.node_ids)
        
        # Format response
        node_ids = request.node_ids or list(range(result['shape'][1]))
        predictions = format_predictions(
            np.array(result['predictions']), 
            node_ids
        )
        
        return {
            "success": True,
            "data": predictions,
            "metadata": {
                "horizon_minutes": request.horizon_minutes,
                "timestamp": result['timestamp']
            }
        }
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predict/node/{node_id}")
async def predict_for_node(
    node_id: int,
    horizon: int = Query(30, description="Forecast horizon in minutes")
):
    """
    Get predictions for specific node
    
    Example: GET /predict/node/5?horizon=30
    """
    try:
        # Mock data for now - в реальности загружать последние данные
        X = np.random.rand(1, 200, 12, 3).astype(np.float32)
        
        result = inference_engine.predict(X, [node_id])
        
        return {
            "node_id": node_id,
            "speed_forecast": result['predictions'][0, 0, :].tolist(),
            "horizon_minutes": horizon,
            "unit": "km/h"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics():
    """
    Get model and API metrics
    """
    return {
        "model": {
            "name": "Graph WaveNet",
            "version": "1.0",
            "input_dim": 3,
            "output_horizon": 6
        },
        "api": {
            "requests_total": 0,
            "requests_errors": 0,
            "avg_latency_ms": 0
        }
    }


@app.get("/")
async def root():
    """Root endpoint with documentation"""
    return {
        "service": "UrbanPulse Traffic Forecasting API",
        "version": "0.1.0",
        "documentation": "/docs",
        "endpoints": {
            "health": "GET /health",
            "predict": "POST /predict",
            "predict_node": "GET /predict/node/{node_id}",
            "metrics": "GET /metrics"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
