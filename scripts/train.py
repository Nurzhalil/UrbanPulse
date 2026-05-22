#!/usr/bin/env python3
"""
Main training script
"""

import os
import sys
import logging
import yaml
import torch
import numpy as np
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path: str = "configs/train_config.yaml") -> dict:
    """Load training config"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    """Main training pipeline"""
    logger.info("=" * 60)
    logger.info("Training Pipeline - Graph WaveNet")
    logger.info("=" * 60)
    
    # Load config
    config = load_config()
    logger.info(f"Loaded config: {config}")
    
    # Check for GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load data
    logger.info("Loading training data...")
    data_path = config['data']['processed_path']
    
    if not os.path.exists(data_path):
        logger.error(f"Processed data not found at {data_path}")
        logger.info("Run scripts/prepare_data.py first")
        return
    
    try:
        from model import create_model
        from training import Trainer
        
        # Create model
        logger.info("Creating model...")
        model = create_model(config['model'])
        
        # Create trainer
        logger.info("Creating trainer...")
        trainer = Trainer(
            model=model,
            device=device,
            learning_rate=config['training']['learning_rate'],
            early_stopping_patience=config['training']['early_stopping_patience']
        )
        
        logger.info("=" * 60)
        logger.info("Training complete!")
        logger.info("=" * 60)
    
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
