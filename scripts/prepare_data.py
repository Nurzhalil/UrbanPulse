#!/usr/bin/env python3
"""
Prepare training data from raw traffic data
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_raw_data(data_path: str) -> pd.DataFrame:
    """Load raw traffic data"""
    logger.info(f"Loading traffic data from {data_path}...")
    
    # Load all CSV files
    dfs = []
    for file in Path(data_path).glob("*.csv"):
        logger.info(f"  Loading {file.name}")
        df = pd.read_csv(file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        dfs.append(df)
    
    traffic_df = pd.concat(dfs, ignore_index=True)
    traffic_df = traffic_df.sort_values('timestamp')
    logger.info(f"Loaded {len(traffic_df)} traffic records")
    
    return traffic_df

def validate_data(df: pd.DataFrame) -> dict:
    """Validate data quality"""
    logger.info("Validating data...")
    
    report = {
        'total_records': len(df),
        'date_range': f"{df['timestamp'].min()} to {df['timestamp'].max()}",
        'sensors': df['sensor_id'].nunique(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': len(df[df.duplicated(subset=['timestamp', 'sensor_id'])])
    }
    
    logger.info(f"  Total records: {report['total_records']}")
    logger.info(f"  Date range: {report['date_range']}")
    logger.info(f"  Unique sensors: {report['sensors']}")
    logger.info(f"  Duplicates: {report['duplicates']}")
    
    return report

def process_data(df: pd.DataFrame, output_path: str):
    """Process and save data"""
    logger.info("Processing data...")
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['timestamp', 'sensor_id'])
    
    # Sort by timestamp
    df = df.sort_values('timestamp')
    
    # Save processed data
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, 'traffic_processed.parquet')
    df.to_parquet(output_file)
    logger.info(f"Saved processed data to {output_file}")
    
    return df

def main():
    """Main pipeline"""
    logger.info("=" * 60)
    logger.info("Traffic Data Preparation Pipeline")
    logger.info("=" * 60)
    
    # Paths
    raw_path = "./data/raw"
    processed_path = "./data/processed"
    
    # Check if raw data exists
    if not os.path.exists(raw_path):
        logger.error(f"Raw data path {raw_path} does not exist!")
        logger.info("Please add your traffic data CSV files to ./data/raw/")
        return
    
    # Load data
    df = load_raw_data(raw_path)
    
    # Validate
    report = validate_data(df)
    
    # Process
    df = process_data(df, processed_path)
    
    logger.info("=" * 60)
    logger.info("Data preparation complete!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
