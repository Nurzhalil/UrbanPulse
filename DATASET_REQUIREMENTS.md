# Dataset Requirements for Traffic Forecasting

## Overview

This document describes the exact data requirements for training the Graph WaveNet traffic forecasting model.

## Data Format and Structure

### Raw Traffic Data

**File Format:** CSV (Comma-Separated Values)
**Time Format:** ISO 8601 (YYYY-MM-DD HH:MM:SS)
**Decimal Separator:** . (point)

**Required Columns:**

| Column | Type | Unit | Description |
|--------|------|------|-------------|
| timestamp | datetime | - | Time of measurement (UTC) |
| sensor_id | integer | - | Unique sensor/sensor identifier |
| speed | float | km/h | Average speed on the sensor |
| volume | integer | vehicles/5min | Number of vehicles in 5-minute window |
| occupancy | float | % | Road occupancy (0-100) |

**Example CSV:**
```csv
timestamp,sensor_id,speed,volume,occupancy
2024-01-01 08:00:00,sensor_001,45.2,150,75.3
2024-01-01 08:05:00,sensor_001,42.1,165,82.1
2024-01-01 08:10:00,sensor_001,50.5,140,68.9
```

### Minimum Dataset Requirements

| Parameter | Requirement | Notes |
|-----------|-------------|-------|
| **Time Period** | 12+ months | Capture seasonal patterns |
| **Number of Sensors** | 150-300 | Depends on city size |
| **Temporal Resolution** | 5 minutes | Consistent frequency |
| **Geographic Coverage** | City-wide | Representative coverage |
| **Data Completeness** | >80% | Tolerance for missing data |
| **Uptime** | >90% per sensor | Remove sensors with <90% uptime |

### Data Characteristics for Bishkek, Kyrgyzstan

**Recommended Sensors:** 200-250
**Time Zones:** UTC+6
**Peak Hours:** 7-9 AM, 5-7 PM (local time)
**Seasonal Variations:** 
- Winter traffic: Dec-Feb (snowy conditions)
- Summer traffic: Jun-Aug (lighter congestion)
- Spring/Fall: Moderate patterns

## External Data Sources

### 1. Weather Data

**API:** OpenWeatherMap / Local Weather Service
**Frequency:** Hourly
**Required Variables:**
- Temperature (°C)
- Humidity (%)
- Precipitation (mm)
- Wind speed (m/s)

**Format:**
```csv
timestamp,temperature,humidity,precipitation,wind_speed
2024-01-01 08:00:00,5.2,65.3,0,1.5
```

### 2. Calendar Events

**Required Information:**
- Public holidays
- Weekends
- Major events (concerts, sports)
- School holidays

**Format:**
```csv
date,event_type,description
2024-01-01,holiday,New Year
2024-03-08,holiday,Women's Day
```

### 3. Road Network Graph

**Source:** OpenStreetMap (OSM)
**Data Elements:**
- Street topology (nodes and edges)
- Speed limits per road
- Number of lanes
- One-way streets

**Alternative:** Provide in format:
```
node_id, latitude, longitude, node_type
1, 42.8746, 74.5698, intersection
2, 42.8751, 74.5705, intersection
```

## Data Quality Standards

### Validation Rules

1. **Missing Values:**
   - Per sensor: <20% allowed (will be interpolated)
   - Per time step: <30% allowed

2. **Outliers:**
   - Speed: 0-150 km/h (valid range for city traffic)
   - Volume: 0-500 vehicles/5min
   - Occupancy: 0-100%

3. **Duplicates:**
   - Remove exact duplicates (same timestamp, sensor_id)
   - Keep only one record per (timestamp, sensor_id) pair

4. **Time Consistency:**
   - All timestamps in UTC
   - No gaps >1 hour per sensor
   - No overlapping timestamps

### Data Quality Report

After loading, the system generates:
```
Total Records: 1,234,567
Date Range: 2023-01-01 to 2023-12-31
Unique Sensors: 245
Missing Values:
  - sensor_001: 2.3%
  - sensor_002: 1.8%
  ...
Duplicates Found: 12
Outliers Detected: 156
```

## Directory Structure

```
data/
├── raw/
│   ├── traffic_2024.csv          # Main traffic data
│   ├── traffic_2023.csv
│   ├── weather_2024.csv          # Weather data
│   ├── events_2024.csv           # Events/holidays
│   └── sensor_metadata.csv       # Sensor locations
├── processed/
│   ├── traffic_normalized.parquet
│   ├── adjacency_matrix.npy
│   ├── laplacian_matrix.npy
│   └── features_train.pt
└── splits/
    ├── train_indices.npy
    ├── val_indices.npy
    └── test_indices.npy
```

## Data Preparation Workflow

### Step 1: Place Raw Data
```bash
cp traffic.csv data/raw/
cp weather.csv data/raw/
cp events.csv data/raw/
```

### Step 2: Validate Data
```bash
python scripts/prepare_data.py
```

**Output:**
- Validation report
- Data quality metrics
- Missing data summary

### Step 3: Build Graph
```bash
python scripts/build_graph.py
```

**Output:**
- Adjacency matrix: `data/processed/adjacency_matrix.npy`
- Laplacian matrix: `data/processed/laplacian_matrix.npy`

### Step 4: Extract Features
```bash
python scripts/extract_features.py
```

**Output:**
- Features tensors: `data/processed/features_train.pt`
- Scalers: `models/scalers.pkl`

### Step 5: Train Model
```bash
python training/train.py --config configs/train_config.yaml
```

## Data Statistics Example

For Bishkek with 200 sensors over 12 months:

```
Dataset Statistics:
- Total samples: ~105,000 (12 months * 365 days * 24 hours * 12 * 5-min intervals)
- Train set: ~73,500 samples
- Val set: ~10,500 samples
- Test set: ~21,000 samples

Average Speed Distribution:
- Min: 5 km/h
- Q1: 25 km/h
- Median: 45 km/h
- Q3: 65 km/h
- Max: 120 km/h

Peak Hours (Most Congestion):
- Morning: 07:00-09:00
- Evening: 17:00-19:00
```

## Important Notes

⚠️ **Before Training:**
- Ensure all timestamps are in UTC
- Check for sensor coordinate validity
- Verify data frequency is consistent (5 minutes)
- Remove sensors with >10% missing data
- Validate speed ranges (0-150 km/h)

⚠️ **Time-Based Split:**
- NEVER shuffle time series data randomly
- Use chronological split: earliest data for train
- Ensures realistic evaluation

⚠️ **Data Privacy:**
- Anonymize sensor IDs if sharing
- Aggregate location data to zones
- Never include personal vehicle information

## Providing Your Data

Please provide files in this format:

1. **traffic_raw.csv** - Main traffic time series
2. **weather_raw.csv** - Weather data (optional)
3. **events_raw.csv** - Calendar events (optional)
4. **sensor_metadata.csv** - Sensor locations (optional)

Place them in `data/raw/` and run:
```bash
python scripts/prepare_data.py
python scripts/build_graph.py
python training/train.py
```

---

**Questions?** Check the main README.md or review `scripts/prepare_data.py`
