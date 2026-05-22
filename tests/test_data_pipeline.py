"""
Unit tests for data pipeline
"""

import pytest
import numpy as np
import pandas as pd
from data_pipeline import DataValidator, DataPreprocessor

class TestDataValidator:
    """Test data validation functions"""
    
    def test_check_missing_values(self):
        """Test missing value detection"""
        df = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=100),
            'sensor_id': [1] * 100,
            'speed': [45.0] * 50 + [np.nan] * 50  # 50% missing
        })
        
        result = DataValidator.check_missing_values(df, threshold=0.2)
        assert result['status'] == 'WARN'
        assert 'speed' in result['problematic_columns']
    
    def test_detect_outliers(self):
        """Test outlier detection"""
        values = np.array([10, 12, 11, 100, 10.5, 11.5, 12.5])  # 100 is outlier
        clean, info = DataValidator.detect_outliers(values, method='iqr')
        
        assert info['n_outliers'] == 1
        assert len(clean) == 6
    
    def test_remove_duplicates(self):
        """Test duplicate removal"""
        df = pd.DataFrame({
            'timestamp': [1, 1, 2, 3, 3],
            'sensor_id': [1, 1, 1, 1, 1],
            'speed': [45, 45, 50, 55, 55]
        })
        
        df_clean = DataValidator.remove_duplicates(df)
        assert len(df_clean) == 3


class TestDataPreprocessor:
    """Test data preprocessing functions"""
    
    def test_normalize_zscore(self):
        """Test z-score normalization"""
        values = np.array([10, 20, 30, 40, 50], dtype=float)
        normalized, mean, std = DataPreprocessor.normalize_zscore(values)
        
        assert np.isclose(normalized.mean(), 0, atol=1e-10)
        assert np.isclose(normalized.std(), 1, atol=1e-10)
    
    def test_normalize_denormalize(self):
        """Test normalization and denormalization consistency"""
        values = np.array([10, 20, 30, 40, 50], dtype=float)
        normalized, mean, std = DataPreprocessor.normalize_zscore(values)
        denormalized = normalized * std + mean
        
        assert np.allclose(values, denormalized)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
