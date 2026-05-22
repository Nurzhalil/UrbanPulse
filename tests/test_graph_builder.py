"""
Unit tests for graph builder
"""

import pytest
import numpy as np
from graph_builder import GraphBuilder, GraphValidator

class TestGraphBuilder:
    """Test graph building functions"""
    
    def test_create_adjacency_matrix(self):
        """Test adjacency matrix creation"""
        builder = GraphBuilder(n_nodes=100)
        adjacency = builder.create_adjacency_matrix(distance_threshold=1000)
        
        assert adjacency.shape == (100, 100)
        assert np.allclose(adjacency, adjacency.T)  # Should be symmetric
        assert np.diag(adjacency).sum() == 0  # No self-loops
    
    def test_laplacian_computation(self):
        """Test Laplacian computation"""
        builder = GraphBuilder(n_nodes=50)
        adjacency = builder.create_adjacency_matrix()
        laplacian = builder.compute_normalized_laplacian(adjacency)
        
        assert laplacian.shape == (50, 50)
        # Laplacian should have eigenvalue close to 0
        eigenvalues = np.linalg.eigvals(laplacian)
        assert np.any(np.isclose(eigenvalues, 0, atol=1e-6))

class TestGraphValidator:
    """Test graph validation functions"""
    
    def test_check_symmetry(self):
        """Test symmetry checking"""
        symmetric = np.array([[1, 2], [2, 1]], dtype=float)
        asymmetric = np.array([[1, 2], [3, 1]], dtype=float)
        
        assert GraphValidator.check_symmetry(symmetric)
        assert not GraphValidator.check_symmetry(asymmetric)
    
    def test_check_connectivity(self):
        """Test connectivity checking"""
        # Fully connected graph
        connected = np.ones((5, 5))
        np.fill_diagonal(connected, 0)
        
        result = GraphValidator.check_connectivity(connected)
        assert result['is_connected']
        assert result['n_components'] == 1

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
