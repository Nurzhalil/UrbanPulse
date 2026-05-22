#!/usr/bin/env python3
"""
Build road graph from OSM or provided coordinates
"""

import os
import sys
import logging
import numpy as np
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main graph building pipeline"""
    logger.info("=" * 60)
    logger.info("Graph Building Pipeline")
    logger.info("=" * 60)
    
    try:
        from graph_builder import GraphBuilder, GraphValidator
    except ImportError:
        logger.error("graph_builder module not found!")
        return
    
    # Create output directory
    output_path = "./data/processed"
    os.makedirs(output_path, exist_ok=True)
    
    # Build graph
    logger.info("Building road network graph...")
    builder = GraphBuilder(n_nodes=200)
    
    # Try to load from OSM
    try:
        logger.info("Attempting to load graph from OpenStreetMap...")
        builder.build_from_osm(place_name="Bishkek", simplify=True)
    except Exception as e:
        logger.warning(f"Could not load from OSM: {e}")
        logger.info("Using synthetic graph")
    
    # Create adjacency matrix
    logger.info("Creating adjacency matrix...")
    adjacency = builder.create_adjacency_matrix(distance_threshold=1000)
    
    # Compute Laplacian
    logger.info("Computing normalized Laplacian...")
    laplacian = builder.compute_normalized_laplacian(adjacency)
    
    # Validate graph
    logger.info("Validating graph...")
    validator = GraphValidator()
    connectivity = validator.check_connectivity(adjacency)
    is_symmetric = validator.check_symmetry(adjacency)
    
    logger.info(f"  Connected components: {connectivity['n_components']}")
    logger.info(f"  Is connected: {connectivity['is_connected']}")
    logger.info(f"  Is symmetric: {is_symmetric}")
    
    # Save matrices
    logger.info("Saving graph matrices...")
    np.save(os.path.join(output_path, 'adjacency_matrix.npy'), adjacency)
    np.save(os.path.join(output_path, 'laplacian_matrix.npy'), laplacian)
    
    logger.info("=" * 60)
    logger.info("Graph building complete!")
    logger.info(f"  Adjacency shape: {adjacency.shape}")
    logger.info(f"  Saved to {output_path}/")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
