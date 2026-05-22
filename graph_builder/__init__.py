"""
Layer 2: Graph Builder
Построение графа дорожной сети и матриц смежности
"""

import logging
import numpy as np
from typing import Tuple, Dict, Optional
import networkx as nx

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Построение граф-структуры дорожной сети"""
    
    def __init__(self, n_nodes: int = 200):
        self.n_nodes = n_nodes
        self.graph = nx.Graph()
        logger.info(f"GraphBuilder инициализирован для {n_nodes} узлов")
    
    def build_from_osm(self, place_name: str = "Bishkek", simplify: bool = True):
        """
        Загрузить граф дорог из OSM через osmnx
        (требует установки osmnx)
        
        Args:
            place_name: название города
            simplify: упростить граф
        """
        try:
            import osmnx as ox
            self.graph = ox.graph_from_place(place_name, network_type='drive', simplify=simplify)
            logger.info(f"Граф загружен из OSM: {len(self.graph.nodes)} узлов")
        except ImportError:
            logger.warning("osmnx не установлена. Используйте pip install osmnx")
    
    def create_adjacency_matrix(self, distance_threshold: float = 1000.0) -> np.ndarray:
        """
        Создать матрицу смежности на основе расстояний
        
        Args:
            distance_threshold: максимальное расстояние между узлами [м]
            
        Returns:
            Матрица смежности A ∈ ℝ^(N×N)
        """
        # Симуляция координат узлов (в реальности из OSM)
        np.random.seed(42)
        node_coords = np.random.uniform(-5, 5, size=(self.n_nodes, 2))
        
        # Вычислить евклидовы расстояния
        distances = np.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                distances[i, j] = np.linalg.norm(node_coords[i] - node_coords[j])
        
        # Гауссовское ядро: A[i,j] = exp(-d²/σ²) если d < порог
        sigma = np.std(distances[distances > 0])
        adjacency = np.exp(-distances**2 / (sigma**2 + 1e-8))
        
        # Зануление расстояний больше threshold
        adjacency[distances > distance_threshold] = 0
        np.fill_diagonal(adjacency, 0)  # Без самосвязей
        
        logger.info(f"Матрица смежности создана: {adjacency.shape}, средняя связность: {adjacency.sum() / self.n_nodes:.2f}")
        return adjacency
    
    def compute_normalized_laplacian(self, adjacency: np.ndarray) -> np.ndarray:
        """
        Вычислить нормализованный лапласиан
        L̃ = I - D^(-1/2) * A * D^(-1/2)
        
        Args:
            adjacency: матрица смежности
            
        Returns:
            Нормализованный лапласиан
        """
        # Матрица степеней
        degree = np.sum(adjacency, axis=1)
        degree_inv_sqrt = np.diag(1.0 / np.sqrt(degree + 1e-8))
        
        # L̃ = I - D^(-1/2) * A * D^(-1/2)
        identity = np.eye(self.n_nodes)
        laplacian = identity - degree_inv_sqrt @ adjacency @ degree_inv_sqrt
        
        logger.info(f"Нормализованный лапласиан вычислен: {laplacian.shape}")
        return laplacian
    
    def snap_sensors_to_nodes(self, sensor_coords: np.ndarray, 
                             node_coords: np.ndarray, 
                             radius_m: float = 50.0) -> np.ndarray:
        """
        Привязать сенсоры к ближайшим узлам графа
        
        Args:
            sensor_coords: координаты сенсоров (lat, lon)
            node_coords: координаты узлов графа
            radius_m: максимальный радиус привязки [м]
            
        Returns:
            Массив индексов узлов для каждого сенсора
        """
        n_sensors = len(sensor_coords)
        node_mapping = np.zeros(n_sensors, dtype=int)
        
        for i, sensor_pos in enumerate(sensor_coords):
            # Найти ближайший узел
            distances = np.linalg.norm(node_coords - sensor_pos, axis=1)
            nearest_idx = np.argmin(distances)
            
            # Проверить радиус
            if distances[nearest_idx] < radius_m:
                node_mapping[i] = nearest_idx
            else:
                logger.warning(f"Сенсор {i} не может быть привязан (дальше {radius_m}м)")
                node_mapping[i] = -1  # Не привязан
        
        return node_mapping


class GraphValidator:
    """Валидация построенного графа"""
    
    @staticmethod
    def check_connectivity(adjacency: np.ndarray) -> Dict:
        """Проверить связность графа"""
        # Создать networkx граф из матрицы смежности
        G = nx.Graph(adjacency > 0)
        n_components = nx.number_connected_components(G)
        
        return {
            'n_components': n_components,
            'is_connected': n_components == 1,
            'largest_component_size': len(max(nx.connected_components(G), key=len))
        }
    
    @staticmethod
    def check_symmetry(adjacency: np.ndarray, tolerance: float = 1e-6) -> bool:
        """Проверить симметричность матрицы смежности"""
        return np.allclose(adjacency, adjacency.T, atol=tolerance)


__all__ = ['GraphBuilder', 'GraphValidator']
