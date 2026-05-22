"""
Layer 4: Model
Graph WaveNet архитектура для прогнозирования трафика
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class DiffusionConvLayer(nn.Module):
    """Spatial блок - диффузионная граф-свёртка"""
    
    def __init__(self, input_dim: int, output_dim: int, max_diffusion_step: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.max_diffusion_step = max_diffusion_step
        
        # Весовые матрицы для разных шагов диффузии
        self.weights = nn.ModuleList([
            nn.Linear(input_dim, output_dim) 
            for _ in range(max_diffusion_step + 1)
        ])
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: node features (B * T, N, F_in) or (N, F_in)
            adj: adjacency matrix (N, N)
        
        Returns:
            output (B * T, N, F_out) or (N, F_out)
        """
        # If x is 2D, make it 3D temporarily to simplify logic
        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(0)
            
        output = self.weights[0](x)  # d=0 step
        
        # Add diffusion steps
        supports = [adj]
        for d in range(1, self.max_diffusion_step + 1):
            supports.append(torch.mm(adj, supports[-1]))
        
        for d, support in enumerate(supports[1:], 1):
            output = output + self.weights[d](torch.matmul(support, x))
            
        if is_2d:
            output = output.squeeze(0)
        
        return output


class TemporalConvLayer(nn.Module):
    """Temporal блок - WaveNet TCN с dilated causal convolutions"""
    
    def __init__(self, input_dim: int, output_dim: int, dilation: int = 1, 
                 kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        
        # Gated Activation (tanh + sigmoid)
        self.conv_tanh = nn.Conv1d(
            input_dim, output_dim, kernel_size,
            padding=(kernel_size - 1) * dilation, dilation=dilation
        )
        self.conv_sigmoid = nn.Conv1d(
            input_dim, output_dim, kernel_size,
            padding=(kernel_size - 1) * dilation, dilation=dilation
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, T, F_in) или (B, F_in, T) - в зависимости от контекста
        
        Returns:
            output: (B, F_out, T)
        """
        # Gated activation
        tanh_out = torch.tanh(self.conv_tanh(x))
        sigmoid_out = torch.sigmoid(self.conv_sigmoid(x))
        output = tanh_out * sigmoid_out
        
        output = self.dropout(output)
        
        # Remove padding due to causal convolution
        return output[:, :, :x.size(-1)]


class AdaptiveAdjacencyMatrix(nn.Module):
    """Обучаемая матрица смежности"""
    
    def __init__(self, n_nodes: int, embedding_dim: int = 10):
        super().__init__()
        self.n_nodes = n_nodes
        self.embedding_dim = embedding_dim
        
        # Обучаемые embeddings
        self.E1 = nn.Parameter(torch.randn(n_nodes, embedding_dim))
        self.E2 = nn.Parameter(torch.randn(n_nodes, embedding_dim))
        
        nn.init.xavier_uniform_(self.E1)
        nn.init.xavier_uniform_(self.E2)
    
    def forward(self) -> torch.Tensor:
        """
        Вычислить адаптивную матрицу смежности
        Ã = softmax(ReLU(E1 @ E2^T))
        
        Returns:
            adjacency matrix (N, N)
        """
        adj = torch.relu(torch.mm(self.E1, self.E2.t()))
        adj = F.softmax(adj, dim=1)
        return adj


class SpatialTemporalBlock(nn.Module):
    """Связующий блок пространственных и временных свёрток"""
    
    def __init__(self, in_dim: int, out_dim: int, max_diffusion_step: int = 2, 
                 dilation: int = 1, dropout: float = 0.5):
        super().__init__()
        self.tcn = TemporalConvLayer(in_dim, out_dim, dilation=dilation, dropout=dropout)
        self.gcn = DiffusionConvLayer(out_dim, out_dim, max_diffusion_step=max_diffusion_step)
        
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, T, F_in)
            adj: (N, N)
        Returns:
            output: (B, N, T, F_out)
        """
        batch_size, n_nodes, window_size, n_features = x.shape
        
        # 1. Temporal Conv over T
        # Reshape for 1D convolution: (B * N, F_in, T)
        x_t = x.permute(0, 1, 3, 2).reshape(batch_size * n_nodes, n_features, window_size)
        x_t = self.tcn(x_t)  # (B * N, F_out, T)
        
        # Reshape and permute back to (B, N, T, F_out)
        x_t = x_t.reshape(batch_size, n_nodes, -1, window_size).permute(0, 1, 3, 2)
        
        # 2. Spatial Conv (GCN) over N
        # Reshape to (B * T, N, F_out)
        x_s = x_t.permute(0, 2, 1, 3).reshape(batch_size * window_size, n_nodes, -1)
        x_s = self.gcn(x_s, adj)  # (B * T, N, F_out)
        
        # Reshape back to (B, N, T, F_out)
        x_out = x_s.reshape(batch_size, window_size, n_nodes, -1).permute(0, 2, 1, 3)
        
        return x_out


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet - основная модель для прогнозирования трафика
    Комбинирует пространственные (GCN) и временные (TCN) свёртки
    """
    
    def __init__(self, n_nodes: int, input_dim: int, output_dim: int, 
                 hidden_dim: int = 32, n_layers: int = 2, 
                 dropout: float = 0.5, window_size: int = 12, horizon: int = 6):
        super().__init__()
        
        self.n_nodes = n_nodes
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        self.horizon = horizon
        
        logger.info(f"Инициализирован Graph WaveNet: "
                   f"nodes={n_nodes}, hidden={hidden_dim}, layers={n_layers}")
        
        # Adaptive adjacency matrix
        self.adaptive_adj = AdaptiveAdjacencyMatrix(n_nodes, embedding_dim=10)
        
        # Stack of spatial-temporal blocks
        self.st_blocks = nn.ModuleList()
        for i in range(n_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            self.st_blocks.append(SpatialTemporalBlock(
                in_dim=in_dim,
                out_dim=hidden_dim,
                max_diffusion_step=2,
                dilation=2**i,
                dropout=dropout
            ))
        
        # Output projection
        self.fc_output = nn.Sequential(
            nn.Linear(hidden_dim * window_size, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, horizon)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: input tensor (B, N, T, F_in)
            adj: optional adjacency matrix (N, N). If None, use adaptive
        
        Returns:
            predictions (B, N, H)
        """
        batch_size, n_nodes, window_size, n_features = x.shape
        
        # Get adjacency matrix
        if adj is None:
            adj = self.adaptive_adj()
        elif not isinstance(adj, torch.Tensor):
            adj = torch.from_numpy(adj).float().to(x.device)
        else:
            adj = adj.float().to(x.device)
        
        # Spatial-Temporal blocks
        for st_block in self.st_blocks:
            x = st_block(x, adj)
        
        # Output projection
        x = x.permute(0, 1, 3, 2).reshape(batch_size, n_nodes, -1)  # (B, N, hidden*T)
        output = self.fc_output(x)  # (B, N, H)
        
        return output


def create_model(config: dict) -> GraphWaveNet:
    """Создать модель из конфига"""
    model = GraphWaveNet(
        n_nodes=config.get('n_nodes', 200),
        input_dim=config.get('n_features', 3),
        output_dim=1,
        hidden_dim=config.get('hidden_dim', 32),
        n_layers=config.get('num_layers', 2),
        dropout=config.get('dropout', 0.5),
        window_size=config.get('T_window', 12),
        horizon=config.get('H_horizon', 6)
    )
    return model


__all__ = ['GraphWaveNet', 'AdaptiveAdjacencyMatrix', 'DiffusionConvLayer', 
           'TemporalConvLayer', 'SpatialTemporalBlock', 'create_model']
