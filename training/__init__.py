"""
Layer 5: Training
Обучение модели с гиперпараметризацией и мониторингом
"""

import logging
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class TrafficDataModule:
    """Управление данными для обучения"""
    
    def __init__(self, X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 batch_size: int = 32):
        
        self.batch_size = batch_size
        
        # Convert to tensors
        X_train_t = torch.from_numpy(X_train).float()
        y_train_t = torch.from_numpy(y_train).float()
        X_val_t = torch.from_numpy(X_val).float()
        y_val_t = torch.from_numpy(y_val).float()
        X_test_t = torch.from_numpy(X_test).float()
        y_test_t = torch.from_numpy(y_test).float()
        
        # Create datasets
        self.train_dataset = TensorDataset(X_train_t, y_train_t)
        self.val_dataset = TensorDataset(X_val_t, y_val_t)
        self.test_dataset = TensorDataset(X_test_t, y_test_t)
        
        logger.info(f"TrafficDataModule: train={len(self.train_dataset)}, "
                   f"val={len(self.val_dataset)}, test={len(self.test_dataset)}")
    
    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train, val, test dataloaders"""
        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, 
                                 shuffle=True, num_workers=0)
        val_loader = DataLoader(self.val_dataset, batch_size=self.batch_size * 2, 
                               shuffle=False, num_workers=0)
        test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size * 2, 
                                shuffle=False, num_workers=0)
        
        return train_loader, val_loader, test_loader


class Trainer:
    """Главный класс для обучения модели"""
    
    def __init__(self, model: nn.Module, device: str = 'cpu', 
                 learning_rate: float = 0.001, early_stopping_patience: int = 20):
        
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.early_stopping_patience = early_stopping_patience
        self.criterion = nn.L1Loss()  # MAE
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        logger.info(f"Trainer инициализирован на {device}")
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        
        # Early stopping check
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            self.patience_counter = 0
            return avg_loss, True  # model improved
        else:
            self.patience_counter += 1
            return avg_loss, False
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
             epochs: int = 100) -> Dict:
        """Полный цикл обучения"""
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, improved = self.validate(val_loader)
            
            self.scheduler.step(val_loss)
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}: "
                           f"train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
            
            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        return {
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch + 1,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Evaluate on test set"""
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(self.device)
                y_pred = self.model(X_batch)
                predictions.append(y_pred.cpu().numpy())
                targets.append(y_batch.cpu().numpy())
        
        predictions = np.concatenate(predictions)
        targets = np.concatenate(targets)
        
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
        
        return {
            'mae': mae,
            'rmse': rmse,
            'mape': mape,
            'predictions': predictions,
            'targets': targets
        }
    
    def save_model(self, filepath: str):
        """Сохранить модель"""
        torch.save(self.model.state_dict(), filepath)
        logger.info(f"Модель сохранена в {filepath}")
    
    def load_model(self, filepath: str):
        """Загрузить модель"""
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        logger.info(f"Модель загружена из {filepath}")


__all__ = ['Trainer', 'TrafficDataModule']
