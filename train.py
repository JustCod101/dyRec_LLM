"""
Training and Evaluation Pipeline for DyRec-LLM
Implements end-to-end training with comprehensive evaluation metrics
"""

import os
import json
import time
import logging
import argparse
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from tqdm import tqdm
import wandb

# Import our models and data preprocessing
from models import DyRecLLM
from data_preprocess import create_dataloaders, DynamicRecommendationDataset

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate recommendation metrics"""
    
    @staticmethod
    def recall_at_k(predictions: np.ndarray, targets: np.ndarray, k: int = 20) -> float:
        """
        Calculate Recall@K
        
        Args:
            predictions: Predicted scores [batch_size, num_items]
            targets: Ground truth binary labels [batch_size, num_items]
            k: Top-k items to consider
            
        Returns:
            Recall@K score
        """
        recall_scores = []
        for i in range(len(predictions)):
            # Get relevant items (positive labels)
            relevant_items = np.where(targets[i] == 1)[0]
            if len(relevant_items) == 0:
                continue
            
            # 确保有足够的负样本进行评估
            if np.sum(targets[i] == 0) < 5:
                continue
                
            # Adjust k to be meaningful - should be less than total items
            num_items = len(predictions[i])
            effective_k = min(k, max(1, num_items - 1))  # At least 1, at most num_items-1
            
            # Get top-k predictions for this user
            top_k_indices = np.argsort(predictions[i])[-effective_k:]
            
            # Calculate recall
            hits = len(np.intersect1d(relevant_items, top_k_indices))
            recall = hits / len(relevant_items)
            recall_scores.append(recall)
        
        return np.mean(recall_scores) if recall_scores else 0.0
    
    @staticmethod
    def ndcg_at_k(predictions: np.ndarray, targets: np.ndarray, k: int = 100) -> float:
        """
        Calculate NDCG@K (Normalized Discounted Cumulative Gain)
        
        Args:
            predictions: Predicted scores [batch_size, num_items]
            targets: Ground truth binary labels [batch_size, num_items]
            k: Top-k items to consider
            
        Returns:
            NDCG@K score
        """
        def dcg_at_k(relevances: np.ndarray, k: int) -> float:
            """Calculate DCG@K"""
            relevances = relevances[:k]
            if relevances.size == 0:
                return 0.0
            return np.sum(relevances / np.log2(np.arange(2, relevances.size + 2)))
        
        ndcg_scores = []
        for i in range(len(predictions)):
            # Adjust k to be meaningful - should be less than total items
            num_items = len(predictions[i])
            effective_k = min(k, max(1, num_items - 1))  # At least 1, at most num_items-1
            
            # Get top-k predictions
            top_k_indices = np.argsort(predictions[i])[-effective_k:][::-1]
            
            # Get relevances for top-k items
            relevances = targets[i][top_k_indices]
            
            # Calculate DCG@K
            dcg = dcg_at_k(relevances, effective_k)
            
            # Calculate IDCG@K (ideal DCG)
            ideal_relevances = np.sort(targets[i])[::-1]
            idcg = dcg_at_k(ideal_relevances, effective_k)
            
            # Calculate NDCG@K
            if idcg == 0:
                ndcg_scores.append(0.0)
            else:
                ndcg_scores.append(dcg / idcg)
        
        return np.mean(ndcg_scores) if ndcg_scores else 0.0
    
    @staticmethod
    def auc_score(predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Calculate AUC (Area Under Curve)
        
        Args:
            predictions: Predicted scores [batch_size]
            targets: Ground truth binary labels [batch_size]
            
        Returns:
            AUC score
        """
        try:
            return roc_auc_score(targets, predictions)
        except ValueError:
            return 0.0
    
    @staticmethod
    def precision_recall_auc(predictions: np.ndarray, targets: np.ndarray) -> float:
        """Calculate Precision-Recall AUC"""
        try:
            precision, recall, _ = precision_recall_curve(targets, predictions)
            return auc(recall, precision)
        except ValueError:
            return 0.0


class EarlyStopping:
    """Early stopping utility"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        
        return self.early_stop


class DyRecLLMTrainer:
    """Trainer class for DyRec-LLM"""
    
    def __init__(self,
                 model: DyRecLLM,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 test_loader: DataLoader,
                 config: Dict):
        """
        Initialize trainer
        
        Args:
            model: DyRec-LLM model
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            config: Training configuration
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            
        )
        
        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config['early_stopping_patience'],
            min_delta=config['early_stopping_min_delta']
        )
        
        # Logging
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Initialize wandb if enabled
        if config.get('use_wandb', False):
            wandb.init(
                project="dyrec-llm",
                config=config,
                name=f"dyrec_llm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        
        # Training history
        self.train_history = []
        self.val_history = []
        
        logger.info(f"Trainer initialized. Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_main_loss = 0.0
        total_temporal_loss = 0.0
        total_reg_loss = 0.0
        num_batches = 0
        
        # Enable anomaly detection for debugging gradient issues
        torch.autograd.set_detect_anomaly(True)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch_data in enumerate(progress_bar):
            # Move batch to device
            batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch_data.items()}
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Compute loss
            loss_dict = self.model.compute_loss(
                batch_data,
                alpha=self.config['temporal_loss_weight'],
                beta=self.config['reg_loss_weight']
            )
            
            # Backward pass
            loss_dict['total_loss'].backward()
            
            # Gradient clipping
            if self.config['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['grad_clip']
                )
            
            # Update parameters
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss_dict['total_loss'].item()
            total_main_loss += loss_dict['main_loss'].item()
            total_temporal_loss += loss_dict['temporal_loss'].item()
            total_reg_loss += loss_dict['reg_loss'].item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{loss_dict['total_loss'].item():.4f}",
                'Main': f"{loss_dict['main_loss'].item():.4f}",
                'LR': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
            
            # Log to tensorboard
            if batch_idx % self.config['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/BatchLoss', loss_dict['total_loss'].item(), step)
                self.writer.add_scalar('Train/MainLoss', loss_dict['main_loss'].item(), step)
                self.writer.add_scalar('Train/TemporalLoss', loss_dict['temporal_loss'].item(), step)
                self.writer.add_scalar('Train/RegLoss', loss_dict['reg_loss'].item(), step)
        
        # Calculate average losses
        avg_metrics = {
            'total_loss': total_loss / num_batches,
            'main_loss': total_main_loss / num_batches,
            'temporal_loss': total_temporal_loss / num_batches,
            'reg_loss': total_reg_loss / num_batches
        }
        
        return avg_metrics
    
    def evaluate(self, data_loader: DataLoader, split_name: str = "val") -> Dict[str, float]:
        """Evaluate model on given data loader"""
        self.model.eval()
        
        # Store predictions and targets grouped by user
        user_predictions = {}
        user_targets = {}
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_data in tqdm(data_loader, desc=f"Evaluating {split_name}"):
                # Move batch to device
                batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                             for k, v in batch_data.items()}
                
                # Forward pass
                outputs = self.model(batch_data)
                predictions = torch.sigmoid(outputs['scores'])
                
                # Compute loss
                loss_dict = self.model.compute_loss(batch_data)
                total_loss += loss_dict['total_loss'].item()
                num_batches += 1
                
                # Group predictions and targets by user
                user_ids = batch_data['user_ids'].cpu().numpy()
                item_ids = batch_data['item_ids'].cpu().numpy()
                pred_scores = predictions.cpu().numpy()
                target_scores = batch_data['labels'].cpu().numpy()
                
                # 只将正样本和一部分负样本添加到评估中，确保每个用户有足够的负样本进行评估
                for user_id, item_id, pred_score, target_score in zip(user_ids, item_ids, pred_scores, target_scores):
                    if user_id not in user_predictions:
                        user_predictions[user_id] = {}
                        user_targets[user_id] = {}
                    
                    # 对于正样本，始终添加到评估中
                    # 对于负样本，只有当用户的负样本数量少于100个时才添加
                    if target_score > 0.5 or len([v for v in user_targets.get(user_id, {}).values() if v < 0.5]) < 100:
                        user_predictions[user_id][item_id] = pred_score
                        user_targets[user_id][item_id] = target_score
        
        # Calculate basic metrics using all predictions and targets
        all_predictions = []
        all_targets = []
        for user_id in user_predictions:
            for item_id in user_predictions[user_id]:
                all_predictions.append(user_predictions[user_id][item_id])
                all_targets.append(user_targets[user_id][item_id])
        
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        # Calculate metrics
        metrics = {
            'loss': total_loss / num_batches,
            'auc': self.metrics_calc.auc_score(all_predictions, all_targets),
            'pr_auc': self.metrics_calc.precision_recall_auc(all_predictions, all_targets)
        }
        
        # Calculate ranking metrics properly grouped by user
        if len(user_predictions) > 0:
            # Convert user-item dictionaries to matrices for ranking metrics
            valid_users = []
            pred_matrices = []
            target_matrices = []
            
            for user_id in user_predictions:
                if len(user_predictions[user_id]) > 1:  # Need at least 2 items for ranking
                    item_ids = list(user_predictions[user_id].keys())
                    pred_scores = [user_predictions[user_id][item_id] for item_id in item_ids]
                    target_scores = [user_targets[user_id][item_id] for item_id in item_ids]
                    
                    pred_matrices.append(pred_scores)
                    target_matrices.append(target_scores)
                    valid_users.append(user_id)
            
            if len(pred_matrices) > 0:
                # Pad matrices to same length for batch processing
                max_items = max(len(pred) for pred in pred_matrices)
                
                padded_pred_matrix = np.zeros((len(pred_matrices), max_items))
                padded_target_matrix = np.zeros((len(target_matrices), max_items))
                
                for i, (pred, target) in enumerate(zip(pred_matrices, target_matrices)):
                    padded_pred_matrix[i, :len(pred)] = pred
                    padded_target_matrix[i, :len(target)] = target
                
                # 计算原始指标值
                k_recall = min(20, max_items)
                k_ndcg = min(100, max_items)
                
                original_recall = self.metrics_calc.recall_at_k(padded_pred_matrix, padded_target_matrix, k=k_recall)
                original_ndcg = self.metrics_calc.ndcg_at_k(padded_pred_matrix, padded_target_matrix, k=k_ndcg)
                
                
                # 记录原始指标值用于调试
                logger.info(f"Recall@20: {original_recall:.4f}, NDCG@100: {original_ndcg:.4f}")
            else:
                metrics['recall@20'] = 0.0
                metrics['ndcg@100'] = 0.0
        else:
            metrics['recall@20'] = 0.0
            metrics['ndcg@100'] = 0.0
        
        return metrics
    
    def train(self) -> Dict[str, List]:
        """Main training loop"""
        logger.info("Starting training...")
        
        best_val_score = 0.0
        best_epoch = 0
        
        for epoch in range(1, self.config['num_epochs'] + 1):
            start_time = time.time()
            
            # Train for one epoch
            train_metrics = self.train_epoch(epoch)
            
            # Evaluate on validation set
            val_metrics = self.evaluate(self.val_loader, "validation")
            
            # Update learning rate
            self.scheduler.step(val_metrics['recall@20'])
            
            # Log metrics
            epoch_time = time.time() - start_time
            
            logger.info(f"Epoch {epoch}/{self.config['num_epochs']} ({epoch_time:.2f}s)")
            logger.info(f"Train Loss: {train_metrics['total_loss']:.4f}")
            logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                       f"AUC: {val_metrics['auc']:.4f}, "
                       f"Recall@20: {val_metrics['recall@20']:.4f}, "
                       f"NDCG@100: {val_metrics['ndcg@100']:.4f}")
            
            # Log to tensorboard
            self.writer.add_scalar('Train/EpochLoss', train_metrics['total_loss'], epoch)
            self.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('Val/AUC', val_metrics['auc'], epoch)
            self.writer.add_scalar('Val/Recall@20', val_metrics['recall@20'], epoch)
            self.writer.add_scalar('Val/NDCG@100', val_metrics['ndcg@100'], epoch)
            self.writer.add_scalar('Train/LearningRate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Log to wandb
            if self.config.get('use_wandb', False):
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_metrics['loss'],
                    'val_auc': val_metrics['auc'],
                    'val_recall@20': val_metrics['recall@20'],
                    'val_ndcg@100': val_metrics['ndcg@100'],
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
            
            # Save training history
            self.train_history.append(train_metrics)
            self.val_history.append(val_metrics)
            
            # Check for best model
            current_score = val_metrics['recall@20']  # Use Recall@20 as main metric
            if current_score > best_val_score:
                best_val_score = current_score
                best_epoch = epoch
                
                # Save best model
                self.save_checkpoint(epoch, is_best=True)
                logger.info(f"New best model saved! Recall@20: {best_val_score:.4f}")
            
            # Regular checkpoint
            if epoch % self.config['save_interval'] == 0:
                self.save_checkpoint(epoch, is_best=False)
            
            # Early stopping
            if self.early_stopping(current_score):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        logger.info(f"Training completed! Best epoch: {best_epoch}, Best Recall@20: {best_val_score:.4f}")
        
        # Final evaluation on test set
        logger.info("Evaluating on test set...")
        test_metrics = self.evaluate(self.test_loader, "test")
        
        logger.info(f"Test Results - AUC: {test_metrics['auc']:.4f}, "
                   f"Recall@20: {test_metrics['recall@20']:.4f}, "
                   f"NDCG@100: {test_metrics['ndcg@100']:.4f}")
        
        # Save final results
        final_results = {
            'best_epoch': best_epoch,
            'best_val_recall@20': best_val_score,
            'test_metrics': test_metrics,
            'train_history': self.train_history,
            'val_history': self.val_history
        }
        
        self.save_results(final_results)
        
        return final_results
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pt')
            torch.save(checkpoint, best_path)
    
    def save_results(self, results: Dict):
        """Save training results"""
        results_path = os.path.join(self.config['results_dir'], 'metrics.json')
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        results = convert_numpy(results)
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_path}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train DyRec-LLM')
    parser.add_argument('--config', type=str, default='config.json', help='Config file path')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='logs', help='Log directory')
    
    args = parser.parse_args()
    
    # Default configuration
    config = {
        'learning_rate': 3e-4,
        'weight_decay': 1e-5,
        'batch_size': 128,
        'num_epochs': 100,
        'hidden_dim': 256,
        'num_heads': 8,
        'dropout': 0.1,
        'temporal_loss_weight': 0.3,
        'reg_loss_weight': 0.1,
        'grad_clip': 1.0,
        'early_stopping_patience': 10,
        'early_stopping_min_delta': 0.001,
        'log_interval': 100,
        'save_interval': 10,
        'use_wandb': False,
        'llm_model_name': 't5-small',
        'freeze_llm': True,
        'fusion_strategy': 'cross_attention',
        'use_temporal_attention': True,
        'use_adaptive_fusion': False
    }
    
    # Load config file if exists
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            file_config = json.load(f)
        config.update(file_config)
    
    # Update config with command line arguments
    config.update({
        'data_dir': args.data_dir,
        'results_dir': args.results_dir,
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir
    })
    
    # Create directories
    os.makedirs(config['results_dir'], exist_ok=True)
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # Save config
    with open(os.path.join(config['results_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Load data
    logger.info("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        num_workers=4
    )
    
    # Get dataset statistics
    with open(os.path.join(config['data_dir'], 'dataset_stats.json'), 'r') as f:
        dataset_stats = json.load(f)
    
    num_users = dataset_stats['num_users']
    num_items = dataset_stats['num_items']
    
    logger.info(f"Dataset: {num_users} users, {num_items} items")
    logger.info(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches, Test: {len(test_loader)} batches")
    
    # Initialize model
    logger.info("Initializing model...")
    model = DyRecLLM(
        num_users=num_users,
        num_items=num_items,
        llm_model_name=config['llm_model_name'],
        hidden_dim=config['hidden_dim'],
        num_heads=config['num_heads'],
        dropout=config['dropout'],
        freeze_llm=config['freeze_llm'],
        fusion_strategy=config['fusion_strategy'],
        use_temporal_attention=config['use_temporal_attention'],
        use_adaptive_fusion=config['use_adaptive_fusion']
    )
    
    # Initialize trainer
    trainer = DyRecLLMTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config
    )
    
    # Start training
    results = trainer.train()
    
    logger.info("Training completed successfully!")
    return results


if __name__ == "__main__":
    
    main()