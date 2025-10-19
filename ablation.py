"""
Ablation Studies for DyRec-LLM
Tests different model variants to understand component contributions
"""

import os
import json
import logging
import argparse
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import DyRecLLM
from data_preprocess import create_dataloaders
from train import DyRecLLMTrainer, MetricsCalculator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AblationDyRecLLM(DyRecLLM):
    """
    Modified DyRec-LLM for ablation studies
    Allows disabling specific components
    """
    
    def __init__(self, 
                 ablation_config: Dict,
                 *args, **kwargs):
        """
        Initialize ablation model
        
        Args:
            ablation_config: Configuration specifying which components to disable
                - disable_tgn: Remove temporal graph network
                - disable_llm: Remove LLM semantic encoder
                - disable_graph_attention: Remove graph attention bias
                - disable_prompt: Use random text instead of structured prompts
        """
        super().__init__(*args, **kwargs)
        
        self.ablation_config = ablation_config
        
        # Disable components based on ablation config
        if ablation_config.get('disable_tgn', False):
            logger.info("Ablation: Disabling TGN encoder")
            # Replace TGN with simple embeddings
            self.tgn_encoder = SimpleEmbeddingEncoder(
                num_users=self.num_users,
                num_items=self.num_items,
                hidden_dim=self.hidden_dim
            )
        
        if ablation_config.get('disable_llm', False):
            logger.info("Ablation: Disabling LLM encoder")
            # Replace LLM with random embeddings
            self.llm_encoder = RandomEmbeddingEncoder(
                hidden_dim=self.hidden_dim
            )
        
        if ablation_config.get('disable_graph_attention', False):
            logger.info("Ablation: Disabling graph attention")
            # Modify fusion module to not use graph structure
            self.fusion_module.use_graph_structure = False
        
        self.disable_prompt = ablation_config.get('disable_prompt', False)
        if self.disable_prompt:
            logger.info("Ablation: Disabling structured prompts")
    
    def prepare_text_inputs(self, batch_data: Dict) -> List[str]:
        """Override to use random text when prompts are disabled"""
        if self.disable_prompt:
            # Return random text instead of structured prompts
            batch_size = len(batch_data['user_ids'])
            random_texts = [
                f"Random text {i} for user item interaction"
                for i in range(batch_size)
            ]
            return random_texts
        else:
            return super().prepare_text_inputs(batch_data)


class SimpleEmbeddingEncoder(nn.Module):
    """Simple embedding encoder to replace TGN"""
    
    def __init__(self, num_users: int, num_items: int, hidden_dim: int):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, hidden_dim)
        self.item_embedding = nn.Embedding(num_items, hidden_dim)
        
        # Initialize embeddings
        nn.init.normal_(self.user_embedding.weight, 0, 0.1)
        nn.init.normal_(self.item_embedding.weight, 0, 0.1)
    
    def forward(self, user_ids, item_ids, **kwargs):
        """Simple forward pass without temporal dynamics"""
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        return user_emb, item_emb
    
    def reset_memory(self):
        """No-op for compatibility"""
        pass


class RandomEmbeddingEncoder(nn.Module):
    """Random embedding encoder to replace LLM"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projection = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, input_ids, attention_mask):
        """Return random embeddings"""
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # Generate random embeddings
        random_emb = torch.randn(batch_size, self.hidden_dim, device=device)
        return self.projection(random_emb)
    
    def tokenize_texts(self, texts: List[str]) -> Dict:
        """Mock tokenization"""
        batch_size = len(texts)
        return {
            'input_ids': torch.zeros(batch_size, 128, dtype=torch.long),
            'attention_mask': torch.ones(batch_size, 128, dtype=torch.long)
        }


class AblationStudy:
    """Manages ablation experiments"""
    
    def __init__(self, 
                 base_config: Dict,
                 data_loaders: Tuple[DataLoader, DataLoader, DataLoader],
                 results_dir: str = "results"):
        """
        Initialize ablation study
        
        Args:
            base_config: Base model configuration
            data_loaders: Train, validation, test data loaders
            results_dir: Directory to save results
        """
        self.base_config = base_config
        self.train_loader, self.val_loader, self.test_loader = data_loaders
        self.results_dir = results_dir
        self.metrics_calc = MetricsCalculator()
        
        # Define ablation variants
        self.ablation_variants = {
            'full_model': {},
            'w/o_tgn': {'disable_tgn': True},
            'w/o_llm': {'disable_llm': True},
            'w/o_graph_attention': {'disable_graph_attention': True},
            'w/o_prompt': {'disable_prompt': True},
            'w/o_tgn_llm': {'disable_tgn': True, 'disable_llm': True},
            'w/o_all_fusion': {
                'disable_tgn': True, 
                'disable_llm': True, 
                'disable_graph_attention': True
            }
        }
        
        self.results = {}
        
        os.makedirs(results_dir, exist_ok=True)
    
    def create_ablation_model(self, ablation_config: Dict) -> AblationDyRecLLM:
        """Create model with specific ablations"""
        
        # Get dataset statistics
        with open(os.path.join(self.base_config['data_dir'], 'dataset_stats.json'), 'r') as f:
            dataset_stats = json.load(f)
        
        model = AblationDyRecLLM(
            ablation_config=ablation_config,
            num_users=dataset_stats['num_users'],
            num_items=dataset_stats['num_items'],
            llm_model_name=self.base_config['llm_model_name'],
            hidden_dim=self.base_config['hidden_dim'],
            num_heads=self.base_config['num_heads'],
            dropout=self.base_config['dropout'],
            freeze_llm=self.base_config['freeze_llm'],
            fusion_strategy=self.base_config['fusion_strategy'],
            use_temporal_attention=self.base_config['use_temporal_attention'],
            use_adaptive_fusion=self.base_config['use_adaptive_fusion']
        )
        
        return model
    
    def quick_evaluate(self, model: AblationDyRecLLM, max_batches: int = 50) -> Dict[str, float]:
        """
        Quick evaluation on a subset of validation data
        
        Args:
            model: Model to evaluate
            max_batches: Maximum number of batches to evaluate
            
        Returns:
            Dictionary of metrics
        """
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        all_predictions = []
        all_targets = []
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(self.val_loader):
                if batch_idx >= max_batches:
                    break
                
                # Move batch to device
                batch_data = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                             for k, v in batch_data.items()}
                
                try:
                    # Forward pass
                    outputs = model(batch_data)
                    predictions = torch.sigmoid(outputs['scores'])
                    
                    # Compute loss
                    loss_dict = model.compute_loss(batch_data)
                    total_loss += loss_dict['total_loss'].item()
                    num_batches += 1
                    
                    # Collect predictions and targets
                    all_predictions.extend(predictions.cpu().numpy())
                    all_targets.extend(batch_data['labels'].cpu().numpy())
                    
                except Exception as e:
                    logger.warning(f"Error in batch {batch_idx}: {e}")
                    continue
        
        if num_batches == 0:
            return {'loss': float('inf'), 'auc': 0.0, 'recall@20': 0.0, 'ndcg@100': 0.0}
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        # Calculate metrics
        metrics = {
            'loss': total_loss / num_batches,
            'auc': self.metrics_calc.auc_score(all_predictions, all_targets)
        }
        
        # Simplified ranking metrics
        if len(all_predictions) > 100:
            # Create simplified user-item matrix for ranking metrics
            num_users = min(20, len(all_predictions) // 10)
            items_per_user = len(all_predictions) // num_users
            
            if items_per_user > 1:
                pred_matrix = all_predictions[:num_users * items_per_user].reshape(num_users, items_per_user)
                target_matrix = all_targets[:num_users * items_per_user].reshape(num_users, items_per_user)
                
                metrics['recall@20'] = self.metrics_calc.recall_at_k(
                    pred_matrix, target_matrix, k=min(20, items_per_user)
                )
                metrics['ndcg@100'] = self.metrics_calc.ndcg_at_k(
                    pred_matrix, target_matrix, k=min(100, items_per_user)
                )
            else:
                metrics['recall@20'] = 0.0
                metrics['ndcg@100'] = 0.0
        else:
            metrics['recall@20'] = 0.0
            metrics['ndcg@100'] = 0.0
        
        return metrics
    
    def run_ablation_study(self, quick_eval: bool = True) -> Dict[str, Dict]:
        """
        Run complete ablation study
        
        Args:
            quick_eval: Whether to use quick evaluation (faster but less accurate)
            
        Returns:
            Dictionary of results for each variant
        """
        logger.info("Starting ablation study...")
        
        for variant_name, ablation_config in self.ablation_variants.items():
            logger.info(f"\nEvaluating variant: {variant_name}")
            logger.info(f"Ablation config: {ablation_config}")
            
            try:
                # Create model with ablations
                model = self.create_ablation_model(ablation_config)
                
                # Evaluate model
                if quick_eval:
                    metrics = self.quick_evaluate(model, max_batches=30)
                else:
                    # Full evaluation (would require training)
                    metrics = self.quick_evaluate(model, max_batches=100)
                
                self.results[variant_name] = {
                    'config': ablation_config,
                    'metrics': metrics
                }
                
                logger.info(f"Results for {variant_name}:")
                logger.info(f"  Loss: {metrics['loss']:.4f}")
                logger.info(f"  AUC: {metrics['auc']:.4f}")
                logger.info(f"  Recall@20: {metrics['recall@20']:.4f}")
                logger.info(f"  NDCG@100: {metrics['ndcg@100']:.4f}")
                
            except Exception as e:
                logger.error(f"Error evaluating {variant_name}: {e}")
                self.results[variant_name] = {
                    'config': ablation_config,
                    'metrics': {'loss': float('inf'), 'auc': 0.0, 'recall@20': 0.0, 'ndcg@100': 0.0},
                    'error': str(e)
                }
        
        # Calculate performance drops
        self.calculate_performance_drops()
        
        # Save results
        self.save_results()
        
        return self.results
    
    def calculate_performance_drops(self):
        """Calculate performance drops relative to full model"""
        if 'full_model' not in self.results:
            logger.warning("Full model results not found, cannot calculate drops")
            return
        
        full_model_metrics = self.results['full_model']['metrics']
        
        for variant_name, variant_results in self.results.items():
            if variant_name == 'full_model':
                continue
            
            variant_metrics = variant_results['metrics']
            drops = {}
            
            for metric_name in ['recall@20', 'ndcg@100', 'auc']:
                if metric_name in full_model_metrics and metric_name in variant_metrics:
                    full_score = full_model_metrics[metric_name]
                    variant_score = variant_metrics[metric_name]
                    
                    if full_score > 0:
                        drop = (full_score - variant_score) / full_score * 100
                        drops[f'{metric_name}_drop_%'] = drop
                    else:
                        drops[f'{metric_name}_drop_%'] = 0.0
            
            variant_results['performance_drops'] = drops
    
    def save_results(self):
        """Save ablation results to files"""
        # Save detailed results as JSON
        results_path = os.path.join(self.results_dir, 'ablation_results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Create summary table
        self.create_summary_table()
        
        logger.info(f"Ablation results saved to {results_path}")
    
    def create_summary_table(self):
        """Create summary table in CSV format"""
        table_data = []
        
        for variant_name, variant_results in self.results.items():
            metrics = variant_results['metrics']
            drops = variant_results.get('performance_drops', {})
            
            row = {
                'Variant': variant_name,
                'Recall@20': f"{metrics.get('recall@20', 0):.4f}",
                'Δ Recall@20': f"{drops.get('recall@20_drop_%', 0):.1f}%",
                'NDCG@100': f"{metrics.get('ndcg@100', 0):.4f}",
                'Δ NDCG@100': f"{drops.get('ndcg@100_drop_%', 0):.1f}%",
                'AUC': f"{metrics.get('auc', 0):.4f}",
                'Δ AUC': f"{drops.get('auc_drop_%', 0):.1f}%"
            }
            table_data.append(row)
        
        # Save as CSV
        df = pd.DataFrame(table_data)
        csv_path = os.path.join(self.results_dir, 'ablation.csv')
        df.to_csv(csv_path, index=False)
        
        # Print table
        logger.info("\nAblation Study Summary:")
        logger.info(df.to_string(index=False))
        
        logger.info(f"Summary table saved to {csv_path}")


def main():
    """Main function for ablation study"""
    parser = argparse.ArgumentParser(description='Run DyRec-LLM Ablation Study')
    parser.add_argument('--config', type=str, default='config.json', help='Config file path')
    parser.add_argument('--data_dir', type=str, default='data/processed', help='Data directory')
    parser.add_argument('--results_dir', type=str, default='results', help='Results directory')
    parser.add_argument('--quick_eval', action='store_true', help='Use quick evaluation')
    
    args = parser.parse_args()
    
    # Load configuration
    config = {}
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    
    # Update config
    config.update({
        'data_dir': args.data_dir,
        'results_dir': args.results_dir
    })
    
    # Load data
    logger.info("Loading data for ablation study...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=config['data_dir'],
        batch_size=64,  # Smaller batch size for ablation
        num_workers=2
    )
    
    # Run ablation study
    ablation_study = AblationStudy(
        base_config=config,
        data_loaders=(train_loader, val_loader, test_loader),
        results_dir=config['results_dir']
    )
    
    results = ablation_study.run_ablation_study(quick_eval=args.quick_eval)
    
    logger.info("Ablation study completed!")
    return results


if __name__ == "__main__":
    main()