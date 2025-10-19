"""
Hyperparameter Sensitivity Analysis for DyRec-LLM
Analyzes the impact of different hyperparameters on model performance
"""

import os
import json
import logging
import itertools
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HyperparameterAnalyzer:
    """Analyzes hyperparameter sensitivity for DyRec-LLM"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.results = {}
        
        # Define hyperparameter search spaces
        self.search_spaces = {
            'embedding_dim': [64, 128, 256, 512],
            'hidden_dim': [128, 256, 512, 1024],
            'num_heads': [4, 8, 16],
            'dropout': [0.0, 0.1, 0.2, 0.3],
            'learning_rate': [1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
            'time_decay': [0.1, 0.5, 1.0, 2.0],
            'alpha': [0.1, 0.3, 0.5, 0.7, 0.9],
            'batch_size': [32, 64, 128, 256],
            'num_layers': [1, 2, 3, 4]
        }
        
        # Define baseline configuration
        self.baseline = {
            'embedding_dim': 256,
            'hidden_dim': 256,
            'num_heads': 8,
            'dropout': 0.1,
            'learning_rate': 1e-4,
            'time_decay': 1.0,
            'alpha': 0.5,
            'batch_size': 128,
            'num_layers': 2
        }
    
    def analyze_parameter_impact(self) -> Dict:
        """Analyze theoretical impact of each parameter"""
        logger.info("Analyzing parameter impact...")
        
        impact_analysis = {
            'embedding_dim': {
                'component': 'All embedding layers',
                'impact': 'Model capacity and representation power',
                'trade_off': 'Higher dims = more capacity but more parameters',
                'computational_effect': 'Linear increase in memory and computation',
                'recommended_range': [128, 512],
                'sensitivity': 'High - affects all components'
            },
            'hidden_dim': {
                'component': 'Transformer layers, fusion modules',
                'impact': 'Model expressiveness and learning capacity',
                'trade_off': 'Larger dims = better representation but overfitting risk',
                'computational_effect': 'Quadratic increase in attention computation',
                'recommended_range': [256, 1024],
                'sensitivity': 'High - core model dimension'
            },
            'num_heads': {
                'component': 'Multi-head attention mechanisms',
                'impact': 'Attention diversity and parallel processing',
                'trade_off': 'More heads = diverse attention but diminishing returns',
                'computational_effect': 'Linear increase in attention computation',
                'recommended_range': [4, 16],
                'sensitivity': 'Medium - affects attention quality'
            },
            'dropout': {
                'component': 'All layers for regularization',
                'impact': 'Overfitting prevention and generalization',
                'trade_off': 'Higher dropout = less overfitting but underfitting risk',
                'computational_effect': 'Minimal computational impact',
                'recommended_range': [0.0, 0.3],
                'sensitivity': 'Medium - regularization parameter'
            },
            'learning_rate': {
                'component': 'Optimizer',
                'impact': 'Training speed and convergence quality',
                'trade_off': 'Higher LR = faster training but instability risk',
                'computational_effect': 'No direct computational impact',
                'recommended_range': [1e-5, 1e-3],
                'sensitivity': 'Very High - critical for training'
            },
            'time_decay': {
                'component': 'Temporal Graph Network',
                'impact': 'Temporal information decay rate',
                'trade_off': 'Higher decay = focus on recent vs. long-term patterns',
                'computational_effect': 'Minimal computational impact',
                'recommended_range': [0.1, 2.0],
                'sensitivity': 'High - affects temporal modeling'
            },
            'alpha': {
                'component': 'Fusion module weighting',
                'impact': 'Balance between TGN and LLM contributions',
                'trade_off': 'Controls modality importance',
                'computational_effect': 'No computational impact',
                'recommended_range': [0.1, 0.9],
                'sensitivity': 'High - affects fusion quality'
            },
            'batch_size': {
                'component': 'Training process',
                'impact': 'Training stability and gradient quality',
                'trade_off': 'Larger batches = stable gradients but memory usage',
                'computational_effect': 'Linear increase in memory usage',
                'recommended_range': [32, 256],
                'sensitivity': 'Medium - affects training dynamics'
            },
            'num_layers': {
                'component': 'Model depth',
                'impact': 'Model complexity and representation depth',
                'trade_off': 'More layers = higher capacity but training difficulty',
                'computational_effect': 'Linear increase in computation and memory',
                'recommended_range': [1, 4],
                'sensitivity': 'High - affects model capacity'
            }
        }
        
        return impact_analysis
    
    def generate_grid_search_configs(self, focused_params: List[str] = None) -> List[Dict]:
        """Generate configurations for grid search"""
        logger.info("Generating grid search configurations...")
        
        if focused_params is None:
            # Focus on most important parameters
            focused_params = ['embedding_dim', 'learning_rate', 'time_decay', 'alpha']
        
        # Create focused search space
        focused_space = {param: self.search_spaces[param] for param in focused_params}
        
        # Generate all combinations
        param_names = list(focused_space.keys())
        param_values = list(focused_space.values())
        
        configs = []
        for combination in itertools.product(*param_values):
            config = self.baseline.copy()
            for param, value in zip(param_names, combination):
                config[param] = value
            configs.append(config)
        
        logger.info(f"Generated {len(configs)} configurations for grid search")
        return configs
    
    def analyze_parameter_interactions(self) -> Dict:
        """Analyze interactions between parameters"""
        logger.info("Analyzing parameter interactions...")
        
        interactions = {
            'embedding_dim_hidden_dim': {
                'description': 'Embedding and hidden dimensions should be compatible',
                'recommendation': 'Keep embedding_dim <= hidden_dim for efficiency',
                'impact': 'Mismatched dims can cause bottlenecks'
            },
            'num_heads_hidden_dim': {
                'description': 'Hidden dim should be divisible by num_heads',
                'recommendation': 'hidden_dim % num_heads == 0',
                'impact': 'Ensures even attention head dimensions'
            },
            'dropout_learning_rate': {
                'description': 'Higher dropout may require higher learning rates',
                'recommendation': 'Increase LR slightly with higher dropout',
                'impact': 'Affects training dynamics and convergence'
            },
            'batch_size_learning_rate': {
                'description': 'Larger batches may benefit from higher learning rates',
                'recommendation': 'Scale LR with sqrt(batch_size)',
                'impact': 'Affects gradient quality and training speed'
            },
            'time_decay_alpha': {
                'description': 'Temporal decay and fusion weight interact',
                'recommendation': 'Balance temporal vs. semantic importance',
                'impact': 'Controls overall model behavior'
            },
            'num_layers_dropout': {
                'description': 'Deeper models may need more regularization',
                'recommendation': 'Increase dropout with more layers',
                'impact': 'Prevents overfitting in deep models'
            }
        }
        
        return interactions
    
    def estimate_computational_costs(self) -> Dict:
        """Estimate computational costs for different configurations"""
        logger.info("Estimating computational costs...")
        
        # Load dataset stats
        with open(os.path.join(self.config['data_dir'], 'dataset_stats.json'), 'r') as f:
            dataset_stats = json.load(f)
        
        n_users = dataset_stats['num_users']
        n_items = dataset_stats['num_items']
        n_interactions = dataset_stats['total_interactions']
        
        cost_estimates = {}
        
        for param, values in self.search_spaces.items():
            param_costs = {}
            
            for value in values:
                config = self.baseline.copy()
                config[param] = value
                
                # Estimate parameters
                if param == 'embedding_dim':
                    # User + item embeddings
                    embedding_params = (n_users + n_items) * value
                    # TGN parameters scale with embedding dim
                    tgn_params = embedding_params * 4  # Approximate
                    total_params = embedding_params + tgn_params
                elif param == 'hidden_dim':
                    # Transformer and fusion parameters
                    transformer_params = value * value * 12  # Approximate for transformer
                    fusion_params = value * value * 2  # Fusion layers
                    total_params = transformer_params + fusion_params
                elif param == 'num_heads':
                    # Attention parameters
                    hidden_dim = config['hidden_dim']
                    attention_params = hidden_dim * hidden_dim * value
                    total_params = attention_params
                elif param == 'num_layers':
                    # Layer parameters
                    hidden_dim = config['hidden_dim']
                    layer_params = hidden_dim * hidden_dim * 4  # Approximate per layer
                    total_params = layer_params * value
                else:
                    total_params = 0  # No direct parameter impact
                
                # Estimate memory usage (MB)
                memory_mb = total_params * 4 / (1024 * 1024)  # 4 bytes per float32
                
                # Estimate training time (relative)
                if param == 'batch_size':
                    time_factor = config['batch_size'] / self.baseline['batch_size']
                elif param == 'hidden_dim':
                    time_factor = (value / self.baseline['hidden_dim']) ** 2
                elif param == 'num_layers':
                    time_factor = value / self.baseline['num_layers']
                else:
                    time_factor = 1.0
                
                param_costs[value] = {
                    'parameters': total_params,
                    'memory_mb': memory_mb,
                    'time_factor': time_factor
                }
            
            cost_estimates[param] = param_costs
        
        return cost_estimates
    
    def generate_recommendations(self) -> Dict:
        """Generate hyperparameter recommendations"""
        logger.info("Generating hyperparameter recommendations...")
        
        recommendations = {
            'quick_start': {
                'description': 'Fast training for initial experiments',
                'config': {
                    'embedding_dim': 128,
                    'hidden_dim': 256,
                    'num_heads': 4,
                    'dropout': 0.1,
                    'learning_rate': 5e-4,
                    'batch_size': 64,
                    'num_layers': 2
                },
                'expected_time': '30-60 minutes',
                'memory_usage': 'Low'
            },
            'balanced': {
                'description': 'Good balance of performance and efficiency',
                'config': {
                    'embedding_dim': 256,
                    'hidden_dim': 512,
                    'num_heads': 8,
                    'dropout': 0.1,
                    'learning_rate': 1e-4,
                    'batch_size': 128,
                    'num_layers': 2
                },
                'expected_time': '1-2 hours',
                'memory_usage': 'Medium'
            },
            'high_performance': {
                'description': 'Maximum performance for final models',
                'config': {
                    'embedding_dim': 512,
                    'hidden_dim': 1024,
                    'num_heads': 16,
                    'dropout': 0.1,
                    'learning_rate': 5e-5,
                    'batch_size': 256,
                    'num_layers': 3
                },
                'expected_time': '3-6 hours',
                'memory_usage': 'High'
            },
            'temporal_focused': {
                'description': 'Optimized for temporal dynamics',
                'config': {
                    'embedding_dim': 256,
                    'hidden_dim': 512,
                    'time_decay': 0.5,
                    'alpha': 0.7,  # Favor TGN
                    'learning_rate': 1e-4
                },
                'focus': 'Temporal patterns and dynamics'
            },
            'semantic_focused': {
                'description': 'Optimized for semantic understanding',
                'config': {
                    'embedding_dim': 512,
                    'hidden_dim': 1024,
                    'alpha': 0.3,  # Favor LLM
                    'dropout': 0.2,
                    'learning_rate': 5e-5
                },
                'focus': 'Content and semantic features'
            }
        }
        
        return recommendations
    
    def run_analysis(self) -> Dict:
        """Run complete hyperparameter analysis"""
        logger.info("Starting hyperparameter analysis...")
        
        analysis_results = {
            'search_spaces': self.search_spaces,
            'baseline_config': self.baseline,
            'parameter_impact': self.analyze_parameter_impact(),
            'parameter_interactions': self.analyze_parameter_interactions(),
            'computational_costs': self.estimate_computational_costs(),
            'grid_search_configs': self.generate_grid_search_configs(),
            'recommendations': self.generate_recommendations()
        }
        
        return analysis_results
    
    def save_analysis(self, results: Dict, output_path: str = "results/hyperparameter_analysis.json"):
        """Save analysis results"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Hyperparameter analysis saved to {output_path}")
        
        # Create summary report
        self.create_summary_report(results)
    
    def create_summary_report(self, results: Dict):
        """Create human-readable summary report"""
        report_path = "results/hyperparameter_summary.md"
        
        with open(report_path, 'w') as f:
            f.write("# DyRec-LLM Hyperparameter Analysis Report\n\n")
            
            # Parameter Impact Analysis
            f.write("## Parameter Impact Analysis\n\n")
            for param, analysis in results['parameter_impact'].items():
                f.write(f"### {param.replace('_', ' ').title()}\n")
                f.write(f"- **Component**: {analysis['component']}\n")
                f.write(f"- **Impact**: {analysis['impact']}\n")
                f.write(f"- **Trade-off**: {analysis['trade_off']}\n")
                f.write(f"- **Computational Effect**: {analysis['computational_effect']}\n")
                f.write(f"- **Recommended Range**: {analysis['recommended_range']}\n")
                f.write(f"- **Sensitivity**: {analysis['sensitivity']}\n\n")
            
            # Recommendations
            f.write("## Configuration Recommendations\n\n")
            for config_name, config_info in results['recommendations'].items():
                f.write(f"### {config_name.replace('_', ' ').title()}\n")
                f.write(f"- **Description**: {config_info['description']}\n")
                f.write("- **Configuration**:\n")
                for param, value in config_info['config'].items():
                    f.write(f"  - {param}: {value}\n")
                if 'expected_time' in config_info:
                    f.write(f"- **Expected Time**: {config_info['expected_time']}\n")
                if 'memory_usage' in config_info:
                    f.write(f"- **Memory Usage**: {config_info['memory_usage']}\n")
                if 'focus' in config_info:
                    f.write(f"- **Focus**: {config_info['focus']}\n")
                f.write("\n")
            
            # Parameter Interactions
            f.write("## Parameter Interactions\n\n")
            for interaction, info in results['parameter_interactions'].items():
                f.write(f"### {interaction.replace('_', ' ').title()}\n")
                f.write(f"- **Description**: {info['description']}\n")
                f.write(f"- **Recommendation**: {info['recommendation']}\n")
                f.write(f"- **Impact**: {info['impact']}\n\n")
        
        logger.info(f"Summary report saved to {report_path}")


def main():
    """Main function for hyperparameter analysis"""
    # Load configuration
    config_path = "config.json"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        # Default configuration
        config = {
            'data_dir': 'data/processed'
        }
    
    # Run analysis
    analyzer = HyperparameterAnalyzer(config)
    results = analyzer.run_analysis()
    analyzer.save_analysis(results)
    
    logger.info("Hyperparameter analysis completed!")
    return results


if __name__ == "__main__":
    main()