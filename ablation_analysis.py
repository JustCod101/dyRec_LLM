"""
Simplified Ablation Analysis for DyRec-LLM
Analyzes model architecture components and their contributions
"""

import os
import json
import logging
from typing import Dict, List
import torch
import torch.nn as nn

from models import DyRecLLM
from models.tgn import TemporalGraphEncoder
from models.llm_encoder import LLMSemanticEncoder
from models.fusion import GraphEnhancedFusion

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ArchitectureAnalyzer:
    """Analyzes DyRec-LLM architecture components"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.results = {}
        
        # Load dataset statistics
        with open(os.path.join(config['data_dir'], 'dataset_stats.json'), 'r') as f:
            self.dataset_stats = json.load(f)
    
    def analyze_component_parameters(self) -> Dict:
        """Analyze parameter counts for each component"""
        logger.info("Analyzing component parameters...")
        
        # Create full model
        model = DyRecLLM(
            num_users=self.dataset_stats['num_users'],
            num_items=self.dataset_stats['num_items'],
            llm_model_name=self.config['llm_model_name'],
            hidden_dim=self.config['hidden_dim'],
            num_heads=self.config['num_heads'],
            dropout=self.config['dropout'],
            freeze_llm=self.config['freeze_llm'],
            fusion_strategy=self.config['fusion_strategy']
        )
        
        # Count parameters for each component
        component_params = {}
        
        # TGN Encoder parameters
        tgn_params = sum(p.numel() for p in model.tgn_encoder.parameters())
        component_params['tgn_encoder'] = tgn_params
        
        # LLM Encoder parameters
        llm_params = sum(p.numel() for p in model.llm_encoder.parameters())
        component_params['llm_encoder'] = llm_params
        
        # Fusion Module parameters
        fusion_params = sum(p.numel() for p in model.fusion_module.parameters())
        component_params['fusion_module'] = fusion_params
        
        # Recommendation Head parameters
        head_params = sum(p.numel() for p in model.recommendation_head.parameters())
        component_params['recommendation_head'] = head_params
        
        # Total parameters
        total_params = sum(component_params.values())
        component_params['total'] = total_params
        
        # Calculate percentages
        component_percentages = {}
        for component, params in component_params.items():
            if component != 'total':
                component_percentages[f'{component}_percentage'] = (params / total_params) * 100
        
        return {
            'parameter_counts': component_params,
            'parameter_percentages': component_percentages
        }
    
    def analyze_architectural_variants(self) -> Dict:
        """Analyze different architectural configurations"""
        logger.info("Analyzing architectural variants...")
        
        variants = {
            'full_model': {
                'description': 'Complete DyRec-LLM with all components',
                'components': ['TGN', 'LLM', 'Graph Attention', 'Fusion', 'Recommendation Head']
            },
            'w/o_tgn': {
                'description': 'Model without Temporal Graph Network',
                'components': ['LLM', 'Graph Attention', 'Fusion', 'Recommendation Head'],
                'impact': 'Loses temporal dynamics and user-item interaction history'
            },
            'w/o_llm': {
                'description': 'Model without LLM Semantic Encoder',
                'components': ['TGN', 'Graph Attention', 'Fusion', 'Recommendation Head'],
                'impact': 'Loses semantic understanding and text-based features'
            },
            'w/o_graph_attention': {
                'description': 'Model without Graph-Enhanced Attention',
                'components': ['TGN', 'LLM', 'Fusion', 'Recommendation Head'],
                'impact': 'Loses graph structure bias in attention mechanism'
            },
            'w/o_fusion': {
                'description': 'Model without advanced fusion strategies',
                'components': ['TGN', 'LLM', 'Recommendation Head'],
                'impact': 'Simple concatenation instead of sophisticated fusion'
            },
            'tgn_only': {
                'description': 'Only Temporal Graph Network',
                'components': ['TGN', 'Recommendation Head'],
                'impact': 'Traditional temporal graph-based recommendation'
            },
            'llm_only': {
                'description': 'Only LLM Semantic Encoder',
                'components': ['LLM', 'Recommendation Head'],
                'impact': 'Pure content-based recommendation'
            }
        }
        
        return variants
    
    def analyze_fusion_strategies(self) -> Dict:
        """Analyze different fusion strategies"""
        logger.info("Analyzing fusion strategies...")
        
        strategies = {
            'cross_attention': {
                'description': 'Cross-attention between TGN and LLM embeddings',
                'complexity': 'High',
                'benefits': 'Rich interaction between modalities',
                'computational_cost': 'O(d²) where d is hidden dimension'
            },
            'self_attention': {
                'description': 'Self-attention over concatenated embeddings',
                'complexity': 'Medium',
                'benefits': 'Global context modeling',
                'computational_cost': 'O(d²)'
            },
            'concat': {
                'description': 'Simple concatenation with projection',
                'complexity': 'Low',
                'benefits': 'Preserves all information',
                'computational_cost': 'O(d)'
            },
            'gate': {
                'description': 'Gated fusion with learned weights',
                'complexity': 'Medium',
                'benefits': 'Adaptive modality weighting',
                'computational_cost': 'O(d)'
            },
            'adaptive': {
                'description': 'Adaptive fusion with dynamic weights',
                'complexity': 'High',
                'benefits': 'Context-dependent fusion',
                'computational_cost': 'O(d²)'
            }
        }
        
        return strategies
    
    def analyze_temporal_components(self) -> Dict:
        """Analyze temporal modeling components"""
        logger.info("Analyzing temporal components...")
        
        temporal_analysis = {
            'time_encoder': {
                'function': 'Encodes temporal information using sinusoidal embeddings',
                'importance': 'Critical for capturing temporal patterns',
                'parameters': 'Learnable frequency and phase parameters'
            },
            'memory_module': {
                'function': 'Maintains user/item state across time',
                'importance': 'Essential for dynamic recommendations',
                'update_mechanism': 'GRU-based state updates'
            },
            'temporal_attention': {
                'function': 'Attends to relevant historical interactions',
                'importance': 'Focuses on important past events',
                'complexity': 'Scales with sequence length'
            },
            'edge_aggregation': {
                'function': 'Aggregates temporal edge information',
                'importance': 'Combines multi-hop temporal signals',
                'strategy': 'Attention-weighted aggregation'
            }
        }
        
        return temporal_analysis
    
    def generate_complexity_analysis(self) -> Dict:
        """Generate computational complexity analysis"""
        logger.info("Generating complexity analysis...")
        
        n_users = self.dataset_stats['num_users']
        n_items = self.dataset_stats['num_items']
        d = self.config['hidden_dim']
        seq_len = 128  # Max sequence length
        
        complexity = {
            'tgn_encoder': {
                'time_complexity': f'O({n_users + n_items} * d + E * d)',
                'space_complexity': f'O({n_users + n_items} * d)',
                'description': 'Linear in number of nodes and edges'
            },
            'llm_encoder': {
                'time_complexity': f'O(seq_len² * d)',
                'space_complexity': f'O(seq_len * d)',
                'description': 'Quadratic in sequence length (transformer)'
            },
            'fusion_module': {
                'time_complexity': f'O(batch_size * d²)',
                'space_complexity': f'O(d²)',
                'description': 'Depends on fusion strategy'
            },
            'overall': {
                'time_complexity': f'O(max(E*d, seq_len²*d, batch_size*d²))',
                'space_complexity': f'O({n_users + n_items}*d + seq_len*d)',
                'bottleneck': 'LLM encoder for long sequences'
            }
        }
        
        return complexity
    
    def run_analysis(self) -> Dict:
        """Run complete architectural analysis"""
        logger.info("Starting architectural analysis...")
        
        analysis_results = {
            'dataset_info': self.dataset_stats,
            'model_config': self.config,
            'parameter_analysis': self.analyze_component_parameters(),
            'architectural_variants': self.analyze_architectural_variants(),
            'fusion_strategies': self.analyze_fusion_strategies(),
            'temporal_components': self.analyze_temporal_components(),
            'complexity_analysis': self.generate_complexity_analysis()
        }
        
        return analysis_results
    
    def save_analysis(self, results: Dict, output_path: str = "results/architecture_analysis.json"):
        """Save analysis results"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Architecture analysis saved to {output_path}")
        
        # Create summary report
        self.create_summary_report(results)
    
    def create_summary_report(self, results: Dict):
        """Create human-readable summary report"""
        report_path = "results/architecture_summary.md"
        
        with open(report_path, 'w') as f:
            f.write("# DyRec-LLM Architecture Analysis Report\n\n")
            
            # Dataset Information
            f.write("## Dataset Information\n")
            f.write(f"- **Dataset**: {results['dataset_info']['dataset_name']}\n")
            f.write(f"- **Users**: {results['dataset_info']['num_users']:,}\n")
            f.write(f"- **Items**: {results['dataset_info']['num_items']:,}\n")
            f.write(f"- **Interactions**: {results['dataset_info']['total_interactions']:,}\n\n")
            
            # Parameter Analysis
            f.write("## Parameter Analysis\n")
            params = results['parameter_analysis']['parameter_counts']
            percentages = results['parameter_analysis']['parameter_percentages']
            
            f.write(f"- **Total Parameters**: {params['total']:,}\n")
            f.write(f"- **TGN Encoder**: {params['tgn_encoder']:,} ({percentages['tgn_encoder_percentage']:.1f}%)\n")
            f.write(f"- **LLM Encoder**: {params['llm_encoder']:,} ({percentages['llm_encoder_percentage']:.1f}%)\n")
            f.write(f"- **Fusion Module**: {params['fusion_module']:,} ({percentages['fusion_module_percentage']:.1f}%)\n")
            f.write(f"- **Recommendation Head**: {params['recommendation_head']:,} ({percentages['recommendation_head_percentage']:.1f}%)\n\n")
            
            # Architectural Variants
            f.write("## Architectural Variants\n")
            for variant, info in results['architectural_variants'].items():
                f.write(f"### {variant.replace('_', ' ').title()}\n")
                f.write(f"- **Description**: {info['description']}\n")
                f.write(f"- **Components**: {', '.join(info['components'])}\n")
                if 'impact' in info:
                    f.write(f"- **Impact**: {info['impact']}\n")
                f.write("\n")
            
            # Complexity Analysis
            f.write("## Complexity Analysis\n")
            complexity = results['complexity_analysis']
            for component, analysis in complexity.items():
                f.write(f"### {component.replace('_', ' ').title()}\n")
                f.write(f"- **Time Complexity**: {analysis['time_complexity']}\n")
                f.write(f"- **Space Complexity**: {analysis['space_complexity']}\n")
                if 'description' in analysis:
                    f.write(f"- **Description**: {analysis['description']}\n")
                if 'bottleneck' in analysis:
                    f.write(f"- **Bottleneck**: {analysis['bottleneck']}\n")
                f.write("\n")
        
        logger.info(f"Summary report saved to {report_path}")


def main():
    """Main function for architecture analysis"""
    # Load configuration
    config_path = "config.json"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        # Default configuration
        config = {
            'data_dir': 'data/processed',
            'llm_model_name': 't5-small',
            'hidden_dim': 256,
            'num_heads': 8,
            'dropout': 0.1,
            'freeze_llm': True,
            'fusion_strategy': 'cross_attention'
        }
    
    # Run analysis
    analyzer = ArchitectureAnalyzer(config)
    results = analyzer.run_analysis()
    analyzer.save_analysis(results)
    
    logger.info("Architecture analysis completed!")
    return results


if __name__ == "__main__":
    main()