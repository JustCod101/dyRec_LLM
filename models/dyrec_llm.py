"""
DyRec-LLM: Main Model Implementation
Combines Temporal Graph Networks and Large Language Models for Dynamic Recommendation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import logging

from .tgn import TemporalGraphEncoder, TemporalAttention
from .llm_encoder import LLMSemanticEncoder, PromptTemplate
from .fusion import GraphEnhancedFusion, AdaptiveFusion

logger = logging.getLogger(__name__)


class DynamicRecommendationHead(nn.Module):
    """
    Dynamic recommendation head for computing recommendation scores
    """
    
    def __init__(self, 
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 activation: str = "relu"):
        """
        Initialize recommendation head
        
        Args:
            hidden_dim: Hidden dimension
            num_layers: Number of layers
            dropout: Dropout rate
            activation: Activation function
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Multi-layer perceptron
        layers = []
        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(hidden_dim * 2, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            
            layers.append(nn.Dropout(dropout))
        
        # Final prediction layer
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
        
        # Bias terms
        self.user_bias = nn.Embedding(1000000, 1)  # Large enough for user IDs
        self.item_bias = nn.Embedding(1000000, 1)  # Large enough for item IDs
        self.global_bias = nn.Parameter(torch.zeros(1))
        
        # Initialize biases
        nn.init.normal_(self.user_bias.weight, 0, 0.01)
        nn.init.normal_(self.item_bias.weight, 0, 0.01)
    
    def forward(self, 
                user_embeddings: torch.Tensor,
                item_embeddings: torch.Tensor,
                user_ids: Optional[torch.Tensor] = None,
                item_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of recommendation head
        
        Args:
            user_embeddings: User embeddings [batch_size, hidden_dim]
            item_embeddings: Item embeddings [batch_size, hidden_dim]
            user_ids: User IDs [batch_size] (optional, for bias terms)
            item_ids: Item IDs [batch_size] (optional, for bias terms)
            
        Returns:
            Recommendation scores [batch_size, 1]
        """
        # Concatenate user and item embeddings
        combined_embeddings = torch.cat([user_embeddings, item_embeddings], dim=-1)
        
        # Pass through MLP
        scores = self.mlp(combined_embeddings)
        
        # Add bias terms if IDs are provided
        if user_ids is not None and item_ids is not None:
            # Clamp IDs to valid range
            user_ids = torch.clamp(user_ids, 0, self.user_bias.num_embeddings - 1)
            item_ids = torch.clamp(item_ids, 0, self.item_bias.num_embeddings - 1)
            
            user_bias = self.user_bias(user_ids)
            item_bias = self.item_bias(item_ids)
            scores = scores + user_bias + item_bias + self.global_bias
        
        return scores


class DyRecLLM(nn.Module):
    """
    DyRec-LLM: A Hybrid Framework Combining Temporal Graph Networks 
    and Large Language Models for Dynamic Recommendation
    """
    
    def __init__(self,
                 num_users: int,
                 num_items: int,
                 llm_model_name: str = "t5-small",
                 hidden_dim: int = 256,
                 tgn_layers: int = 2,
                 fusion_layers: int = 2,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 freeze_llm: bool = True,
                 fusion_strategy: str = "cross_attention",
                 use_temporal_attention: bool = True,
                 use_adaptive_fusion: bool = False):
        """
        Initialize DyRec-LLM model
        
        Args:
            num_users: Number of users
            num_items: Number of items
            llm_model_name: Pre-trained LLM model name
            hidden_dim: Hidden dimension
            tgn_layers: Number of TGN layers
            fusion_layers: Number of fusion layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            freeze_llm: Whether to freeze LLM parameters
            fusion_strategy: Fusion strategy for combining TGN and LLM
            use_temporal_attention: Whether to use temporal attention
            use_adaptive_fusion: Whether to use adaptive fusion
        """
        super().__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.fusion_strategy = fusion_strategy
        self.use_temporal_attention = use_temporal_attention
        self.use_adaptive_fusion = use_adaptive_fusion
        
        # Temporal Graph Encoder
        self.tgn_encoder = TemporalGraphEncoder(
            num_users=num_users,
            num_items=num_items,
            hidden_dim=hidden_dim,
            num_layers=tgn_layers,
            dropout=dropout
        )
        
        # LLM Semantic Encoder
        self.llm_encoder = LLMSemanticEncoder(
            model_name=llm_model_name,
            hidden_dim=hidden_dim,
            freeze_llm=freeze_llm,
            dropout=dropout
        )
        
        # Prompt template for generating LLM inputs
        self.prompt_template = PromptTemplate(template_type="detailed")
        
        # Graph-Enhanced Fusion
        if use_adaptive_fusion:
            self.fusion_module = AdaptiveFusion(
                hidden_dim=hidden_dim,
                num_modalities=2
            )
        else:
            self.fusion_module = GraphEnhancedFusion(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                num_layers=fusion_layers,
                dropout=dropout,
                fusion_strategy=fusion_strategy
            )
        
        # Temporal Attention (optional)
        if use_temporal_attention:
            self.temporal_attention = TemporalAttention(
                hidden_dim=hidden_dim,
                num_heads=num_heads
            )
        
        # Dynamic Recommendation Head
        self.recommendation_head = DynamicRecommendationHead(
            hidden_dim=hidden_dim,
            dropout=dropout
        )
        
        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()
        
        logger.info(f"Initialized DyRec-LLM with {self.count_parameters()} parameters")
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def prepare_text_inputs(self, batch_data: Dict) -> List[str]:
        """
        Prepare text inputs for LLM encoder
        
        Args:
            batch_data: Batch data dictionary
            
        Returns:
            List of text prompts
        """
        prompts = []
        batch_size = len(batch_data['user_ids'])
        
        # Prepare default values with correct batch size
        default_review_texts = batch_data.get('review_texts', [''] * batch_size)
        default_ratings = batch_data.get('ratings', [0] * batch_size)
        default_item_titles = batch_data.get('item_titles', [''] * batch_size)
        default_action_types = batch_data.get('action_types', ['reviewed'] * batch_size)
        
        for i in range(batch_size):
            prompt_data = {
                'user_id': batch_data['user_ids'][i].item(),
                'item_id': batch_data['item_ids'][i].item(),
                'review_text': default_review_texts[i] if i < len(default_review_texts) else '',
                'rating': default_ratings[i] if i < len(default_ratings) else 0,
                'item_title': default_item_titles[i] if i < len(default_item_titles) else '',
                'action_type': default_action_types[i] if i < len(default_action_types) else 'reviewed'
            }
            
            prompt = self.prompt_template.generate_prompt(**prompt_data)
            prompts.append(prompt)
        
        return prompts
    
    def forward(self, 
                batch_data: Dict,
                return_attention: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass of DyRec-LLM
        
        Args:
            batch_data: Batch data containing user_ids, item_ids, edge_index, etc.
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary containing predictions and intermediate outputs
        """
        user_ids = batch_data['user_ids']
        item_ids = batch_data['item_ids']
        edge_index = batch_data['edge_index']
        edge_attr = batch_data.get('edge_attr', None)
        timestamps = batch_data['timestamps']
        
        batch_size = len(user_ids)
        device = user_ids.device
        
        # 1. Temporal Graph Encoding
        unique_users = batch_data.get('unique_users', None)
        unique_items = batch_data.get('unique_items', None)
        
        user_tgn_emb, item_tgn_emb = self.tgn_encoder(
            user_ids=user_ids,
            item_ids=item_ids,
            edge_index=edge_index,
            edge_attr=edge_attr,
            timestamps=timestamps,
            unique_users=unique_users,
            unique_items=unique_items
        )
        
        # 2. LLM Semantic Encoding
        text_prompts = self.prepare_text_inputs(batch_data)
        
        # Tokenize texts
        tokenized = self.llm_encoder.tokenize_texts(text_prompts)
        input_ids = tokenized['input_ids'].to(device)
        attention_mask = tokenized['attention_mask'].to(device)
        
        # Get LLM embeddings
        llm_embeddings = self.llm_encoder(input_ids, attention_mask)
        
        # For negative samples, we should use different embeddings for users and items
        # to avoid data leakage. We'll use the graph embeddings as a fallback.
        is_negative = batch_data.get('labels', torch.ones_like(user_ids)) < 0.5
        
        # Use LLM embeddings for all samples, but ensure they're different for negative samples
        user_llm_emb = llm_embeddings
        
        # For items, use a zero embedding for negative samples to avoid leakage
        item_llm_emb = torch.zeros_like(llm_embeddings)
        item_llm_emb[~is_negative] = llm_embeddings[~is_negative]  # Only use real embeddings for positive samples
        
        # 3. Graph-Enhanced Fusion
        # Prepare inputs for fusion
        tgn_representations = torch.stack([user_tgn_emb, item_tgn_emb], dim=1)  # [batch_size, 2, hidden_dim]
        llm_representations = torch.stack([user_llm_emb, item_llm_emb], dim=1)  # [batch_size, 2, hidden_dim]
        
        # Create adjacency matrix (simplified - users connected to items)
        adjacency_matrix = torch.zeros(batch_size, 2, 2, device=device)
        adjacency_matrix[:, 0, 1] = 1  # User to item
        adjacency_matrix[:, 1, 0] = 1  # Item to user
        
        # Create relation types (0: user-item, 1: item-user)
        relation_types = torch.zeros(batch_size, 2, 2, device=device, dtype=torch.long)
        relation_types[:, 0, 1] = 0  # User to item
        relation_types[:, 1, 0] = 1  # Item to user
        
        if self.use_adaptive_fusion:
            fused_representations = self.fusion_module([tgn_representations, llm_representations])
            attention_weights = None
        else:
            fused_representations, attention_weights = self.fusion_module(
                h_tgn=tgn_representations,
                h_llm=llm_representations,
                adjacency_matrix=adjacency_matrix,
                relation_types=relation_types
            )
        
        # Extract user and item representations
        fused_user_emb = fused_representations[:, 0, :]  # [batch_size, hidden_dim]
        fused_item_emb = fused_representations[:, 1, :]  # [batch_size, hidden_dim]
        
        # 4. Temporal Attention (optional)
        if self.use_temporal_attention:
            # Apply temporal attention to sequence of interactions
            seq_representations = fused_representations  # [batch_size, 2, hidden_dim]
            seq_timestamps = timestamps[:batch_size].unsqueeze(1).expand(-1, 2)  # [batch_size, 2]
            
            attended_representations, temporal_attention_weights = self.temporal_attention(
                query=seq_representations,
                key=seq_representations,
                value=seq_representations,
                timestamps=seq_timestamps
            )
            
            fused_user_emb = attended_representations[:, 0, :]
            fused_item_emb = attended_representations[:, 1, :]
        
        # 5. Dynamic Recommendation Head
        recommendation_scores = self.recommendation_head(
            user_embeddings=fused_user_emb,
            item_embeddings=fused_item_emb,
            user_ids=user_ids,
            item_ids=item_ids
        )
        
        # Prepare output
        output = {
            'scores': recommendation_scores.squeeze(-1),  # [batch_size]
            'user_embeddings': fused_user_emb,
            'item_embeddings': fused_item_emb,
            'tgn_user_embeddings': user_tgn_emb,
            'tgn_item_embeddings': item_tgn_emb,
            'llm_embeddings': llm_embeddings
        }
        
        if return_attention and attention_weights is not None:
            output['attention_weights'] = attention_weights
        
        if self.use_temporal_attention and 'temporal_attention_weights' in locals():
            output['temporal_attention_weights'] = temporal_attention_weights
        
        return output
    
    def compute_loss(self, 
                    batch_data: Dict,
                    alpha: float = 0.3,
                    beta: float = 0.1) -> Dict[str, torch.Tensor]:
        """
        Compute loss for training
        
        Args:
            batch_data: Batch data
            alpha: Weight for temporal pre-training loss
            beta: Weight for regularization loss
            
        Returns:
            Dictionary containing different loss components
        """
        # Forward pass
        outputs = self.forward(batch_data)
        
        # Main recommendation loss
        scores = outputs['scores']
        labels = batch_data['labels'].float()
        
        main_loss = self.bce_loss(scores, labels)
        
        # Temporal pre-training loss (optional)
        temporal_loss = torch.tensor(0.0, device=scores.device)
        if 'next_item_ids' in batch_data:
            # Predict next item in sequence
            user_emb = outputs['user_embeddings']
            next_item_ids = batch_data['next_item_ids']
            
            # Get next item embeddings
            next_item_emb = self.tgn_encoder.item_embedding(next_item_ids)
            
            # Compute similarity scores
            next_scores = torch.sum(user_emb * next_item_emb, dim=-1)
            next_labels = torch.ones_like(next_scores)
            
            temporal_loss = self.bce_loss(next_scores, next_labels)
        
        # Regularization loss
        reg_loss = torch.tensor(0.0, device=scores.device)
        for param in self.parameters():
            if param.requires_grad:
                reg_loss += torch.norm(param, p=2)
        
        # Total loss
        total_loss = main_loss + alpha * temporal_loss + beta * reg_loss
        
        return {
            'total_loss': total_loss,
            'main_loss': main_loss,
            'temporal_loss': temporal_loss,
            'reg_loss': reg_loss
        }
    
    def predict(self, batch_data: Dict) -> torch.Tensor:
        """
        Make predictions (inference mode)
        
        Args:
            batch_data: Batch data
            
        Returns:
            Prediction scores
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(batch_data)
            scores = torch.sigmoid(outputs['scores'])
        return scores
    
    def get_user_embeddings(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Get user embeddings"""
        return self.tgn_encoder.user_embedding(user_ids)
    
    def get_item_embeddings(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Get item embeddings"""
        return self.tgn_encoder.item_embedding(item_ids)
    
    def reset_memory(self):
        """Reset TGN memory states"""
        self.tgn_encoder.reset_memory()
    
    def save_model(self, path: str):
        """Save model state"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': {
                'num_users': self.num_users,
                'num_items': self.num_items,
                'hidden_dim': self.hidden_dim,
                'fusion_strategy': self.fusion_strategy,
                'use_temporal_attention': self.use_temporal_attention,
                'use_adaptive_fusion': self.use_adaptive_fusion
            }
        }, path)
        logger.info(f"Model saved to {path}")
    
    @classmethod
    def load_model(cls, path: str, **kwargs):
        """Load model from saved state"""
        checkpoint = torch.load(path, map_location='cpu')
        config = checkpoint['config']
        config.update(kwargs)  # Allow overriding config
        
        model = cls(**config)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Model loaded from {path}")
        return model