"""
Graph-Enhanced Attention Fusion Module for DyRec-LLM
Combines temporal graph representations with LLM semantic representations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class RelationalBias(nn.Module):
    """
    Relational bias module for incorporating graph structure into attention
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 num_relation_types: int = 4,
                 max_path_length: int = 3):
        """
        Initialize relational bias module
        
        Args:
            hidden_dim: Hidden dimension
            num_relation_types: Number of relation types (user-item, item-user, etc.)
            max_path_length: Maximum path length to consider
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_relation_types = num_relation_types
        self.max_path_length = max_path_length
        
        # Relation type embeddings
        self.relation_embeddings = nn.Embedding(num_relation_types, hidden_dim)
        
        # Path length embeddings
        self.path_length_embeddings = nn.Embedding(max_path_length + 1, hidden_dim)
        
        # Bias projection
        self.bias_projection = nn.Linear(hidden_dim, 1)
        
        # Initialize embeddings
        nn.init.xavier_uniform_(self.relation_embeddings.weight)
        nn.init.xavier_uniform_(self.path_length_embeddings.weight)
    
    def compute_connectivity_bias(self, 
                                 adjacency_matrix: torch.Tensor,
                                 relation_types: torch.Tensor) -> torch.Tensor:
        """
        Compute connectivity bias based on graph structure
        
        Args:
            adjacency_matrix: Adjacency matrix [batch_size, num_nodes, num_nodes]
            relation_types: Relation type matrix [batch_size, num_nodes, num_nodes]
            
        Returns:
            Connectivity bias [batch_size, num_nodes, num_nodes]
        """
        batch_size, num_nodes, _ = adjacency_matrix.shape
        
        # Get relation embeddings
        relation_emb = self.relation_embeddings(relation_types)  # [batch_size, num_nodes, num_nodes, hidden_dim]
        
        # Compute bias scores
        bias_scores = self.bias_projection(relation_emb).squeeze(-1)  # [batch_size, num_nodes, num_nodes]
        
        # Mask non-connected nodes
        bias_scores = bias_scores * adjacency_matrix
        
        return bias_scores
    
    def compute_path_bias(self, 
                         path_matrix: torch.Tensor,
                         path_lengths: torch.Tensor) -> torch.Tensor:
        """
        Compute path bias based on shortest paths
        
        Args:
            path_matrix: Path existence matrix [batch_size, num_nodes, num_nodes]
            path_lengths: Path length matrix [batch_size, num_nodes, num_nodes]
            
        Returns:
            Path bias [batch_size, num_nodes, num_nodes]
        """
        # Clamp path lengths to max_path_length
        clamped_lengths = torch.clamp(path_lengths, 0, self.max_path_length)
        
        # Get path length embeddings
        path_emb = self.path_length_embeddings(clamped_lengths.long())
        
        # Compute bias scores
        bias_scores = self.bias_projection(path_emb).squeeze(-1)
        
        # Mask non-existing paths
        bias_scores = bias_scores * path_matrix
        
        return bias_scores
    
    def forward(self, 
                adjacency_matrix: torch.Tensor,
                relation_types: torch.Tensor,
                path_matrix: Optional[torch.Tensor] = None,
                path_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute relational bias
        
        Args:
            adjacency_matrix: Adjacency matrix [batch_size, num_nodes, num_nodes]
            relation_types: Relation type matrix [batch_size, num_nodes, num_nodes]
            path_matrix: Path existence matrix [batch_size, num_nodes, num_nodes]
            path_lengths: Path length matrix [batch_size, num_nodes, num_nodes]
            
        Returns:
            Total relational bias [batch_size, num_nodes, num_nodes]
        """
        # Connectivity bias
        connectivity_bias = self.compute_connectivity_bias(adjacency_matrix, relation_types)
        
        total_bias = connectivity_bias
        
        # Add path bias if provided
        if path_matrix is not None and path_lengths is not None:
            path_bias = self.compute_path_bias(path_matrix, path_lengths)
            total_bias = total_bias + path_bias
        
        return total_bias


class GraphEnhancedAttention(nn.Module):
    """
    Graph-enhanced multi-head attention mechanism
    """
    
    def __init__(self, 
                 hidden_dim: int,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 use_relational_bias: bool = True):
        """
        Initialize graph-enhanced attention
        
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_relational_bias: Whether to use relational bias
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_relational_bias = use_relational_bias
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Relational bias module
        if use_relational_bias:
            self.relational_bias = RelationalBias(hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Scale factor
        self.scale = 1.0 / math.sqrt(self.head_dim)
    
    def forward(self, 
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                adjacency_matrix: Optional[torch.Tensor] = None,
                relation_types: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of graph-enhanced attention
        
        Args:
            query: Query tensor [batch_size, seq_len, hidden_dim]
            key: Key tensor [batch_size, seq_len, hidden_dim]
            value: Value tensor [batch_size, seq_len, hidden_dim]
            adjacency_matrix: Adjacency matrix [batch_size, seq_len, seq_len]
            relation_types: Relation types [batch_size, seq_len, seq_len]
            attention_mask: Attention mask [batch_size, seq_len, seq_len]
            
        Returns:
            output: Attention output [batch_size, seq_len, hidden_dim]
            attention_weights: Attention weights [batch_size, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, _ = query.shape
        
        # Linear projections
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        # Add relational bias if enabled
        if self.use_relational_bias and adjacency_matrix is not None and relation_types is not None:
            relational_bias = self.relational_bias(adjacency_matrix, relation_types)
            # Expand bias for multiple heads
            relational_bias = relational_bias.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            attention_scores = attention_scores + relational_bias
        
        # Apply attention mask
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(
                attention_mask.unsqueeze(1) == 0, -1e9
            )
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        output = torch.matmul(attention_weights, V)
        
        # Reshape and project output
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        output = self.out_proj(output)
        
        return output, attention_weights


class GraphEnhancedFusion(nn.Module):
    """
    Graph-Enhanced Attention Fusion Layer
    Combines TGN and LLM representations using graph-enhanced attention
    """
    
    def __init__(self, 
                 hidden_dim: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 fusion_strategy: str = "cross_attention"):
        """
        Initialize graph-enhanced fusion module
        
        Args:
            hidden_dim: Hidden dimension
            num_heads: Number of attention heads
            num_layers: Number of fusion layers
            dropout: Dropout rate
            fusion_strategy: Fusion strategy (cross_attention, self_attention, concat)
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.fusion_strategy = fusion_strategy
        
        # Graph-enhanced attention layers
        self.attention_layers = nn.ModuleList([
            GraphEnhancedAttention(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Feed-forward networks
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.Dropout(dropout)
            ) for _ in range(num_layers)
        ])
        
        # Fusion-specific layers
        if fusion_strategy == "concat":
            self.fusion_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        elif fusion_strategy == "gate":
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid()
            )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, 
                h_tgn: torch.Tensor,
                h_llm: torch.Tensor,
                adjacency_matrix: Optional[torch.Tensor] = None,
                relation_types: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass of graph-enhanced fusion
        
        Args:
            h_tgn: TGN representations [batch_size, seq_len, hidden_dim]
            h_llm: LLM representations [batch_size, seq_len, hidden_dim]
            adjacency_matrix: Adjacency matrix [batch_size, seq_len, seq_len]
            relation_types: Relation types [batch_size, seq_len, seq_len]
            attention_mask: Attention mask [batch_size, seq_len, seq_len]
            
        Returns:
            fused_output: Fused representations [batch_size, seq_len, hidden_dim]
            attention_weights: List of attention weights for each layer
        """
        attention_weights_list = []
        
        if self.fusion_strategy == "cross_attention":
            # Cross-attention between TGN and LLM
            x_tgn, x_llm = h_tgn, h_llm
            
            for i in range(self.num_layers):
                # TGN attends to LLM
                attn_out_tgn, attn_weights_tgn = self.attention_layers[i](
                    query=x_tgn, key=x_llm, value=x_llm,
                    adjacency_matrix=adjacency_matrix,
                    relation_types=relation_types,
                    attention_mask=attention_mask
                )
                x_tgn = self.layer_norms[i](x_tgn + attn_out_tgn)
                x_tgn = x_tgn + self.ffns[i](x_tgn)
                
                # LLM attends to TGN
                attn_out_llm, attn_weights_llm = self.attention_layers[i](
                    query=x_llm, key=x_tgn, value=x_tgn,
                    adjacency_matrix=adjacency_matrix,
                    relation_types=relation_types,
                    attention_mask=attention_mask
                )
                x_llm = self.layer_norms[i](x_llm + attn_out_llm)
                x_llm = x_llm + self.ffns[i](x_llm)
                
                attention_weights_list.append((attn_weights_tgn, attn_weights_llm))
            
            # Combine final representations
            fused_output = (x_tgn + x_llm) / 2
            
        elif self.fusion_strategy == "self_attention":
            # Concatenate and apply self-attention
            x = torch.cat([h_tgn, h_llm], dim=1)  # [batch_size, 2*seq_len, hidden_dim]
            
            # Update adjacency matrix and relation types for concatenated input
            if adjacency_matrix is not None:
                seq_len = h_tgn.shape[1]
                extended_adj = torch.zeros(adjacency_matrix.shape[0], 2*seq_len, 2*seq_len, 
                                         device=adjacency_matrix.device)
                extended_adj[:, :seq_len, :seq_len] = adjacency_matrix
                extended_adj[:, seq_len:, seq_len:] = adjacency_matrix
                adjacency_matrix = extended_adj
            
            if relation_types is not None:
                seq_len = h_tgn.shape[1]
                extended_rel = torch.zeros(relation_types.shape[0], 2*seq_len, 2*seq_len, 
                                         device=relation_types.device, dtype=relation_types.dtype)
                extended_rel[:, :seq_len, :seq_len] = relation_types
                extended_rel[:, seq_len:, seq_len:] = relation_types
                relation_types = extended_rel
            
            for i in range(self.num_layers):
                attn_out, attn_weights = self.attention_layers[i](
                    query=x, key=x, value=x,
                    adjacency_matrix=adjacency_matrix,
                    relation_types=relation_types,
                    attention_mask=attention_mask
                )
                x = self.layer_norms[i](x + attn_out)
                x = x + self.ffns[i](x)
                attention_weights_list.append(attn_weights)
            
            # Split back and average
            seq_len = h_tgn.shape[1]
            x_tgn = x[:, :seq_len, :]
            x_llm = x[:, seq_len:, :]
            fused_output = (x_tgn + x_llm) / 2
            
        elif self.fusion_strategy == "concat":
            # Simple concatenation and projection
            concatenated = torch.cat([h_tgn, h_llm], dim=-1)
            fused_output = self.fusion_proj(concatenated)
            
        elif self.fusion_strategy == "gate":
            # Gated fusion
            concatenated = torch.cat([h_tgn, h_llm], dim=-1)
            gate_weights = self.gate(concatenated)
            fused_output = gate_weights * h_tgn + (1 - gate_weights) * h_llm
            
        else:
            raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}")
        
        # Final output projection
        fused_output = self.output_proj(fused_output)
        
        return fused_output, attention_weights_list


class AdaptiveFusion(nn.Module):
    """
    Adaptive fusion module that learns to weight different modalities
    """
    
    def __init__(self, hidden_dim: int, num_modalities: int = 2):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_modalities = num_modalities
        
        # Modality-specific projections
        self.modality_projections = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_modalities)
        ])
        
        # Attention weights for modalities
        self.modality_attention = nn.Sequential(
            nn.Linear(hidden_dim * num_modalities, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_modalities),
            nn.Softmax(dim=-1)
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, modality_representations: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            modality_representations: List of modality representations
            
        Returns:
            Fused representation
        """
        assert len(modality_representations) == self.num_modalities
        
        # Project each modality
        projected_modalities = []
        for i, modality_repr in enumerate(modality_representations):
            projected = self.modality_projections[i](modality_repr)
            projected_modalities.append(projected)
        
        # Compute attention weights
        concatenated = torch.cat(projected_modalities, dim=-1)
        attention_weights = self.modality_attention(concatenated)  # [batch_size, seq_len, num_modalities]
        
        # Weighted combination
        stacked_modalities = torch.stack(projected_modalities, dim=-1)  # [batch_size, seq_len, hidden_dim, num_modalities]
        attention_weights = attention_weights.unsqueeze(-2)  # [batch_size, seq_len, 1, num_modalities]
        
        fused_representation = (stacked_modalities * attention_weights).sum(dim=-1)
        
        # Final projection
        output = self.output_proj(fused_representation)
        
        return output