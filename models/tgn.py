"""
Temporal Graph Network (TGN) Implementation for DyRec-LLM
Based on "Temporal Graph Networks for Deep Learning on Dynamic Graphs"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from typing import Dict, List, Tuple, Optional


class TimeEncoder(nn.Module):
    """Time encoding module using Bochner's theorem"""
    
    def __init__(self, time_dim: int = 100):
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        self.w.weight = nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, time_dim)))
                                    .float().reshape(time_dim, -1))
        self.w.bias = nn.Parameter(torch.zeros(time_dim).float())
        
    def forward(self, t):
        """
        Args:
            t: Time tensor of shape [batch_size] or [batch_size, 1]
        """
        if len(t.shape) == 1:
            t = t.unsqueeze(-1)
        
        # Apply time encoding
        output = torch.cos(self.w(t))
        return output


class MemoryModule(nn.Module):
    """Memory module for storing node states"""
    
    def __init__(self, num_nodes: int, memory_dim: int, time_dim: int = 100):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        
        # Initialize memory and last update time
        self.register_buffer('memory', torch.zeros(num_nodes, memory_dim))
        self.register_buffer('last_update', torch.zeros(num_nodes))
        
        # Time encoder
        self.time_encoder = TimeEncoder(time_dim)
        
        # Memory updater (GRU)
        self.memory_updater = nn.GRUCell(memory_dim + time_dim, memory_dim)
        
    def get_memory(self, node_ids: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """Get memory for given nodes at given timestamps"""
        # Get current memory
        current_memory = self.memory[node_ids]
        
        # Compute time differences
        last_update_times = self.last_update[node_ids]
        time_diffs = timestamps - last_update_times
        
        # Encode time differences
        time_encoding = self.time_encoder(time_diffs)
        
        return current_memory, time_encoding
    
    def update_memory(self, node_ids: torch.Tensor, timestamps: torch.Tensor, 
                     messages: torch.Tensor):
        """Update memory for given nodes"""
        # Get current memory and time encoding
        current_memory, time_encoding = self.get_memory(node_ids, timestamps)
        
        # Combine message with time encoding
        combined_input = torch.cat([messages, time_encoding], dim=-1)
        
        # Update memory using GRU
        new_memory = self.memory_updater(combined_input, current_memory)
        
        # Update memory and timestamps using non-inplace operations
        # Create new tensors to avoid inplace operations
        updated_memory = self.memory.clone()
        updated_last_update = self.last_update.clone()
        
        # Use scatter to avoid inplace operations
        updated_memory = updated_memory.scatter(0, node_ids.unsqueeze(1).expand(-1, updated_memory.size(1)), new_memory)
        updated_last_update = updated_last_update.scatter(0, node_ids, timestamps)
        
        # Replace the original tensors
        self.memory = updated_memory
        self.last_update = updated_last_update
        
        return new_memory


class TemporalGraphConv(MessagePassing):
    """Temporal Graph Convolution Layer"""
    
    def __init__(self, in_channels: int, out_channels: int, time_dim: int = 100):
        super().__init__(aggr='mean')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_dim = time_dim
        
        # Message function
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * in_channels + time_dim, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        
        # Update function
        self.update_mlp = nn.Sequential(
            nn.Linear(in_channels + out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )
        
        self.time_encoder = TimeEncoder(time_dim)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: torch.Tensor, timestamps: torch.Tensor):
        """
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_attr_dim]
            timestamps: Edge timestamps [num_edges]
        """
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, timestamps=timestamps)
    
    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, 
                edge_attr: torch.Tensor, timestamps: torch.Tensor):
        """Create messages"""
        # Encode timestamps
        time_encoding = self.time_encoder(timestamps)
        
        # Combine node features and time encoding
        message_input = torch.cat([x_i, x_j, time_encoding], dim=-1)
        
        # Generate message
        message = self.message_mlp(message_input)
        return message
    
    def update(self, aggr_out: torch.Tensor, x: torch.Tensor):
        """Update node representations"""
        # Combine aggregated messages with node features
        update_input = torch.cat([x, aggr_out], dim=-1)
        
        # Update node representation
        updated_x = self.update_mlp(update_input)
        return updated_x


class TemporalGraphEncoder(nn.Module):
    """
    Temporal Graph Network Encoder for dynamic graph representation learning
    """
    
    def __init__(self, 
                 num_users: int,
                 num_items: int,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 time_dim: int = 100,
                 dropout: float = 0.1):
        super().__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.time_dim = time_dim
        
        # Node embeddings
        self.user_embedding = nn.Embedding(num_users, hidden_dim)
        self.item_embedding = nn.Embedding(num_items, hidden_dim)
        
        # Memory modules
        total_nodes = num_users + num_items
        self.memory = MemoryModule(total_nodes, hidden_dim, time_dim)
        
        # Temporal graph convolution layers
        self.conv_layers = nn.ModuleList([
            TemporalGraphConv(hidden_dim, hidden_dim, time_dim)
            for _ in range(num_layers)
        ])
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def get_node_embeddings(self, user_ids: torch.Tensor, item_ids: torch.Tensor):
        """Get initial node embeddings"""
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        return user_emb, item_emb
    
    def forward(self, 
                user_ids: torch.Tensor,
                item_ids: torch.Tensor, 
                edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                timestamps: torch.Tensor,
                unique_users: torch.Tensor = None,
                unique_items: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of temporal graph encoder
        
        Args:
            user_ids: User IDs [batch_size]
            item_ids: Item IDs [batch_size]
            edge_index: Edge connectivity [2, num_edges] (local batch indices)
            edge_attr: Edge attributes [num_edges, edge_attr_dim]
            timestamps: Edge timestamps [num_edges]
            unique_users: Unique user IDs in batch [num_unique_users]
            unique_items: Unique item IDs in batch [num_unique_items]
            
        Returns:
            user_embeddings: Updated user embeddings [batch_size, hidden_dim]
            item_embeddings: Updated item embeddings [batch_size, hidden_dim]
        """
        # Use provided unique IDs or extract from input
        if unique_users is None:
            unique_users = torch.unique(user_ids)
        if unique_items is None:
            unique_items = torch.unique(item_ids)
            
        # Get initial embeddings for unique nodes
        unique_user_emb, unique_item_emb = self.get_node_embeddings(unique_users, unique_items)
        
        # Create node feature matrix for unique nodes (matches edge_index)
        x = torch.cat([unique_user_emb, unique_item_emb], dim=0)
        
        # Create global node IDs for memory operations
        global_user_nodes = unique_users
        global_item_nodes = unique_items + self.num_users
        all_global_nodes = torch.cat([global_user_nodes, global_item_nodes])
        
        # For memory update, we need node-level timestamps
        node_timestamps = torch.zeros(len(all_global_nodes), device=timestamps.device, dtype=timestamps.dtype)
        
        # Map edge timestamps to nodes (use the latest timestamp for each node)
        for i, global_node in enumerate(all_global_nodes):
            if i < len(unique_users):
                # This is a user node, find edges where this user appears
                local_node_idx = i
            else:
                # This is an item node, find edges where this item appears
                local_node_idx = i
            
            # Find edges involving this local node
            node_mask = (edge_index[0] == local_node_idx) | (edge_index[1] == local_node_idx)
            if node_mask.any():
                node_timestamps[i] = timestamps[node_mask].max()
        
        # Get memory states for global nodes
        memory_states, time_encoding = self.memory.get_memory(all_global_nodes, node_timestamps)
        
        # Combine with memory
        x = x + memory_states
        
        # Apply temporal graph convolutions
        for conv in self.conv_layers:
            x = conv(x, edge_index, edge_attr, timestamps)
            x = F.relu(x)
            x = self.dropout(x)
        
        # Split back to unique users and items
        num_unique_users = len(unique_users)
        updated_unique_user_emb = x[:num_unique_users]
        updated_unique_item_emb = x[num_unique_users:]
        
        # Map back to original batch order
        user_mapping = {uid.item(): i for i, uid in enumerate(unique_users)}
        item_mapping = {iid.item(): i for i, iid in enumerate(unique_items)}
        
        updated_user_emb = torch.stack([updated_unique_user_emb[user_mapping[uid.item()]] for uid in user_ids])
        updated_item_emb = torch.stack([updated_unique_item_emb[item_mapping[iid.item()]] for iid in item_ids])
        
        # Update memory for global nodes (commented out during training to avoid gradient issues)
        # updated_messages = torch.cat([updated_unique_user_emb, updated_unique_item_emb], dim=0)
        # self.memory.update_memory(all_global_nodes, node_timestamps, updated_messages)
        
        return updated_user_emb, updated_item_emb
    
    def reset_memory(self):
        """Reset memory states"""
        # Use non-inplace operations to avoid gradient issues
        self.memory.memory = torch.zeros_like(self.memory.memory)
        self.memory.last_update = torch.zeros_like(self.memory.last_update)


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for sequence modeling"""
    
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0
        
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.time_encoder = TimeEncoder(hidden_dim)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                timestamps: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Args:
            query: [batch_size, seq_len, hidden_dim]
            key: [batch_size, seq_len, hidden_dim]
            value: [batch_size, seq_len, hidden_dim]
            timestamps: [batch_size, seq_len]
            mask: [batch_size, seq_len, seq_len]
        """
        batch_size, seq_len, _ = query.shape
        
        # Project to Q, K, V
        Q = self.q_proj(query).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        
        # Add temporal bias
        time_diff = timestamps.unsqueeze(-1) - timestamps.unsqueeze(-2)  # [batch_size, seq_len, seq_len]
        time_bias = self.time_encoder(time_diff.flatten()).view(batch_size, seq_len, seq_len, -1)
        time_bias = time_bias.mean(dim=-1).unsqueeze(1)  # [batch_size, 1, seq_len, seq_len]
        
        scores = scores + time_bias
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        
        # Final projection
        out = self.out_proj(out)
        
        return out, attn_weights