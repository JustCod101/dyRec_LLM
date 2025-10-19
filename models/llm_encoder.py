"""
LLM Semantic Encoder for DyRec-LLM
Handles text encoding using pre-trained language models (T5, LLaMA, etc.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    T5Model, T5Tokenizer,
    BertModel, BertTokenizer
)
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class LLMSemanticEncoder(nn.Module):
    """
    LLM-based semantic encoder for text representation learning
    Supports various pre-trained language models
    """
    
    def __init__(self, 
                 model_name: str = "t5-small",
                 hidden_dim: int = 256,
                 max_length: int = 128,
                 freeze_llm: bool = True,
                 pooling_strategy: str = "mean",
                 dropout: float = 0.1):
        """
        Initialize LLM semantic encoder
        
        Args:
            model_name: Pre-trained model name (t5-small, bert-base-uncased, etc.)
            hidden_dim: Output hidden dimension
            max_length: Maximum sequence length
            freeze_llm: Whether to freeze LLM parameters
            pooling_strategy: Pooling strategy (mean, max, cls, last)
            dropout: Dropout rate
        """
        super().__init__()
        
        self.model_name = model_name
        self.hidden_dim = hidden_dim
        self.max_length = max_length
        self.freeze_llm = freeze_llm
        self.pooling_strategy = pooling_strategy
        
        # Load pre-trained model and tokenizer
        self.config = AutoConfig.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Handle different model types
        if "t5" in model_name.lower():
            self.llm = T5Model.from_pretrained(model_name)
            self.llm_hidden_size = self.llm.config.d_model
        elif "bert" in model_name.lower():
            self.llm = BertModel.from_pretrained(model_name)
            self.llm_hidden_size = self.llm.config.hidden_size
        else:
            # Generic AutoModel
            self.llm = AutoModel.from_pretrained(model_name)
            self.llm_hidden_size = self.llm.config.hidden_size
        
        # Freeze LLM parameters if specified
        if freeze_llm:
            for param in self.llm.parameters():
                param.requires_grad = False
            logger.info(f"Frozen LLM parameters for {model_name}")
        
        # Projection layer to match hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(self.llm_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Add special tokens if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def tokenize_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize input texts
        
        Args:
            texts: List of input texts
            
        Returns:
            Dictionary containing tokenized inputs
        """
        # Handle empty or None texts
        processed_texts = []
        for text in texts:
            if text is None or text == "":
                processed_texts.append("empty text")
            else:
                processed_texts.append(str(text))
        
        # Tokenize
        encoded = self.tokenizer(
            processed_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return encoded
    
    def pool_embeddings(self, 
                       hidden_states: torch.Tensor, 
                       attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Pool token embeddings to sentence embeddings
        
        Args:
            hidden_states: Token embeddings [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Pooled embeddings [batch_size, hidden_size]
        """
        if self.pooling_strategy == "mean":
            # Mean pooling with attention mask
            masked_embeddings = hidden_states * attention_mask.unsqueeze(-1)
            sum_embeddings = masked_embeddings.sum(dim=1)
            seq_lengths = attention_mask.sum(dim=1, keepdim=True).float()
            pooled = sum_embeddings / seq_lengths
            
        elif self.pooling_strategy == "max":
            # Max pooling with attention mask
            masked_embeddings = hidden_states.masked_fill(
                attention_mask.unsqueeze(-1) == 0, -1e9
            )
            pooled = masked_embeddings.max(dim=1)[0]
            
        elif self.pooling_strategy == "cls":
            # Use [CLS] token (first token)
            pooled = hidden_states[:, 0, :]
            
        elif self.pooling_strategy == "last":
            # Use last non-padding token
            batch_size = hidden_states.shape[0]
            seq_lengths = attention_mask.sum(dim=1) - 1  # -1 for 0-indexing
            pooled = hidden_states[torch.arange(batch_size), seq_lengths]
            
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")
        
        return pooled
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                **kwargs) -> torch.Tensor:
        """
        Forward pass of LLM semantic encoder
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Text embeddings [batch_size, hidden_dim]
        """
        # Get LLM outputs
        if "t5" in self.model_name.lower():
            # T5 encoder-decoder model
            outputs = self.llm.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )
        else:
            # BERT-like encoder-only model
            outputs = self.llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )
        
        # Get hidden states
        hidden_states = outputs.last_hidden_state
        
        # Pool embeddings
        pooled_embeddings = self.pool_embeddings(hidden_states, attention_mask)
        
        # Project to target dimension
        projected_embeddings = self.projection(pooled_embeddings)
        
        # Apply layer normalization
        normalized_embeddings = self.layer_norm(projected_embeddings)
        
        return normalized_embeddings
    
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """
        Encode texts to embeddings (convenience method)
        
        Args:
            texts: List of input texts
            
        Returns:
            Text embeddings [batch_size, hidden_dim]
        """
        # Tokenize texts
        encoded = self.tokenize_texts(texts)
        
        # Move to same device as model
        device = next(self.parameters()).device
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Forward pass
        with torch.no_grad() if self.freeze_llm else torch.enable_grad():
            embeddings = self.forward(input_ids, attention_mask)
        
        return embeddings


class MultiModalEncoder(nn.Module):
    """
    Multi-modal encoder combining text and categorical features
    """
    
    def __init__(self,
                 llm_encoder: LLMSemanticEncoder,
                 num_categories: Dict[str, int],
                 hidden_dim: int = 256,
                 fusion_strategy: str = "concat"):
        """
        Initialize multi-modal encoder
        
        Args:
            llm_encoder: Pre-initialized LLM encoder
            num_categories: Dictionary of categorical feature sizes
            hidden_dim: Hidden dimension
            fusion_strategy: Feature fusion strategy (concat, add, attention)
        """
        super().__init__()
        
        self.llm_encoder = llm_encoder
        self.num_categories = num_categories
        self.hidden_dim = hidden_dim
        self.fusion_strategy = fusion_strategy
        
        # Categorical embeddings
        self.categorical_embeddings = nn.ModuleDict()
        for feature_name, num_cats in num_categories.items():
            self.categorical_embeddings[feature_name] = nn.Embedding(
                num_cats, hidden_dim // len(num_categories)
            )
        
        # Fusion layer
        if fusion_strategy == "concat":
            total_dim = hidden_dim + sum(hidden_dim // len(num_categories) 
                                       for _ in num_categories)
            self.fusion_layer = nn.Linear(total_dim, hidden_dim)
        elif fusion_strategy == "add":
            # All features must have same dimension
            self.fusion_layer = nn.Identity()
        elif fusion_strategy == "attention":
            self.attention_weights = nn.Linear(hidden_dim, len(num_categories) + 1)
            self.fusion_layer = nn.Identity()
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, 
                texts: List[str],
                categorical_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass of multi-modal encoder
        
        Args:
            texts: List of input texts
            categorical_features: Dictionary of categorical feature tensors
            
        Returns:
            Multi-modal embeddings [batch_size, hidden_dim]
        """
        # Encode texts
        text_embeddings = self.llm_encoder.encode_texts(texts)
        
        # Encode categorical features
        cat_embeddings = []
        for feature_name, feature_values in categorical_features.items():
            if feature_name in self.categorical_embeddings:
                cat_emb = self.categorical_embeddings[feature_name](feature_values)
                cat_embeddings.append(cat_emb)
        
        # Fuse features
        if self.fusion_strategy == "concat":
            # Concatenate all embeddings
            all_embeddings = [text_embeddings] + cat_embeddings
            fused_embeddings = torch.cat(all_embeddings, dim=-1)
            fused_embeddings = self.fusion_layer(fused_embeddings)
            
        elif self.fusion_strategy == "add":
            # Add all embeddings (requires same dimension)
            fused_embeddings = text_embeddings
            for cat_emb in cat_embeddings:
                fused_embeddings = fused_embeddings + cat_emb
                
        elif self.fusion_strategy == "attention":
            # Attention-based fusion
            all_embeddings = torch.stack([text_embeddings] + cat_embeddings, dim=1)
            attention_weights = F.softmax(
                self.attention_weights(text_embeddings), dim=-1
            ).unsqueeze(-1)
            fused_embeddings = (all_embeddings * attention_weights).sum(dim=1)
        
        # Apply layer normalization
        fused_embeddings = self.layer_norm(fused_embeddings)
        
        return fused_embeddings


class PromptTemplate:
    """Template for generating prompts for recommendation tasks"""
    
    def __init__(self, template_type: str = "basic"):
        self.template_type = template_type
        
        self.templates = {
            "basic": "User {user_id} interacted with item {item_id}. Review: {review_text}",
            "detailed": "User {user_id} rated item {item_id} with {rating} stars. Item title: {item_title}. Review: {review_text}",
            "contextual": "Based on user {user_id}'s history, they {action_type} item {item_id} ({item_title}) and said: {review_text}",
            "recommendation": "Recommend items for user {user_id} who previously reviewed: {review_text}"
        }
    
    def generate_prompt(self, **kwargs) -> str:
        """Generate prompt from template"""
        template = self.templates.get(self.template_type, self.templates["basic"])
        
        # Fill in template with provided values
        try:
            prompt = template.format(**kwargs)
        except KeyError as e:
            # Handle missing keys by using default values
            default_values = {
                'user_id': 'unknown',
                'item_id': 'unknown', 
                'review_text': '',
                'rating': 'unknown',
                'item_title': 'unknown',
                'action_type': 'reviewed'
            }
            merged_kwargs = {**default_values, **kwargs}
            prompt = template.format(**merged_kwargs)
        
        return prompt
    
    def generate_batch_prompts(self, batch_data: List[Dict]) -> List[str]:
        """Generate prompts for a batch of data"""
        prompts = []
        for data in batch_data:
            prompt = self.generate_prompt(**data)
            prompts.append(prompt)
        return prompts