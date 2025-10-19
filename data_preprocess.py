"""
DyRec-LLM Dataset Preparation Module
Handles Amazon Review dataset preprocessing, temporal edge construction, and tokenization.
"""

import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.preprocessing import LabelEncoder
import gzip
import urllib.request
from datetime import datetime
import pickle
from typing import Dict, List, Tuple, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AmazonDatasetPreprocessor:
    """Preprocessor for Amazon Review datasets with multi-dataset support"""
    
    def __init__(self, 
                 dataset_names: List[str] = ["Beauty"],
                 data_dir: str = "/root/dyRec_LLM/data",
                 llm_model_name: str = "t5-small",
                 max_seq_length: int = 128,
                 combine_datasets: bool = False):
        """
        Initialize the preprocessor
        
        Args:
            dataset_names: List of Amazon dataset categories (Beauty, Toys, Sports, etc.)
            data_dir: Directory to store data
            llm_model_name: LLM model for tokenization
            max_seq_length: Maximum sequence length for text
            combine_datasets: Whether to combine multiple datasets into one
        """
        self.dataset_names = dataset_names if isinstance(dataset_names, list) else [dataset_names]
        self.data_dir = data_dir
        self.max_seq_length = max_seq_length
        self.combine_datasets = combine_datasets
        
        # Create directories
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(f"{data_dir}/processed", exist_ok=True)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Encoders for categorical data
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.brand_encoder = LabelEncoder()
        
        # Dataset statistics
        self.stats = {}
        
    def download_amazon_data(self, dataset_name: str = None) -> str:
        """Download Amazon review dataset"""
        if dataset_name is None:
            dataset_name = self.dataset_names[0]
            
        # Amazon review data URLs (5-core versions)
        urls = {
            "Beauty": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
            "Toys_and_Games": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz",
            "Sports_and_Outdoors": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Sports_and_Outdoors_5.json.gz",
            "Musical_Instruments": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Musical_Instruments_5.json.gz",
            "Grocery_and_Gourmet_Food": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Grocery_and_Gourmet_Food_5.json.gz",
            "Automotive": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Automotive_5.json.gz",
            "Health_and_Personal_Care": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Health_and_Personal_Care_5.json.gz"
        }
        
        if dataset_name not in urls:
            logger.warning(f"Dataset {dataset_name} not available. Creating synthetic data.")
            return self._create_synthetic_data()
            
        url = urls[dataset_name]
        filename = f"{self.data_dir}/{dataset_name}.json.gz"
        
        if not os.path.exists(filename):
            logger.info(f"Downloading {dataset_name} dataset...")
            try:
                urllib.request.urlretrieve(url, filename)
                logger.info(f"Downloaded to {filename}")
            except Exception as e:
                logger.error(f"Download failed: {e}. Creating synthetic data.")
                return self._create_synthetic_data()
        
        return filename
    
    def _create_synthetic_data(self) -> str:
        """Create synthetic Amazon-like review data for testing"""
        logger.info("Creating synthetic Amazon review data...")
        
        np.random.seed(42)
        n_users = 1000
        n_items = 500
        n_interactions = 10000
        
        # Generate synthetic data
        data = []
        brands = ["Brand_A", "Brand_B", "Brand_C", "Brand_D", "Brand_E"]
        categories = ["Electronics", "Books", "Clothing", "Home", "Sports"]
        
        for i in range(n_interactions):
            user_id = f"user_{np.random.randint(0, n_users)}"
            item_id = f"item_{np.random.randint(0, n_items)}"
            timestamp = 1000000000 + np.random.randint(0, 100000000)  # Random timestamp
            rating = np.random.randint(1, 6)
            
            # Generate synthetic review text
            review_templates = [
                "Great product, highly recommend!",
                "Good quality for the price.",
                "Not what I expected, could be better.",
                "Excellent service and fast delivery.",
                "Average product, nothing special."
            ]
            review_text = np.random.choice(review_templates)
            
            # Generate item title
            item_title = f"{np.random.choice(categories)} Product {item_id.split('_')[1]}"
            brand = np.random.choice(brands)
            
            data.append({
                "reviewerID": user_id,
                "asin": item_id,
                "unixReviewTime": timestamp,
                "overall": rating,
                "reviewText": review_text,
                "summary": f"Summary for {item_title}",
                "brand": brand,
                "title": item_title
            })
        
        # Save synthetic data
        filename = f"{self.data_dir}/synthetic_reviews.json"
        with open(filename, 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
                
        logger.info(f"Created synthetic data with {len(data)} interactions")
        return filename
    
    def load_and_parse_data(self, filename: str) -> pd.DataFrame:
        """Load and parse Amazon review data"""
        logger.info("Loading and parsing data...")
        
        data = []
        
        if filename.endswith('.gz'):
            opener = gzip.open
        else:
            opener = open
            
        with opener(filename, 'rt', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    data.append(item)
                except json.JSONDecodeError:
                    continue
                    
        df = pd.DataFrame(data)
        
        # Standardize column names
        column_mapping = {
            'reviewerID': 'user_id',
            'asin': 'item_id', 
            'unixReviewTime': 'timestamp',
            'overall': 'rating',
            'reviewText': 'review_text',
            'summary': 'summary'
        }
        
        df = df.rename(columns=column_mapping)
        
        # Fill missing values
        df['review_text'] = df['review_text'].fillna('')
        df['summary'] = df['summary'].fillna('')
        # Use summary as item_title since title field is not available in Amazon review data
        df['item_title'] = df['summary'].fillna('Unknown Item')
        df['brand'] = 'Unknown Brand'  # Brand not available in review dataset
        
        # Add action_type (all are 'review' for Amazon data)
        df['action_type'] = 'review'
        
        logger.info(f"Loaded {len(df)} interactions")
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the dataframe"""
        logger.info("Preprocessing data...")
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['user_id', 'item_id', 'timestamp'])
        
        # Filter users and items with minimum interactions
        min_interactions = 5
        user_counts = df['user_id'].value_counts()
        item_counts = df['item_id'].value_counts()
        
        valid_users = user_counts[user_counts >= min_interactions].index
        valid_items = item_counts[item_counts >= min_interactions].index
        
        df = df[df['user_id'].isin(valid_users) & df['item_id'].isin(valid_items)]
        
        # Encode categorical variables
        df['user_id_encoded'] = self.user_encoder.fit_transform(df['user_id'])
        df['item_id_encoded'] = self.item_encoder.fit_transform(df['item_id'])
        df['brand_encoded'] = self.brand_encoder.fit_transform(df['brand'])
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"After preprocessing: {len(df)} interactions")
        return df
    
    def create_temporal_splits(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset by time: 80% train / 10% validation / 10% test"""
        logger.info("Creating temporal splits...")
        
        # Sort by timestamp
        df = df.sort_values('timestamp')
        
        n_total = len(df)
        train_end = int(0.8 * n_total)
        val_end = int(0.9 * n_total)
        
        train_df = df[:train_end].copy()
        val_df = df[train_end:val_end].copy()
        test_df = df[val_end:].copy()
        
        logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def construct_temporal_edges(self, df: pd.DataFrame) -> List[Dict]:
        """Construct temporal edges for each (user, item, timestamp)"""
        logger.info("Constructing temporal edges...")
        
        edges = []
        for _, row in df.iterrows():
            edge = {
                'user_id': row['user_id_encoded'],
                'item_id': row['item_id_encoded'],
                'timestamp': row['timestamp'],
                'rating': row['rating'],
                'action_type': row['action_type']
            }
            edges.append(edge)
            
        logger.info(f"Created {len(edges)} temporal edges")
        return edges
    
    def tokenize_text(self, df: pd.DataFrame) -> Dict[str, torch.Tensor]:
        """Tokenize textual fields using LLM tokenizer"""
        logger.info("Tokenizing text fields...")
        
        # Combine review text and summary
        texts = []
        for _, row in df.iterrows():
            text = f"{row['review_text']} {row['summary']} {row['item_title']}"
            texts.append(text.strip())
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors='pt'
        )
        
        logger.info(f"Tokenized {len(texts)} text sequences")
        return tokenized
    
    def compute_statistics(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        """Compute dataset statistics"""
        logger.info("Computing dataset statistics...")
        
        all_df = pd.concat([train_df, val_df, test_df])
        
        # Determine dataset name for statistics
        if self.combine_datasets and len(self.dataset_names) > 1:
            dataset_name = f"Combined_{len(self.dataset_names)}_datasets"
        else:
            dataset_name = self.dataset_names[0]
        
        self.stats = {
            'dataset_name': dataset_name,
            'dataset_names': self.dataset_names,
            'combined': self.combine_datasets,
            'total_interactions': len(all_df),
            'num_users': all_df['user_id_encoded'].nunique(),
            'num_items': all_df['item_id_encoded'].nunique(),
            'num_brands': all_df['brand_encoded'].nunique(),
            'train_interactions': len(train_df),
            'val_interactions': len(val_df),
            'test_interactions': len(test_df),
            'avg_interactions_per_user': len(all_df) / all_df['user_id_encoded'].nunique(),
            'avg_interactions_per_item': len(all_df) / all_df['item_id_encoded'].nunique(),
            'time_span_days': (all_df['timestamp'].max() - all_df['timestamp'].min()) / (24 * 3600),
            'avg_rating': all_df['rating'].mean(),
            'rating_distribution': all_df['rating'].value_counts().to_dict()
        }
        
        # Add dataset source distribution if combined
        if self.combine_datasets and 'dataset_source' in all_df.columns:
            self.stats['dataset_source_distribution'] = all_df['dataset_source'].value_counts().to_dict()
        
        # Save statistics
        with open(f"{self.data_dir}/processed/dataset_stats.json", 'w') as f:
            json.dump(self.stats, f, indent=2, default=str)
            
        logger.info("Dataset statistics computed and saved")
    
    def save_processed_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                          train_edges: List[Dict], val_edges: List[Dict], test_edges: List[Dict],
                          train_tokens: Dict, val_tokens: Dict, test_tokens: Dict):
        """Save all processed data"""
        logger.info("Saving processed data...")
        
        # Save dataframes
        train_df.to_pickle(f"{self.data_dir}/processed/train_df.pkl")
        val_df.to_pickle(f"{self.data_dir}/processed/val_df.pkl")
        test_df.to_pickle(f"{self.data_dir}/processed/test_df.pkl")
        
        # Save edges
        with open(f"{self.data_dir}/processed/train_edges.pkl", 'wb') as f:
            pickle.dump(train_edges, f)
        with open(f"{self.data_dir}/processed/val_edges.pkl", 'wb') as f:
            pickle.dump(val_edges, f)
        with open(f"{self.data_dir}/processed/test_edges.pkl", 'wb') as f:
            pickle.dump(test_edges, f)
            
        # Save tokenized data
        torch.save(train_tokens, f"{self.data_dir}/processed/train_tokens.pt")
        torch.save(val_tokens, f"{self.data_dir}/processed/val_tokens.pt")
        torch.save(test_tokens, f"{self.data_dir}/processed/test_tokens.pt")
        
        # Save encoders
        with open(f"{self.data_dir}/processed/encoders.pkl", 'wb') as f:
            pickle.dump({
                'user_encoder': self.user_encoder,
                'item_encoder': self.item_encoder,
                'brand_encoder': self.brand_encoder
            }, f)
            
        logger.info("All processed data saved")
    
    def process_dataset(self) -> Dict:
        """Main processing pipeline for single or multiple datasets"""
        if self.combine_datasets and len(self.dataset_names) > 1:
            return self.process_combined_datasets()
        else:
            return self.process_single_dataset()
    
    def process_single_dataset(self) -> Dict:
        """Process a single dataset"""
        dataset_name = self.dataset_names[0]
        logger.info(f"Starting dataset processing for {dataset_name}")
        
        # Download data
        filename = self.download_amazon_data(dataset_name)
        
        # Load and parse
        df = self.load_and_parse_data(filename)
        
        # Preprocess
        df = self.preprocess_data(df)
        
        # Create temporal splits
        train_df, val_df, test_df = self.create_temporal_splits(df)
        
        # Construct temporal edges
        train_edges = self.construct_temporal_edges(train_df)
        val_edges = self.construct_temporal_edges(val_df)
        test_edges = self.construct_temporal_edges(test_df)
        
        # Tokenize text
        train_tokens = self.tokenize_text(train_df)
        val_tokens = self.tokenize_text(val_df)
        test_tokens = self.tokenize_text(test_df)
        
        # Compute statistics
        self.compute_statistics(train_df, val_df, test_df)
        
        # Save processed data
        self.save_processed_data(train_df, val_df, test_df,
                               train_edges, val_edges, test_edges,
                               train_tokens, val_tokens, test_tokens)
        
        logger.info("Dataset processing completed!")
        return self.stats
    
    def process_combined_datasets(self) -> Dict:
        """Process and combine multiple datasets"""
        logger.info(f"Starting combined dataset processing for {self.dataset_names}")
        
        all_dfs = []
        
        # Process each dataset individually first
        for dataset_name in self.dataset_names:
            logger.info(f"Processing dataset: {dataset_name}")
            
            # Check if dataset file exists (try both naming conventions)
            filename = f"{self.data_dir}/{dataset_name}.json.gz"
            if not os.path.exists(filename):
                # Try the reviews_XXX_5.json.gz format
                filename = f"{self.data_dir}/reviews_{dataset_name}_5.json.gz"
                if not os.path.exists(filename):
                    logger.warning(f"Dataset file not found: {filename}, skipping...")
                    continue
            
            # Load and parse
            df = self.load_and_parse_data(filename)
            
            # Add dataset source column
            df['dataset_source'] = dataset_name
            
            # Preprocess
            df = self.preprocess_data(df)
            
            all_dfs.append(df)
            logger.info(f"Loaded {len(df)} records from {dataset_name}")
        
        if not all_dfs:
            raise ValueError("No valid datasets found to process")
        
        # Combine all datasets
        logger.info("Combining datasets...")
        combined_df = pd.concat(all_dfs, ignore_index=True)
        
        # Re-encode user and item IDs globally to avoid conflicts
        logger.info("Re-encoding user and item IDs globally...")
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.brand_encoder = LabelEncoder()
        
        combined_df['user_id'] = self.user_encoder.fit_transform(combined_df['user_id'])
        combined_df['item_id'] = self.item_encoder.fit_transform(combined_df['item_id'])
        combined_df['brand'] = self.brand_encoder.fit_transform(combined_df['brand'].fillna('unknown'))
        
        logger.info(f"Combined dataset size: {len(combined_df)} records")
        logger.info(f"Total users: {len(self.user_encoder.classes_)}")
        logger.info(f"Total items: {len(self.item_encoder.classes_)}")
        
        # Create temporal splits
        train_df, val_df, test_df = self.create_temporal_splits(combined_df)
        
        # Construct temporal edges
        train_edges = self.construct_temporal_edges(train_df)
        val_edges = self.construct_temporal_edges(val_df)
        test_edges = self.construct_temporal_edges(test_df)
        
        # Tokenize text
        train_tokens = self.tokenize_text(train_df)
        val_tokens = self.tokenize_text(val_df)
        test_tokens = self.tokenize_text(test_df)
        
        # Compute statistics
        self.compute_statistics(train_df, val_df, test_df)
        
        # Save processed data
        self.save_processed_data(train_df, val_df, test_df,
                               train_edges, val_edges, test_edges,
                               train_tokens, val_tokens, test_tokens)
        
        logger.info("Combined dataset processing completed!")
        return self.stats


class DynamicRecommendationDataset(Dataset):
    """PyTorch Dataset for dynamic recommendation"""
    
    def __init__(self, edges: List[Dict], tokens: Dict[str, torch.Tensor], 
                 negative_sampling: bool = True, num_negatives: int = 5, all_items: List[int] = None):
        """
        Initialize dataset
        
        Args:
            edges: List of temporal edges
            tokens: Tokenized text data
            negative_sampling: Whether to perform negative sampling
            num_negatives: Number of negative samples per positive
            all_items: List of all items for negative sampling (if None, use items from edges)
        """
        self.edges = edges
        self.tokens = tokens
        self.negative_sampling = negative_sampling
        self.num_negatives = num_negatives
        
        # Get unique users and items for negative sampling
        self.users = list(set([edge['user_id'] for edge in edges]))
        # Use all_items if provided, otherwise fall back to items from edges
        if all_items is not None:
            self.items = all_items
        else:
            self.items = list(set([edge['item_id'] for edge in edges]))
        
    def __len__(self):
        return len(self.edges)
    
    def __getitem__(self, idx):
        edge = self.edges[idx]
        
        # Get tokenized text for this interaction
        input_ids = self.tokens['input_ids'][idx]
        attention_mask = self.tokens['attention_mask'][idx]
        
        sample = {
            'user_ids': torch.tensor(edge['user_id'], dtype=torch.long),
            'item_ids': torch.tensor(edge['item_id'], dtype=torch.long),
            'timestamps': torch.tensor(edge['timestamp'], dtype=torch.float),
            'ratings': torch.tensor(edge['rating'], dtype=torch.float),
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': torch.tensor(1.0, dtype=torch.float)  # Positive sample
        }
        
        # Add negative samples if enabled
        if self.negative_sampling:
            neg_samples = []
            for _ in range(self.num_negatives):
                neg_item = np.random.choice(self.items)
                while neg_item == edge['item_id']:  # Ensure different from positive
                    neg_item = np.random.choice(self.items)
                    
                neg_sample = {
                    'user_ids': torch.tensor(edge['user_id'], dtype=torch.long),
                    'item_ids': torch.tensor(neg_item, dtype=torch.long),
                    'timestamps': torch.tensor(edge['timestamp'], dtype=torch.float),
                    'ratings': torch.tensor(0.0, dtype=torch.float),  # Negative rating
                    'input_ids': torch.full_like(input_ids, 0),  # Null text for negatives (T5 pad token)
                    'attention_mask': torch.zeros_like(attention_mask),  # Mask out
                    'labels': torch.tensor(0.0, dtype=torch.float)  # Negative sample
                }
                neg_samples.append(neg_sample)
            
            sample['negative_samples'] = neg_samples
            
        return sample


def collate_fn(batch):
    """Custom collate function to handle batch data and create edge_index"""
    # Separate positive and negative samples
    pos_samples = []
    neg_samples = []
    
    for sample in batch:
        pos_samples.append({
            'user_ids': sample['user_ids'],
            'item_ids': sample['item_ids'],
            'timestamps': sample['timestamps'],
            'ratings': sample['ratings'],
            'input_ids': sample['input_ids'],
            'attention_mask': sample['attention_mask'],
            'labels': sample['labels']
        })
        
        # Add negative samples if they exist
        if 'negative_samples' in sample:
            for neg_sample in sample['negative_samples']:
                neg_samples.append(neg_sample)
    
    # Combine positive and negative samples
    all_samples = pos_samples + neg_samples
    
    if len(all_samples) == 0:
        return {}
    
    # Stack tensors
    batch_data = {}
    for key in all_samples[0].keys():
        if key in ['user_ids', 'item_ids', 'timestamps', 'ratings', 'labels']:
            batch_data[key] = torch.stack([sample[key] for sample in all_samples])
        elif key in ['input_ids', 'attention_mask']:
            batch_data[key] = torch.stack([sample[key] for sample in all_samples])
    
    # Create edge_index (COO format: [2, num_edges])
    user_ids = batch_data['user_ids']
    item_ids = batch_data['item_ids']
    
    # Create local node mapping for the batch
    # Get unique user and item IDs in this batch
    unique_users = torch.unique(user_ids)
    unique_items = torch.unique(item_ids)
    
    # Create mapping from global IDs to local batch indices
    user_mapping = {uid.item(): i for i, uid in enumerate(unique_users)}
    item_mapping = {iid.item(): i + len(unique_users) for i, iid in enumerate(unique_items)}
    
    # Map edge indices to local batch indices
    local_user_indices = torch.tensor([user_mapping[uid.item()] for uid in user_ids], dtype=torch.long)
    local_item_indices = torch.tensor([item_mapping[iid.item()] for iid in item_ids], dtype=torch.long)
    
    # Create edge_index: each edge connects a user to an item
    edge_index = torch.stack([local_user_indices, local_item_indices], dim=0)
    batch_data['edge_index'] = edge_index
    
    # Store the mapping information for the model to use
    batch_data['unique_users'] = unique_users
    batch_data['unique_items'] = unique_items
    
    return batch_data


def create_dataloaders(data_dir: str = "./data/processed", batch_size: int = 128, 
                      num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train/val/test"""
    # Load processed data
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
        
    train_tokens = torch.load(f"{data_dir}/train_tokens.pt",weights_only=False)
    val_tokens = torch.load(f"{data_dir}/val_tokens.pt",weights_only=False)
    test_tokens = torch.load(f"{data_dir}/test_tokens.pt",weights_only=False)
    
    # Get all unique items from all splits for proper negative sampling
    all_items = list(set([edge['item_id'] for edge in train_edges + val_edges + test_edges]))
    
    # Create datasets with shared item pool for negative sampling
    train_dataset = DynamicRecommendationDataset(train_edges, train_tokens, negative_sampling=True, all_items=all_items)
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    test_dataset = DynamicRecommendationDataset(test_edges, test_tokens, negative_sampling=True, all_items=all_items)
    
    # Create dataloaders with custom collate function
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, collate_fn=collate_fn)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Amazon Dataset Preprocessor')
    parser.add_argument('--datasets', nargs='+', default=['Beauty'], 
                       help='Dataset names to process (e.g., Beauty Toys_and_Games Sports_and_Outdoors)')
    parser.add_argument('--combine', action='store_true', 
                       help='Combine multiple datasets into one')
    parser.add_argument('--data_dir', default='./data', 
                       help='Data directory')
    parser.add_argument('--max_seq_length', type=int, default=128,
                       help='Maximum sequence length for text')
    parser.add_argument('--llm_model', default='t5-small',
                       help='LLM model name for tokenization')
    
    args = parser.parse_args()
    
    # Example usage
    preprocessor = AmazonDatasetPreprocessor(
        dataset_names=args.datasets,
        data_dir=args.data_dir,
        llm_model_name=args.llm_model,
        max_seq_length=args.max_seq_length,
        combine_datasets=args.combine
    )
    
    stats = preprocessor.process_dataset()

    print("Dataset Statistics:")
    print(json.dumps(stats, indent=2, default=str))
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=f"{args.data_dir}/processed"
    )
    print(f"Created dataloaders - Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")