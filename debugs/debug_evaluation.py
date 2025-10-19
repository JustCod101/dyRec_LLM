#!/usr/bin/env python3

import torch
import numpy as np
from data_preprocess import create_dataloaders
from train import MetricsCalculator

def debug_data_and_metrics():
    """Debug data loading and metric calculation"""
    
    # Load data
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir="data/processed", 
        batch_size=32,  # Smaller batch for debugging
        num_workers=0   # No multiprocessing for debugging
    )
    
    print(f"Loaded dataloaders - Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
    
    # Examine first batch
    print("\n=== Examining first validation batch ===")
    for i, batch_data in enumerate(val_loader):
        if i >= 1:  # Only look at first batch
            break
            
        print(f"Batch keys: {batch_data.keys()}")
        print(f"User IDs shape: {batch_data['user_ids'].shape}")
        print(f"Item IDs shape: {batch_data['item_ids'].shape}")
        print(f"Labels shape: {batch_data['labels'].shape}")
        
        # Check label distribution
        labels = batch_data['labels']
        print(f"Labels unique values: {torch.unique(labels)}")
        print(f"Positive labels: {(labels > 0.5).sum().item()}")
        print(f"Negative labels: {(labels <= 0.5).sum().item()}")
        
        # Check user-item distribution
        user_ids = batch_data['user_ids'].numpy()
        item_ids = batch_data['item_ids'].numpy()
        labels_np = labels.numpy()
        
        print(f"Unique users in batch: {len(np.unique(user_ids))}")
        print(f"Unique items in batch: {len(np.unique(item_ids))}")
        
        # Group by user to see distribution
        user_label_counts = {}
        for uid, label in zip(user_ids, labels_np):
            if uid not in user_label_counts:
                user_label_counts[uid] = {'pos': 0, 'neg': 0}
            if label > 0.5:
                user_label_counts[uid]['pos'] += 1
            else:
                user_label_counts[uid]['neg'] += 1
        
        print(f"\nUser-label distribution (first 5 users):")
        for i, (uid, counts) in enumerate(list(user_label_counts.items())[:5]):
            print(f"User {uid}: {counts['pos']} positive, {counts['neg']} negative")
        
        # Test metric calculation with this batch
        print(f"\n=== Testing metric calculation ===")
        
        # Create dummy predictions (random scores)
        predictions = torch.randn_like(labels)
        
        # Group by user for ranking metrics
        user_predictions = {}
        user_targets = {}
        
        for user_id, item_id, pred_score, target_score in zip(user_ids, item_ids, predictions.numpy(), labels_np):
            if user_id not in user_predictions:
                user_predictions[user_id] = {}
                user_targets[user_id] = {}
            user_predictions[user_id][item_id] = pred_score
            user_targets[user_id][item_id] = target_score
        
        print(f"Users with multiple items for ranking:")
        valid_users = 0
        for user_id in user_predictions:
            if len(user_predictions[user_id]) > 1:
                valid_users += 1
                if valid_users <= 3:  # Show first 3 users
                    items = list(user_predictions[user_id].keys())
                    preds = [user_predictions[user_id][item] for item in items]
                    targets = [user_targets[user_id][item] for item in items]
                    print(f"  User {user_id}: {len(items)} items")
                    print(f"    Predictions: {[f'{p:.3f}' for p in preds]}")
                    print(f"    Targets: {targets}")
        
        print(f"Total users with >1 item: {valid_users}")
        
        # Calculate metrics if we have valid users
        if valid_users > 0:
            # Convert to matrices for ranking metrics
            pred_matrices = []
            target_matrices = []
            
            for user_id in user_predictions:
                if len(user_predictions[user_id]) > 1:
                    item_ids_user = list(user_predictions[user_id].keys())
                    pred_scores = [user_predictions[user_id][item_id] for item_id in item_ids_user]
                    target_scores = [user_targets[user_id][item_id] for item_id in item_ids_user]
                    
                    pred_matrices.append(pred_scores)
                    target_matrices.append(target_scores)
            
            if len(pred_matrices) > 0:
                # Pad matrices
                max_items = max(len(pred) for pred in pred_matrices)
                
                padded_pred_matrix = np.zeros((len(pred_matrices), max_items))
                padded_target_matrix = np.zeros((len(target_matrices), max_items))
                
                for i, (pred, target) in enumerate(zip(pred_matrices, target_matrices)):
                    padded_pred_matrix[i, :len(pred)] = pred
                    padded_target_matrix[i, :len(target)] = target
                
                print(f"\nPadded matrices shape: {padded_pred_matrix.shape}")
                print(f"Max items per user: {max_items}")
                
                # Calculate metrics
                metrics_calc = MetricsCalculator()
                k_recall = min(20, max_items)
                k_ndcg = min(100, max_items)
                
                recall = metrics_calc.recall_at_k(padded_pred_matrix, padded_target_matrix, k=k_recall)
                ndcg = metrics_calc.ndcg_at_k(padded_pred_matrix, padded_target_matrix, k=k_ndcg)
                
                print(f"Recall@{k_recall}: {recall:.4f}")
                print(f"NDCG@{k_ndcg}: {ndcg:.4f}")
        
        break

if __name__ == "__main__":
    debug_data_and_metrics()