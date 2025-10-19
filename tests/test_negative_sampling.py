#!/usr/bin/env python3

import pickle
import torch
from data_preprocess import DynamicRecommendationDataset

def test_negative_sampling():
    """测试负采样的物品池大小"""
    
    # 加载数据
    data_dir = "./data/processed"
    
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
        
    train_tokens = torch.load(f"{data_dir}/train_tokens.pt", weights_only=False)
    val_tokens = torch.load(f"{data_dir}/val_tokens.pt", weights_only=False)
    test_tokens = torch.load(f"{data_dir}/test_tokens.pt", weights_only=False)
    
    # 获取所有物品用于负采样
    all_items = list(set([edge['item_id'] for edge in train_edges + val_edges + test_edges]))
    
    # 创建数据集
    train_dataset = DynamicRecommendationDataset(train_edges, train_tokens, negative_sampling=True, all_items=all_items)
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    test_dataset = DynamicRecommendationDataset(test_edges, test_tokens, negative_sampling=True, all_items=all_items)
    
    print("=== 负采样物品池分析 ===")
    print(f"训练集物品数: {len(train_dataset.items)}")
    print(f"验证集物品数: {len(val_dataset.items)}")
    print(f"测试集物品数: {len(test_dataset.items)}")
    
    # 获取所有物品
    all_train_items = set([edge['item_id'] for edge in train_edges])
    all_val_items = set([edge['item_id'] for edge in val_edges])
    all_test_items = set([edge['item_id'] for edge in test_edges])
    all_items = all_train_items | all_val_items | all_test_items
    
    print(f"全部物品数: {len(all_items)}")
    print(f"验证集物品覆盖率: {len(all_val_items) / len(all_items):.2%}")
    print(f"测试集物品覆盖率: {len(all_test_items) / len(all_items):.2%}")
    
    # 测试负采样
    print("\n=== 测试负采样 ===")
    val_sample = val_dataset[0]
    if 'negative_samples' in val_sample:
        print(f"验证集负样本数: {len(val_sample['negative_samples'])}")
        neg_items = [neg['item_ids'].item() for neg in val_sample['negative_samples']]
        print(f"负样本物品: {neg_items}")
        
        # 检查负样本是否来自全部物品池
        all_item_set = set(all_items)
        neg_in_all_pool = [item in all_item_set for item in neg_items]
        print(f"负样本都来自全部物品池: {all(neg_in_all_pool)}")
        
        # 检查负样本是否有来自验证集之外的物品
        val_only_items = set([edge['item_id'] for edge in val_edges])
        neg_outside_val = [item not in val_only_items for item in neg_items]
        print(f"负样本中有来自验证集之外的物品: {any(neg_outside_val)}")
    else:
        print("没有找到负样本！")

if __name__ == "__main__":
    test_negative_sampling()