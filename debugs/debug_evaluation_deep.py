#!/usr/bin/env python3
"""
深度调试评估指标异常高的问题
分析负采样、数据分布和评估过程
"""

import pickle
import torch
import numpy as np
from data_preprocess import DynamicRecommendationDataset, collate_fn
from torch.utils.data import DataLoader
import json

def analyze_evaluation_data():
    """分析评估数据的详细情况"""
    print("=== 深度分析评估数据 ===")
    
    # 加载数据
    data_dir = "data/processed"
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    val_tokens = torch.load(f"{data_dir}/val_tokens.pt", weights_only=False)
    
    # 获取所有物品
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
    
    all_items = list(set([edge['item_id'] for edge in train_edges + val_edges + test_edges]))
    
    print(f"验证集边数: {len(val_edges)}")
    print(f"总物品数: {len(all_items)}")
    
    # 创建数据集
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    
    # 分析第一个batch
    batch = next(iter(val_loader))
    
    print(f"\n=== 第一个Batch分析 ===")
    print(f"Batch大小: {len(batch['user_ids'])}")
    print(f"用户ID范围: {batch['user_ids'].min().item()} - {batch['user_ids'].max().item()}")
    print(f"物品ID范围: {batch['item_ids'].min().item()} - {batch['item_ids'].max().item()}")
    print(f"标签分布: {torch.bincount(batch['labels'].long())}")
    
    # 分析正负样本比例
    positive_samples = (batch['labels'] == 1.0).sum().item()
    negative_samples = (batch['labels'] == 0.0).sum().item()
    print(f"正样本数: {positive_samples}")
    print(f"负样本数: {negative_samples}")
    print(f"正负样本比例: 1:{negative_samples/positive_samples:.2f}")
    
    # 分析用户-物品对
    user_item_pairs = set()
    for user_id, item_id in zip(batch['user_ids'].numpy(), batch['item_ids'].numpy()):
        user_item_pairs.add((user_id, item_id))
    
    print(f"唯一用户-物品对数: {len(user_item_pairs)}")
    
    # 检查是否有重复的用户-物品对但标签不同
    user_item_labels = {}
    for user_id, item_id, label in zip(batch['user_ids'].numpy(), batch['item_ids'].numpy(), batch['labels'].numpy()):
        key = (user_id, item_id)
        if key in user_item_labels:
            if user_item_labels[key] != label:
                print(f"警告: 用户-物品对 {key} 有不同标签: {user_item_labels[key]} vs {label}")
        else:
            user_item_labels[key] = label
    
    return batch

def analyze_negative_sampling_quality():
    """分析负采样质量"""
    print("\n=== 负采样质量分析 ===")
    
    # 加载数据
    data_dir = "data/processed"
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    val_tokens = torch.load(f"{data_dir}/val_tokens.pt", weights_only=False)
    
    # 获取所有物品
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
    
    all_items = list(set([edge['item_id'] for edge in train_edges + val_edges + test_edges]))
    
    # 创建验证集中的正样本集合
    val_positive_pairs = set()
    for edge in val_edges:
        val_positive_pairs.add((edge['user_id'], edge['item_id']))
    
    print(f"验证集正样本对数: {len(val_positive_pairs)}")
    
    # 创建数据集并检查负采样
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    
    # 手动检查几个样本的负采样
    print("\n检查前5个样本的负采样:")
    for i in range(min(5, len(val_dataset))):
        sample = val_dataset[i]
        user_id = sample['user_ids']
        positive_item = sample['item_ids']
        
        print(f"\n样本 {i}:")
        print(f"  用户: {user_id}, 正样本物品: {positive_item}")
        
        # 检查负样本 - 需要直接从数据集获取原始样本
        raw_sample = val_dataset.edges[i]
        print(f"  原始样本用户: {raw_sample['user_id']}, 物品: {raw_sample['item_id']}")
        
        # 由于collate_fn会处理负样本，我们需要检查数据集的负采样逻辑
        print(f"  数据集负采样设置: num_negatives={val_dataset.num_negatives}")

def analyze_data_leakage():
    """分析是否存在数据泄露"""
    print("\n=== 数据泄露分析 ===")
    
    data_dir = "data/processed"
    
    # 加载所有数据
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
    
    # 创建用户-物品对集合
    train_pairs = set((edge['user_id'], edge['item_id']) for edge in train_edges)
    val_pairs = set((edge['user_id'], edge['item_id']) for edge in val_edges)
    test_pairs = set((edge['user_id'], edge['item_id']) for edge in test_edges)
    
    print(f"训练集对数: {len(train_pairs)}")
    print(f"验证集对数: {len(val_pairs)}")
    print(f"测试集对数: {len(test_pairs)}")
    
    # 检查重叠
    train_val_overlap = train_pairs & val_pairs
    train_test_overlap = train_pairs & test_pairs
    val_test_overlap = val_pairs & test_pairs
    
    print(f"\n数据集重叠:")
    print(f"训练-验证重叠: {len(train_val_overlap)}")
    print(f"训练-测试重叠: {len(train_test_overlap)}")
    print(f"验证-测试重叠: {len(val_test_overlap)}")
    
    if len(train_val_overlap) > 0:
        print("警告: 训练集和验证集存在重叠!")
        print(f"重叠样本示例: {list(train_val_overlap)[:5]}")
    
    if len(val_test_overlap) > 0:
        print("警告: 验证集和测试集存在重叠!")
        print(f"重叠样本示例: {list(val_test_overlap)[:5]}")

def analyze_temporal_splits():
    """分析时间分割是否正确"""
    print("\n=== 时间分割分析 ===")
    
    data_dir = "data/processed"
    
    # 加载所有数据
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
    
    # 分析时间戳
    train_times = [edge['timestamp'] for edge in train_edges]
    val_times = [edge['timestamp'] for edge in val_edges]
    test_times = [edge['timestamp'] for edge in test_edges]
    
    print(f"训练集时间范围: {min(train_times)} - {max(train_times)}")
    print(f"验证集时间范围: {min(val_times)} - {max(val_times)}")
    print(f"测试集时间范围: {min(test_times)} - {max(test_times)}")
    
    # 检查时间顺序
    if max(train_times) > min(val_times):
        print("警告: 训练集最晚时间晚于验证集最早时间!")
    
    if max(val_times) > min(test_times):
        print("警告: 验证集最晚时间晚于测试集最早时间!")

def main():
    """主函数"""
    print("开始深度分析评估指标异常高的问题...")
    
    # 分析评估数据
    batch = analyze_evaluation_data()
    
    # 分析负采样质量
    analyze_negative_sampling_quality()
    
    # 分析数据泄露
    analyze_data_leakage()
    
    # 分析时间分割
    analyze_temporal_splits()
    
    print("\n=== 分析完成 ===")

if __name__ == "__main__":
    main()