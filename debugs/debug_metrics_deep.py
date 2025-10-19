#!/usr/bin/env python3
"""
深度调试脚本：分析为什么评估指标异常高
"""

import json
import torch
import numpy as np
import pickle
from torch.utils.data import DataLoader
from data_preprocess import DynamicRecommendationDataset, create_dataloaders
from models.dyrec_llm import DyRecLLM
from sklearn.metrics import roc_auc_score

def load_config_and_stats():
    """加载配置和数据集统计信息"""
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    with open('data/dataset_stats.json', 'r') as f:
        dataset_stats = json.load(f)
    
    return config, dataset_stats

def load_processed_data():
    """加载处理后的数据"""
    data_dir = "./data/processed"
    
    # 加载边数据
    with open(f"{data_dir}/train_edges.pkl", 'rb') as f:
        train_edges = pickle.load(f)
    with open(f"{data_dir}/val_edges.pkl", 'rb') as f:
        val_edges = pickle.load(f)
    with open(f"{data_dir}/test_edges.pkl", 'rb') as f:
        test_edges = pickle.load(f)
        
    # 加载token数据
    train_tokens = torch.load(f"{data_dir}/train_tokens.pt", weights_only=False)
    val_tokens = torch.load(f"{data_dir}/val_tokens.pt", weights_only=False)
    test_tokens = torch.load(f"{data_dir}/test_tokens.pt", weights_only=False)
    
    return train_edges, val_edges, test_edges, train_tokens, val_tokens, test_tokens

def analyze_dataset_construction():
    """分析数据集构建过程"""
    print("=== 数据集构建分析 ===")
    
    # 加载原始数据
    train_edges, val_edges, test_edges, train_tokens, val_tokens, test_tokens = load_processed_data()
    
    print(f"训练边数: {len(train_edges)}")
    print(f"验证边数: {len(val_edges)}")
    print(f"测试边数: {len(test_edges)}")
    
    # 分析验证集和测试集的构建
    print("\n=== 验证集分析 ===")
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True)
    print(f"验证集大小: {len(val_dataset)}")
    
    # 检查前几个样本
    for i in range(min(10, len(val_dataset))):
        sample = val_dataset[i]
        print(f"样本 {i}: 用户={sample['user_ids'].item()}, 物品={sample['item_ids'].item()}, 标签={sample['labels'].item()}")
        if 'negative_samples' in sample:
            print(f"  负样本数: {len(sample['negative_samples'])}")
    
    print("\n=== 测试集分析 ===")
    test_dataset = DynamicRecommendationDataset(test_edges, test_tokens, negative_sampling=True)
    print(f"测试集大小: {len(test_dataset)}")
    
    # 检查前几个样本
    for i in range(min(10, len(test_dataset))):
        sample = test_dataset[i]
        print(f"样本 {i}: 用户={sample['user_ids'].item()}, 物品={sample['item_ids'].item()}, 标签={sample['labels'].item()}")
        if 'negative_samples' in sample:
            print(f"  负样本数: {len(sample['negative_samples'])}")
    
    return val_dataset, test_dataset

def analyze_batch_composition(dataset, dataset_name, num_batches=5):
    """分析批次组成"""
    print(f"\n=== {dataset_name} 批次组成分析 ===")
    
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
    
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
            
        labels = batch['labels'].numpy()
        user_ids = batch['user_ids'].numpy()
        item_ids = batch['item_ids'].numpy()
        
        print(f"\n批次 {batch_idx}:")
        print(f"  批次大小: {len(labels)}")
        print(f"  正样本数: {np.sum(labels == 1)}")
        print(f"  负样本数: {np.sum(labels == 0)}")
        print(f"  唯一用户数: {len(np.unique(user_ids))}")
        print(f"  唯一物品数: {len(np.unique(item_ids))}")
        
        # 分析每个用户的样本分布
        unique_users = np.unique(user_ids)
        print(f"  前5个用户的样本分布:")
        for user in unique_users[:5]:
            user_mask = user_ids == user
            user_labels = labels[user_mask]
            user_items = item_ids[user_mask]
            print(f"    用户 {user}: {len(user_labels)} 样本 (正:{np.sum(user_labels==1)}, 负:{np.sum(user_labels==0)})")
            print(f"      物品: {user_items}")

def analyze_model_predictions_detailed():
    """详细分析模型预测"""
    print("\n=== 模型预测详细分析 ===")
    
    # 加载配置和模型
    config, dataset_stats = load_config_and_stats()
    
    # 创建模型
    model = DyRecLLM(
        num_users=dataset_stats['num_users'],
        num_items=dataset_stats['num_items'],
        llm_model_name=config.get('llm_model_name', 't5-small'),
        hidden_dim=config.get('hidden_dim', 128),
        tgn_layers=config.get('tgn_layers', 2),
        fusion_layers=config.get('fusion_layers', 2),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.1),
        freeze_llm=config.get('freeze_llm', True),
        fusion_strategy=config.get('fusion_strategy', 'attention'),
        temporal_attention=config.get('temporal_attention', True),
        adaptive_fusion=config.get('adaptive_fusion', True)
    )
    
    # 加载最佳模型权重
    try:
        model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))
        print("成功加载最佳模型权重")
    except:
        print("警告: 无法加载模型权重，使用随机初始化的模型")
    
    model.eval()
    
    # 加载测试数据
    _, val_edges, test_edges, _, val_tokens, test_tokens = load_processed_data()
    test_dataset = DynamicRecommendationDataset(test_edges, test_tokens, negative_sampling=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    all_predictions = []
    all_labels = []
    all_user_ids = []
    all_item_ids = []
    
    print("开始模型预测...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx >= 10:  # 只分析前10个批次
                break
                
            outputs = model(batch)
            predictions = outputs['scores'].numpy()
            labels = batch['labels'].numpy()
            user_ids = batch['user_ids'].numpy()
            item_ids = batch['item_ids'].numpy()
            
            all_predictions.extend(predictions)
            all_labels.extend(labels)
            all_user_ids.extend(user_ids)
            all_item_ids.extend(item_ids)
            
            print(f"批次 {batch_idx}: 预测范围 [{predictions.min():.4f}, {predictions.max():.4f}]")
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_user_ids = np.array(all_user_ids)
    all_item_ids = np.array(all_item_ids)
    
    print(f"\n总体预测统计:")
    print(f"  预测范围: [{all_predictions.min():.4f}, {all_predictions.max():.4f}]")
    print(f"  预测均值: {all_predictions.mean():.4f}")
    print(f"  预测标准差: {all_predictions.std():.4f}")
    
    # 分析正负样本的预测分布
    pos_predictions = all_predictions[all_labels == 1]
    neg_predictions = all_predictions[all_labels == 0]
    
    print(f"\n正样本预测:")
    print(f"  数量: {len(pos_predictions)}")
    print(f"  均值: {pos_predictions.mean():.4f}")
    print(f"  标准差: {pos_predictions.std():.4f}")
    print(f"  范围: [{pos_predictions.min():.4f}, {pos_predictions.max():.4f}]")
    
    print(f"\n负样本预测:")
    print(f"  数量: {len(neg_predictions)}")
    print(f"  均值: {neg_predictions.mean():.4f}")
    print(f"  标准差: {neg_predictions.std():.4f}")
    print(f"  范围: [{neg_predictions.min():.4f}, {neg_predictions.max():.4f}]")
    
    # 计算AUC
    try:
        auc = roc_auc_score(all_labels, all_predictions)
        print(f"\n计算的AUC: {auc:.4f}")
    except Exception as e:
        print(f"\nAUC计算失败: {e}")
    
    # 分析用户级别的预测
    print(f"\n用户级别分析:")
    unique_users = np.unique(all_user_ids)
    user_recalls = []
    
    for user in unique_users[:10]:  # 分析前10个用户
        user_mask = all_user_ids == user
        user_predictions = all_predictions[user_mask]
        user_labels = all_labels[user_mask]
        user_items = all_item_ids[user_mask]
        
        # 按预测分数排序
        sorted_indices = np.argsort(user_predictions)[::-1]
        sorted_labels = user_labels[sorted_indices]
        sorted_items = user_items[sorted_indices]
        sorted_predictions = user_predictions[sorted_indices]
        
        # 计算Recall@k
        k = min(20, len(sorted_labels))
        if k > 0:
            recall_at_k = np.sum(sorted_labels[:k]) / max(1, np.sum(user_labels))
            user_recalls.append(recall_at_k)
            
            print(f"  用户 {user}: {len(user_labels)} 样本, Recall@{k}: {recall_at_k:.4f}")
            print(f"    正样本数: {np.sum(user_labels)}")
            print(f"    预测范围: [{user_predictions.min():.4f}, {user_predictions.max():.4f}]")
            print(f"    前5个预测: {sorted_predictions[:5]}")
            print(f"    前5个标签: {sorted_labels[:5]}")
    
    print(f"\n平均用户Recall@20: {np.mean(user_recalls):.4f}")
    
    return all_predictions, all_labels, all_user_ids

def check_evaluation_logic():
    """检查评估逻辑"""
    print("\n=== 评估逻辑检查 ===")
    
    # 检查train.py中的评估函数
    print("检查train.py中的评估逻辑...")
    
    # 模拟一些预测和标签来测试评估逻辑
    print("\n模拟评估测试:")
    
    # 创建一些测试数据
    test_predictions = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    test_labels = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    
    # 计算AUC
    auc = roc_auc_score(test_labels, test_predictions)
    print(f"测试AUC (应该 < 1.0): {auc:.4f}")
    
    # 模拟完美分离的情况
    perfect_predictions = np.array([0.9, 0.8, 0.1, 0.05, 0.01, 0.005])
    perfect_labels = np.array([1, 1, 0, 0, 0, 0])
    perfect_auc = roc_auc_score(perfect_labels, perfect_predictions)
    print(f"完美分离AUC (应该 = 1.0): {perfect_auc:.4f}")

def main():
    """主函数"""
    print("开始深度调试分析...")
    
    # 1. 分析数据集构建
    val_dataset, test_dataset = analyze_dataset_construction()
    
    # 2. 分析批次组成
    analyze_batch_composition(val_dataset, "验证集")
    analyze_batch_composition(test_dataset, "测试集")
    
    # 3. 检查评估逻辑
    check_evaluation_logic()
    
    # 4. 分析模型预测
    try:
        predictions, labels, user_ids = analyze_model_predictions_detailed()
    except Exception as e:
        print(f"模型预测分析失败: {e}")
    
    print("\n=== 调试分析完成 ===")

if __name__ == "__main__":
    main()