#!/usr/bin/env python3

import torch
import numpy as np
from data_preprocess import create_dataloaders
from models.dyrec_llm import DyRecLLM
import json

def analyze_training_data():
    """分析训练数据的详细情况"""
    print("=== 分析训练数据 ===")
    
    # 加载数据
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir="data/processed", batch_size=32
    )
    
    print(f"数据加载器大小 - 训练: {len(train_loader)}, 验证: {len(val_loader)}, 测试: {len(test_loader)}")
    
    # 分析验证集的几个批次
    print("\n=== 验证集批次分析 ===")
    for i, batch in enumerate(val_loader):
        if i >= 3:  # 只分析前3个批次
            break
            
        print(f"\n批次 {i+1}:")
        print(f"  用户数: {len(batch['unique_users'])}")
        print(f"  物品数: {len(batch['unique_items'])}")
        print(f"  总样本数: {len(batch['labels'])}")
        
        # 分析标签分布
        labels = batch['labels'].numpy()
        pos_count = np.sum(labels == 1.0)
        neg_count = np.sum(labels == 0.0)
        print(f"  正样本: {pos_count}, 负样本: {neg_count}")
        
        # 分析每个用户的样本分布
        user_ids = batch['user_ids'].numpy()
        unique_users = np.unique(user_ids)
        
        user_sample_counts = []
        for user_id in unique_users[:5]:  # 只显示前5个用户
            user_mask = user_ids == user_id
            user_labels = labels[user_mask]
            pos_for_user = np.sum(user_labels == 1.0)
            neg_for_user = np.sum(user_labels == 0.0)
            user_sample_counts.append((user_id, pos_for_user, neg_for_user))
            
        print(f"  前5个用户的样本分布:")
        for user_id, pos, neg in user_sample_counts:
            print(f"    用户 {user_id}: {pos} 正样本, {neg} 负样本")

def analyze_model_predictions():
    """分析模型预测情况"""
    print("\n=== 分析模型预测 ===")
    
    # 加载配置
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    # 加载数据集统计信息
    with open('data/processed/dataset_stats.json', 'r') as f:
        dataset_stats = json.load(f)
    
    num_users = dataset_stats['num_users']
    num_items = dataset_stats['num_items']
    
    print(f"数据集信息: {num_users} 用户, {num_items} 物品")
    
    # 创建模型 - 只传递模型构造函数需要的参数
    model_params = {
        'num_users': num_users,
        'num_items': num_items,
        'llm_model_name': config.get('llm_model_name', 't5-small'),
        'hidden_dim': config.get('hidden_dim', 256),
        'tgn_layers': config.get('tgn_layers', 2),
        'fusion_layers': config.get('fusion_layers', 2),
        'num_heads': config.get('num_heads', 8),
        'dropout': config.get('dropout', 0.1),
        'freeze_llm': config.get('freeze_llm', True),
        'fusion_strategy': config.get('fusion_strategy', 'cross_attention'),
        'use_temporal_attention': config.get('use_temporal_attention', True),
        'use_adaptive_fusion': config.get('use_adaptive_fusion', False)
    }
    
    model = DyRecLLM(**model_params)
    
    # 加载数据
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir="data/processed", batch_size=32
    )
    
    # 分析一个验证批次的预测
    model.eval()
    with torch.no_grad():
        batch = next(iter(val_loader))
        
        # 获取模型预测
        outputs = model(batch)
        predictions = outputs['scores'].numpy()
        labels = batch['labels'].numpy()
        user_ids = batch['user_ids'].numpy()
        
        print(f"预测值范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
        print(f"预测值均值: {predictions.mean():.4f}")
        print(f"预测值标准差: {predictions.std():.4f}")
        
        # 分析正负样本的预测分布
        pos_mask = labels == 1.0
        neg_mask = labels == 0.0
        
        pos_preds = predictions[pos_mask]
        neg_preds = predictions[neg_mask]
        
        print(f"\n正样本预测:")
        print(f"  数量: {len(pos_preds)}")
        print(f"  均值: {pos_preds.mean():.4f}")
        print(f"  标准差: {pos_preds.std():.4f}")
        print(f"  范围: [{pos_preds.min():.4f}, {pos_preds.max():.4f}]")
        
        print(f"\n负样本预测:")
        print(f"  数量: {len(neg_preds)}")
        print(f"  均值: {neg_preds.mean():.4f}")
        print(f"  标准差: {neg_preds.std():.4f}")
        print(f"  范围: [{neg_preds.min():.4f}, {neg_preds.max():.4f}]")
        
        # 计算简单的分类准确率
        pred_binary = (predictions > 0.5).astype(float)
        accuracy = np.mean(pred_binary == labels)
        print(f"\n分类准确率 (阈值=0.5): {accuracy:.4f}")
        
        # 分析用户级别的预测
        unique_users = np.unique(user_ids)
        print(f"\n用户级别分析 (前5个用户):")
        
        for user_id in unique_users[:5]:
            user_mask = user_ids == user_id
            user_preds = predictions[user_mask]
            user_labels = labels[user_mask]
            
            # 排序预测值
            sorted_indices = np.argsort(user_preds)[::-1]  # 降序
            sorted_preds = user_preds[sorted_indices]
            sorted_labels = user_labels[sorted_indices]
            
            print(f"  用户 {user_id}:")
            print(f"    预测值 (排序): {[f'{p:.3f}' for p in sorted_preds]}")
            print(f"    真实标签: {sorted_labels.astype(int).tolist()}")
            
            # 计算该用户的recall@k
            pos_count = np.sum(sorted_labels == 1.0)
            if pos_count > 0:
                recall_at_1 = np.sum(sorted_labels[:1] == 1.0) / pos_count
                recall_at_3 = np.sum(sorted_labels[:3] == 1.0) / pos_count
                print(f"    Recall@1: {recall_at_1:.3f}, Recall@3: {recall_at_3:.3f}")

if __name__ == "__main__":
    analyze_training_data()
    analyze_model_predictions()