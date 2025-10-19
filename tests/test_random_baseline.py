#!/usr/bin/env python3
"""
测试随机基线模型在当前数据分布下的表现
验证评估指标的合理性
"""

import pickle
import torch
import numpy as np
from data_preprocess import DynamicRecommendationDataset, collate_fn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from tqdm import tqdm

class RandomModel:
    """随机预测模型"""
    def __init__(self):
        pass
    
    def predict(self, batch_size):
        """返回随机预测分数"""
        return torch.rand(batch_size)

def calculate_metrics(predictions, targets):
    """计算评估指标"""
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # AUC
    auc_score = roc_auc_score(targets, predictions)
    
    # PR-AUC
    precision, recall, _ = precision_recall_curve(targets, predictions)
    pr_auc = auc(recall, precision)
    
    return auc_score, pr_auc

def calculate_ranking_metrics(user_predictions, user_targets, k_recall=20, k_ndcg=100):
    """计算排序指标"""
    recall_scores = []
    ndcg_scores = []
    
    for user_id in user_predictions:
        if len(user_predictions[user_id]) <= 1:
            continue
            
        # 获取该用户的预测和目标
        items = list(user_predictions[user_id].keys())
        pred_scores = np.array([user_predictions[user_id][item] for item in items])
        target_scores = np.array([user_targets[user_id][item] for item in items])
        
        # 按预测分数排序
        sorted_indices = np.argsort(pred_scores)[::-1]
        sorted_targets = target_scores[sorted_indices]
        
        # Recall@K - 调整K值使其有意义
        num_items = len(sorted_targets)
        k_recall_actual = min(k_recall, max(1, num_items - 1))  # 至少1，最多num_items-1
        if k_recall_actual > 0:
            relevant_items = np.sum(target_scores)
            if relevant_items > 0:
                recall_at_k = np.sum(sorted_targets[:k_recall_actual]) / relevant_items
                recall_scores.append(recall_at_k)
        
        # NDCG@K - 调整K值使其有意义
        k_ndcg_actual = min(k_ndcg, max(1, num_items - 1))  # 至少1，最多num_items-1
        if k_ndcg_actual > 0:
            # DCG
            dcg = 0
            for i in range(k_ndcg_actual):
                dcg += sorted_targets[i] / np.log2(i + 2)
            
            # IDCG
            ideal_targets = np.sort(target_scores)[::-1]
            idcg = 0
            for i in range(k_ndcg_actual):
                idcg += ideal_targets[i] / np.log2(i + 2)
            
            if idcg > 0:
                ndcg = dcg / idcg
                ndcg_scores.append(ndcg)
    
    avg_recall = np.mean(recall_scores) if recall_scores else 0.0
    avg_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0.0
    
    return avg_recall, avg_ndcg

def test_random_baseline():
    """测试随机基线模型"""
    print("=== 测试随机基线模型 ===")
    
    # 加载验证数据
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
    
    # 创建数据集和数据加载器
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, collate_fn=collate_fn)
    
    # 创建随机模型
    random_model = RandomModel()
    
    # 收集预测和目标
    all_predictions = []
    all_targets = []
    user_predictions = {}
    user_targets = {}
    
    print("运行随机预测...")
    for batch_data in tqdm(val_loader, desc="评估随机模型"):
        batch_size = len(batch_data['user_ids'])
        
        # 随机预测
        predictions = random_model.predict(batch_size).numpy()
        targets = batch_data['labels'].numpy()
        
        # 收集所有预测和目标
        all_predictions.extend(predictions)
        all_targets.extend(targets)
        
        # 按用户分组
        user_ids = batch_data['user_ids'].numpy()
        item_ids = batch_data['item_ids'].numpy()
        
        for user_id, item_id, pred_score, target_score in zip(user_ids, item_ids, predictions, targets):
            if user_id not in user_predictions:
                user_predictions[user_id] = {}
                user_targets[user_id] = {}
            user_predictions[user_id][item_id] = pred_score
            user_targets[user_id][item_id] = target_score
    
    # 计算基本指标
    auc_score, pr_auc = calculate_metrics(all_predictions, all_targets)
    
    # 计算排序指标
    recall_20, ndcg_100 = calculate_ranking_metrics(user_predictions, user_targets)
    
    print(f"\n=== 随机基线结果 ===")
    print(f"AUC: {auc_score:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Recall@20: {recall_20:.4f}")
    print(f"NDCG@100: {ndcg_100:.4f}")
    
    # 分析数据分布
    positive_ratio = np.mean(all_targets)
    print(f"\n=== 数据分布分析 ===")
    print(f"正样本比例: {positive_ratio:.4f}")
    print(f"负样本比例: {1-positive_ratio:.4f}")
    print(f"总样本数: {len(all_targets)}")
    
    # 理论期望值
    print(f"\n=== 理论分析 ===")
    print(f"随机模型理论AUC: ~0.5000")
    print(f"随机模型理论PR-AUC: ~{positive_ratio:.4f} (等于正样本比例)")
    
    return auc_score, pr_auc, recall_20, ndcg_100

def test_perfect_model():
    """测试完美模型的表现"""
    print("\n=== 测试完美模型 ===")
    
    # 加载验证数据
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
    
    # 创建数据集和数据加载器
    val_dataset = DynamicRecommendationDataset(val_edges, val_tokens, negative_sampling=True, all_items=all_items)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, collate_fn=collate_fn)
    
    # 收集预测和目标
    all_predictions = []
    all_targets = []
    user_predictions = {}
    user_targets = {}
    
    print("运行完美预测...")
    for batch_data in tqdm(val_loader, desc="评估完美模型"):
        # 完美预测 = 目标值
        predictions = batch_data['labels'].numpy()
        targets = batch_data['labels'].numpy()
        
        # 收集所有预测和目标
        all_predictions.extend(predictions)
        all_targets.extend(targets)
        
        # 按用户分组
        user_ids = batch_data['user_ids'].numpy()
        item_ids = batch_data['item_ids'].numpy()
        
        for user_id, item_id, pred_score, target_score in zip(user_ids, item_ids, predictions, targets):
            if user_id not in user_predictions:
                user_predictions[user_id] = {}
                user_targets[user_id] = {}
            user_predictions[user_id][item_id] = pred_score
            user_targets[user_id][item_id] = target_score
    
    # 计算基本指标
    auc_score, pr_auc = calculate_metrics(all_predictions, all_targets)
    
    # 计算排序指标
    recall_20, ndcg_100 = calculate_ranking_metrics(user_predictions, user_targets)
    
    print(f"\n=== 完美模型结果 ===")
    print(f"AUC: {auc_score:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"Recall@20: {recall_20:.4f}")
    print(f"NDCG@100: {ndcg_100:.4f}")
    
    return auc_score, pr_auc, recall_20, ndcg_100

def main():
    """主函数"""
    print("开始基线模型测试...")
    
    # 测试随机模型
    random_results = test_random_baseline()
    
    # 测试完美模型
    perfect_results = test_perfect_model()
    
    print(f"\n=== 总结 ===")
    print(f"随机模型: AUC={random_results[0]:.4f}, PR-AUC={random_results[1]:.4f}, Recall@20={random_results[2]:.4f}, NDCG@100={random_results[3]:.4f}")
    print(f"完美模型: AUC={perfect_results[0]:.4f}, PR-AUC={perfect_results[1]:.4f}, Recall@20={perfect_results[2]:.4f}, NDCG@100={perfect_results[3]:.4f}")

if __name__ == "__main__":
    main()