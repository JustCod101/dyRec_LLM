#!/usr/bin/env python3
"""
Amazon数据集下载脚本
支持下载多个Amazon产品类别的5-core数据集
"""

import os
import requests
import gzip
import json
from pathlib import Path
from tqdm import tqdm
import argparse

# Amazon数据集URL映射 (2018版本)
# 注意：这些是较大的数据集，需要通过表单申请下载权限
# 这里提供的是公开可用的小规模数据集链接
AMAZON_DATASETS = {
    'Beauty': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz',
    'Toys_and_Games': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz',
    'Sports_and_Outdoors': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Sports_and_Outdoors_5.json.gz',
    'Musical_Instruments': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Musical_Instruments_5.json.gz',
    'Grocery_and_Gourmet_Food': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Grocery_and_Gourmet_Food_5.json.gz',
    'Electronics': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Electronics_5.json.gz',
    'Clothing_Shoes_and_Jewelry': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Clothing_Shoes_and_Jewelry_5.json.gz',
    'Home_and_Kitchen': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Home_and_Kitchen_5.json.gz',
    'Automotive': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Automotive_5.json.gz',
    'Health_and_Personal_Care': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Health_and_Personal_Care_5.json.gz',
    'Video_Games': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Video_Games_5.json.gz',
    'Tools_and_Home_Improvement': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Tools_and_Home_Improvement_5.json.gz',
    'Pet_Supplies': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Pet_Supplies_5.json.gz',
    'Office_Products': 'http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Office_Products_5.json.gz'
}

def download_file(url, filepath, chunk_size=8192):
    """下载文件并显示进度条"""
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as file, tqdm(
            desc=f"下载 {filepath.name}",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    file.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"✅ 成功下载: {filepath}")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"❌ 下载失败 {filepath}: {e}")
        return False
    except Exception as e:
        print(f"❌ 未知错误 {filepath}: {e}")
        return False

def verify_dataset(filepath):
    """验证下载的数据集文件"""
    try:
        with gzip.open(filepath, 'rt', encoding='utf-8') as f:
            # 读取前几行验证格式
            count = 0
            for line in f:
                if count >= 5:  # 只验证前5行
                    break
                data = json.loads(line.strip())
                # 验证必要字段
                required_fields = ['reviewerID', 'asin', 'overall', 'reviewText', 'unixReviewTime']
                if not all(field in data for field in required_fields):
                    print(f"⚠️  数据格式警告: {filepath} 缺少必要字段")
                    return False
                count += 1
        
        print(f"✅ 数据验证通过: {filepath}")
        return True
        
    except Exception as e:
        print(f"❌ 数据验证失败 {filepath}: {e}")
        return False

def get_dataset_stats(filepath):
    """获取数据集统计信息"""
    try:
        with gzip.open(filepath, 'rt', encoding='utf-8') as f:
            count = 0
            users = set()
            items = set()
            
            for line in f:
                data = json.loads(line.strip())
                users.add(data['reviewerID'])
                items.add(data['asin'])
                count += 1
                
                # 每10000行显示一次进度
                if count % 10000 == 0:
                    print(f"  处理了 {count} 条评论...")
        
        stats = {
            'reviews': count,
            'users': len(users),
            'items': len(items),
            'sparsity': 1 - (count / (len(users) * len(items)))
        }
        
        print(f"📊 {filepath.name} 统计信息:")
        print(f"   评论数: {stats['reviews']:,}")
        print(f"   用户数: {stats['users']:,}")
        print(f"   商品数: {stats['items']:,}")
        print(f"   稀疏度: {stats['sparsity']:.4f}")
        
        return stats
        
    except Exception as e:
        print(f"❌ 统计信息获取失败 {filepath}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='下载Amazon数据集')
    parser.add_argument('--categories', nargs='+', 
                       choices=list(AMAZON_DATASETS.keys()) + ['all'],
                       default=['all'],
                       help='要下载的数据集类别')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='数据存储目录')
    parser.add_argument('--verify', action='store_true',
                       help='验证下载的数据集')
    parser.add_argument('--stats', action='store_true',
                       help='显示数据集统计信息')
    
    args = parser.parse_args()
    
    # 创建数据目录
    data_dir = Path(args.data_dir)
    data_dir.mkdir(exist_ok=True)
    
    # 确定要下载的类别
    if 'all' in args.categories:
        categories_to_download = list(AMAZON_DATASETS.keys())
    else:
        categories_to_download = args.categories
    
    print(f"🚀 开始下载 {len(categories_to_download)} 个Amazon数据集...")
    print(f"📁 数据将保存到: {data_dir.absolute()}")
    
    downloaded_files = []
    failed_downloads = []
    
    for category in categories_to_download:
        if category not in AMAZON_DATASETS:
            print(f"⚠️  未知类别: {category}")
            continue
            
        url = AMAZON_DATASETS[category]
        filename = f"reviews_{category}_5.json.gz"
        filepath = data_dir / filename
        
        print(f"\n📦 下载 {category} 数据集...")
        
        # 检查文件是否已存在
        if filepath.exists():
            print(f"⚠️  文件已存在: {filepath}")
            user_input = input("是否重新下载? (y/N): ").lower()
            if user_input != 'y':
                downloaded_files.append(filepath)
                continue
        
        # 下载文件
        if download_file(url, filepath):
            downloaded_files.append(filepath)
        else:
            failed_downloads.append(category)
    
    # 验证下载的文件
    if args.verify and downloaded_files:
        print(f"\n🔍 验证 {len(downloaded_files)} 个数据集...")
        for filepath in downloaded_files:
            verify_dataset(filepath)
    
    # 显示统计信息
    if args.stats and downloaded_files:
        print(f"\n📊 生成 {len(downloaded_files)} 个数据集的统计信息...")
        all_stats = {}
        for filepath in downloaded_files:
            category = filepath.stem.replace('reviews_', '').replace('_5', '')
            stats = get_dataset_stats(filepath)
            if stats:
                all_stats[category] = stats
        
        # 保存统计信息
        stats_file = data_dir / 'dataset_stats.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(all_stats, f, indent=2, ensure_ascii=False)
        print(f"📄 统计信息已保存到: {stats_file}")
    
    # 总结
    print(f"\n✅ 下载完成!")
    print(f"   成功: {len(downloaded_files)} 个数据集")
    if failed_downloads:
        print(f"   失败: {len(failed_downloads)} 个数据集: {failed_downloads}")
    
    print(f"\n📁 下载的文件:")
    for filepath in downloaded_files:
        file_size = filepath.stat().st_size / (1024 * 1024)  # MB
        print(f"   {filepath.name} ({file_size:.1f} MB)")

if __name__ == "__main__":
    main()