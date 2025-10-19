# DyRec-LLM: Dynamic Recommendation with Large Language Models

## 项目简介

DyRec-LLM是一个结合了时序图神经网络(TGN)和大语言模型(LLM)的动态推荐系统。该系统能够捕捉用户行为的时序特征，同时利用LLM的语义理解能力来提升推荐效果。

## 主要特性

- **时序图建模**: 使用TGN捕捉用户-物品交互的时序动态
- **语义增强**: 集成T5模型进行文本语义编码
- **多模态融合**: 结合图结构信息和文本语义信息
- **动态推荐**: 支持实时更新的推荐系统

## 项目结构

```
dyRec_LLM/
├── models/                 # 模型定义
│   ├── dyrec_llm.py       # 主模型
│   ├── tgn.py             # 时序图网络
│   ├── llm_encoder.py     # LLM编码器
│   └── fusion.py          # 融合模块
├── data/                  # 数据目录
│   ├── processed/         # 预处理后的数据
│   └── *.json.gz         # 原始数据集
├── debugs/                # 调试脚本
├── tests/                 # 测试文件
├── results/               # 实验结果
├── logs/                  # 训练日志
├── checkpoints/           # 模型检查点
├── data_preprocess.py     # 数据预处理
├── train.py              # 训练脚本
├── ablation.py           # 消融实验
└── config.json           # 配置文件
```

## 环境要求

### Python版本
- Python 3.10+

### 主要依赖
```
torch>=1.12.0
torch-geometric>=2.2.0
transformers>=4.20.0
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0
matplotlib>=3.5.0
seaborn>=0.11.0
tqdm>=4.64.0
tensorboard>=2.9.0
wandb>=0.13.0
networkx>=2.8.0
scipy>=1.9.0
plotly>=5.10.0
jupyter>=1.0.0
ipykernel>=6.15.0
```

## 安装指南

1. **克隆项目**
```bash
git clone <repository-url>
cd dyRec_LLM
```

2. **创建虚拟环境**
```bash
conda create -n dyrec python=3.10
conda activate dyrec
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

或使用conda:
```bash
conda env create -f environment.yml
conda activate dyrec
```

## 快速开始

### 1. 数据预处理

```bash
python data_preprocess.py --config config.json
```

### 2. 模型训练

```bash
python train.py --config config.json
```

### 3. 消融实验

```bash
python ablation.py --config config.json --quick_eval
```

## 配置说明

主要配置文件为`config.json`，包含以下关键参数：

```json
{
  "dataset": "Beauty",
  "model": {
    "hidden_dim": 128,
    "num_heads": 8,
    "num_layers": 2,
    "dropout": 0.1
  },
  "training": {
    "batch_size": 32,
    "learning_rate": 0.001,
    "num_epochs": 50,
    "early_stopping_patience": 10
  },
  "llm": {
    "model_name": "t5-small",
    "max_length": 512
  }
}
```

## 数据集

项目支持Amazon产品评论数据集，包括：
- Beauty
- Automotive
- Grocery and Gourmet Food
- Health and Personal Care
- Musical Instruments
- Sports and Outdoors
- Toys and Games

数据格式要求：
- JSON格式，每行一个评论记录
- 必需字段：`reviewerID`, `asin`, `unixReviewTime`, `reviewText`

## 模型架构

### 核心组件

1. **时序图编码器 (TGN)**
   - 捕捉用户-物品交互的时序模式
   - 动态更新节点表示

2. **LLM语义编码器**
   - 基于T5模型的文本编码
   - 生成语义丰富的表示

3. **图增强融合模块**
   - 结合图结构和语义信息
   - 自适应权重融合

4. **动态推荐头**
   - 多层感知机预测交互概率
   - 支持多种损失函数

### 训练流程

1. 数据预处理和时序分割
2. 构建动态图结构
3. LLM文本编码
4. 端到端训练优化
5. 模型评估和保存

## 评估指标

- **Recall@K**: 召回率
- **NDCG@K**: 归一化折损累积增益
- **AUC**: ROC曲线下面积
- **Precision-Recall AUC**: PR曲线下面积

## 调试工具

项目提供了多个调试脚本：

- `debugs/debug_training.py`: 训练过程调试
- `debugs/debug_evaluation.py`: 评估过程调试
- `debugs/debug_metrics_deep.py`: 指标计算调试

## 常见问题

### Q: 训练时出现内存不足错误？
A: 尝试减小batch_size或使用梯度累积。

### Q: 模型收敛慢？
A: 调整学习率或使用学习率调度器。

### Q: 评估指标异常？
A: 检查负采样策略和数据预处理流程。

## 贡献指南

1. Fork项目
2. 创建特性分支
3. 提交更改
4. 发起Pull Request

## 许可证

本项目采用MIT许可证。

## 引用

如果您在研究中使用了本项目，请引用：

```bibtex
@article{dyrec_llm,
  title={DyRec-LLM: Dynamic Recommendation with Large Language Models},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2024}
}
```

## 联系方式

如有问题或建议，请通过以下方式联系：
- 邮箱: qyq20020804@gmail.com
- GitHub Issues: [项目Issues页面]

## 更新日志

### v1.0.0 (2024-01-20)
- 初始版本发布
- 支持基础的动态推荐功能
- 集成TGN和LLM模块

### v1.1.0 (2024-01-25)
- 添加消融实验功能
- 优化内存使用
- 修复评估指标计算问题