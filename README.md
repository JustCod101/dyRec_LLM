# DyRec-LLM: Dynamic Recommendation with Large Language Models

## Introduction

DyRec-LLM is a cutting-edge dynamic recommendation system that synergizes the power of **Temporal Graph Networks (TGNs)** and **Large Language Models (LLMs)**. By capturing the temporal dynamics of user behavior and leveraging the deep semantic understanding of LLMs, DyRec-LLM delivers highly accurate and context-aware recommendations. This project provides a comprehensive framework for researchers and developers to explore, evaluate, and extend dynamic recommendation models.

## Key Features

- **Temporal Graph Modeling**: Employs TGNs to model the evolving nature of user-item interactions over time, capturing sequential patterns and temporal dependencies.
- **Semantic Enhancement**: Integrates the **T5 model** to encode textual information, enriching recommendations with deep semantic context.
- **Multi-modal Fusion**: A sophisticated fusion module combines structural information from the graph with semantic insights from text, creating a holistic user representation.
- **Dynamic Recommendations**: Designed for real-time environments, the system continuously updates its recommendations as new user interactions occur.
- **Extensible and Modular**: The codebase is designed to be modular, allowing for easy experimentation with different encoders, fusion techniques, and recommendation heads.

## Project Structure

```
dyRec_LLM/
├── models/                 # Core model implementations
│   ├── dyrec_llm.py       # Main DyRec-LLM model
│   ├── tgn.py             # Temporal Graph Network
│   ├── llm_encoder.py     # LLM-based text encoder
│   └── fusion.py          # Graph-semantic fusion module
├── data/                   # Datasets
│   ├── processed/         # Preprocessed data files
│   └── *.json.gz          # Raw Amazon review datasets
├── debugs/                 # Debugging and analysis scripts
├── tests/                  # Unit and integration tests
├── results/                # Storage for experiment results
├── logs/                   # Training and evaluation logs
├── checkpoints/            # Saved model checkpoints
├── data_preprocess.py      # Script for data preprocessing
├── train.py                # Main training script
├── ablation.py             # Script for ablation studies
└── config.json             # Central configuration file
```

## Requirements

### Python Version
- Python 3.10 or higher

### Key Dependencies
A detailed list of dependencies is available in `requirements.txt`. Key packages include:
```
torch>=1.12.0
torch-geometric>=2.2.0
transformers>=4.20.0
pandas>=1.5.0
scikit-learn>=1.1.0
```

## Installation Guide

1.  **Clone the Repository**
    ```bash
    git clone <repository-url>
    cd dyRec_LLM
    ```

2.  **Set Up a Virtual Environment**
    It is highly recommended to use a virtual environment to manage dependencies.
    ```bash
    conda create -n dyrec python=3.10
    conda activate dyrec
    ```

3.  **Install Dependencies**
    You can install the required packages using either `pip` or `conda`.
    
    Using `pip`:
    ```bash
    pip install -r requirements.txt
    ```

    Using `conda`:
    ```bash
    conda env create -f environment.yml
    conda activate dyrec
    ```

## Quick Start

### 1. Data Preprocessing
Before training, preprocess the raw data using the provided script. This will generate the necessary graph structures and text tokens.
```bash
python data_preprocess.py --config config.json
```

### 2. Model Training
Train the DyRec-LLM model using the main training script.
```bash
python train.py --config config.json
```

### 3. Ablation Study
Conduct ablation studies to understand the contribution of different model components.
```bash
python ablation.py --config config.json --quick_eval
```

## Configuration
All major settings are managed through the `config.json` file. Below is an example configuration:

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

## Datasets
The project is designed to work with Amazon product review datasets. The following datasets are supported out-of-the-box:
- Beauty
- Automotive
- Grocery and Gourmet Food
- Health and Personal Care
- Musical Instruments
- Sports and Outdoors
- Toys and Games

**Data Format**:
- The data should be in JSON format, with each line representing a single review.
- Each record must contain the following fields: `reviewerID`, `asin`, `unixReviewTime`, and `reviewText`.

## Model Architecture

### Core Components

1.  **Temporal Graph Encoder (TGN)**: Captures the temporal evolution of user-item interactions and dynamically updates node embeddings.
2.  **LLM Semantic Encoder**: Utilizes a T5 model to transform raw text into semantically rich embeddings.
3.  **Graph-Enhanced Fusion Module**: Adaptively fuses the structural embeddings from the TGN with the semantic embeddings from the LLM.
4.  **Dynamic Recommendation Head**: A multi-layer perceptron (MLP) that predicts the probability of future interactions based on the fused embeddings.

### Training Process

1.  **Data Preprocessing**: The raw data is split chronologically into training, validation, and test sets.
2.  **Dynamic Graph Construction**: A dynamic graph is built from the user-item interaction data.
3.  **Text Encoding**: The LLM encodes the review text associated with each interaction.
4.  **End-to-End Training**: The model is trained end-to-end, optimizing for recommendation performance.
5.  **Evaluation and Checkpointing**: The model is evaluated on the validation set, and the best-performing model is saved.

## Evaluation Metrics
The model's performance is evaluated using the following standard recommendation metrics:
- **Recall@K**: Measures the proportion of relevant items found in the top-K recommendations.
- **NDCG@K**: A measure of ranking quality that considers the position of relevant items.
- **AUC**: The Area Under the ROC Curve, which evaluates the model's ability to distinguish between positive and negative items.
- **Precision-Recall AUC**: The Area Under the Precision-Recall Curve, which is particularly useful for imbalanced datasets.

## Debugging Tools
To facilitate development and debugging, the project includes several specialized scripts:
- `debugs/debug_training.py`: Helps diagnose issues in the training loop.
- `debugs/debug_evaluation.py`: Allows for step-by-step debugging of the evaluation process.
- `debugs/debug_metrics_deep.py`: Provides a detailed analysis of the metric calculation logic.

## FAQ

### Q: I'm getting an out-of-memory error during training. What can I do?
**A**: This is a common issue, especially with large models and datasets. Try the following:
- Reduce the `batch_size` in `config.json`.
- Enable gradient accumulation to simulate a larger batch size with less memory.
- If you are using a large LLM, consider switching to a smaller variant (e.g., `t5-small` instead of `t5-base`).

### Q: The model is converging very slowly. How can I speed up training?
**A**:
- Experiment with different learning rates. A higher learning rate might speed up convergence, but be careful of instability.
- Implement a learning rate scheduler to dynamically adjust the learning rate during training.

### Q: My evaluation metrics are abnormal (e.g., perfect scores or near-zero values). What's wrong?
**A**: This often points to issues in the data pipeline or evaluation logic.
- Double-check your negative sampling strategy. Ensure that negative samples are correctly chosen and are not leaking information from the positive set.
- Verify the data preprocessing steps to make sure there is no data leakage between the training, validation, and test sets.

## Contribution Guide
We welcome contributions from the community! To contribute, please follow these steps:
1.  Fork the repository.
2.  Create a new branch for your feature or bug fix (`git checkout -b feature/my-new-feature`).
3.  Make your changes and commit them with a clear and descriptive message.
4.  Push your changes to your fork (`git push origin feature/my-new-feature`).
5.  Open a Pull Request to the `main` branch of the original repository.

## License
This project is licensed under the MIT License. See the [`LICENSE`](LICENSE) file for more details.

## Citation
If you use DyRec-LLM in your research, please consider citing our work:
```bibtex
@article{dyrec_llm,
  title={DyRec-LLM: Dynamic Recommendation with Large Language Models},
  author={Your Name},
  journal={Conference/Journal Name},
  year={2024}
}
```

## Contact
For any questions, bug reports, or suggestions, please feel free to reach out:
- **Email**: qyq20020804@gmail.com
- **GitHub Issues**: [Project Issues Page](<link-to-issues>)

## Changelog

### v1.1.0 (2024-01-25)
- Added comprehensive ablation study capabilities.
- Optimized memory footprint during training.
- Refined the evaluation metric calculation to prevent common pitfalls.

### v1.0.0 (2024-01-20)
- Initial release of DyRec-LLM.
- Core support for dynamic recommendation with TGN and LLM integration.