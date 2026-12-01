# 🎬 SentimentScope — Sentiment Analysis with Transformers

A hands-on project to build and customize a Transformer model for movie review sentiment classification using PyTorch.

This project is part of my **Future AWS AI Programmer Nanodegree** journey.

## 🎯 Project Overview

The goal is to build a Transformer model that understands whether an IMDB movie review expresses a positive or negative sentiment.

This is a binary classification task:

- Positive review → `1`
- Negative review → `0`

Instead of relying on a pre-trained classification model, I built the Transformer architecture from its core components to better understand how it works.

## 🏗️ Model Architecture

The diagram below shows the complete workflow, from raw movie reviews to sentiment predictions.

```mermaid
flowchart TD
    A["IMDB Reviews"] --> B["Data Exploration & Preparation"]
    B --> C["Train / Validation / Test Split"]
    C --> D["BERT Tokenizer"]
    D --> E["Token IDs"]
    E --> F["PyTorch Dataset & DataLoader"]
    F --> G["Token + Positional Embeddings"]
    G --> H["Transformer Blocks × 4"]
    H --> I["Layer Normalization"]
    I --> J["Mean Pooling"]
    J --> K["Linear Classification Layer"]
    K --> L["Positive / Negative Prediction"]

    H --- M["Multi-Head Self-Attention"]
    H --- N["FeedForward Network"]

    F --> O["Training & Validation"]
    O --> P["Trained Model"]
    P --> Q["Test Evaluation"]
```

## ⚙️ Model Configuration

| Parameter | Value |
|---|---:|
| Tokenizer | `bert-base-uncased` |
| Embedding Dimension | 128 |
| Transformer Blocks | 4 |
| Attention Heads | 4 |
| Head Size | 32 |
| Maximum Sequence Length | 128 |
| Dropout | 0.1 |
| Batch Size | 32 |
| Training Epochs | 3 |

## 🔄 Project Workflow

1. **Data Exploration** — Explored the IMDB dataset, sentiment labels, and review lengths.
2. **Data Preparation** — Created training and validation sets.
3. **Tokenization** — Converted reviews into token IDs using the BERT tokenizer.
4. **Data Loading** — Built a custom PyTorch Dataset and DataLoaders.
5. **Model Building** — Implemented the Transformer architecture and its main components.
6. **Training** — Trained the model and monitored validation accuracy.
7. **Evaluation** — Tested the trained model on unseen reviews.

## 📊 Results

| Metric | Result |
|---|---:|
| Training Samples | 22,500 |
| Validation Samples | 2,500 |
| Test Samples | 25,000 |
| Test Accuracy | **76.61%** |
| Project Target | 75% |

The model achieved **76.61% test accuracy**, exceeding the project's target of 75%.

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook

## 📁 Repository Structure

```text
SentimentScope/
│
├── README.md
│
├── notebooks/
│   ├── SentimentScope_Rana.ipynb
│   └── Udacity_Starter_Notebook.ipynb
│
└── data/
    └── aclImdb_v1.tar.gz
```

## 📓 Notebooks

- **SentimentScope_Rana.ipynb:** My main notebook, containing the completed project, implementation, experiments, and results.
- **Udacity_Starter_Notebook.ipynb:** The original Udacity starter notebook. I included it for anyone interested in reviewing the original project instructions and requirements. Please note that it is not completed; my implementation is in the main notebook.

## 🚀 Final Thoughts

This project helped me understand how Transformer components work together and gave me hands-on experience building, training, and evaluating a deep learning model using PyTorch.

No black-box magic, just learning by building 🪄
