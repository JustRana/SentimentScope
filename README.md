# 🎬 SentimentScope — Sentiment Analysis with Transformers

A hands-on project to build and customize a Transformer model for movie review sentiment classification using PyTorch.

Part of my **Future AWS AI Programmer Nanodegree** journey.

## 🎯 Project Overview

The goal is to build a Transformer model that classifies IMDB movie reviews as positive or negative.

This is a binary classification task:

- Positive review → `1`
- Negative review → `0`

Instead of using a pre-trained classification model, I built the Transformer architecture from its core components to understand how it works.

## 🏗️ Model Architecture

The diagram below shows the journey from raw movie reviews to sentiment predictions.

```mermaid
flowchart TD
    A["IMDB Reviews"] --> B["BERT Tokenizer"]
    B --> C["Input IDs"]
    C --> D["PyTorch DataLoader"]
    D --> E["Token + Positional Embeddings"]
    E --> F["Transformer Blocks × 4"]
    F --> G["Mean Pooling"]
    G --> H["Linear Layer"]
    H --> I["Sentiment Prediction"]

    subgraph TB["Transformer Block"]
        J["Multi-Head Attention"]
        K["FeedForward Network"]
        J --> K
    end

    F -.-> TB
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

1. **Data Exploration** — Explored the IMDB dataset and its sentiment distribution.
2. **Data Preparation** — Split the data into training and validation sets.
3. **Tokenization** — Converted reviews into numerical token IDs.
4. **Data Loading** — Created a custom PyTorch Dataset and DataLoaders.
5. **Model Building** — Implemented the Transformer architecture using PyTorch.
6. **Training** — Trained the model and monitored validation accuracy.
7. **Evaluation** — Evaluated the model on unseen test data.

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

## 📓 Notebooks

- **SentimentScope_Rana.ipynb:** My main notebook, containing the project implementation, experiments, and results.
- **Udacity_Starter_Notebook.ipynb:** The original Udacity starter notebook, included for anyone interested in reviewing the project instructions and requirements. It is not completed; my implementation is in the main notebook.

## 📁 Project Structure

```text
SentimentScope/
├── README.md
├── notebooks/
│   ├── SentimentScope_Rana.ipynb
│   └── Udacity_Starter_Notebook.ipynb
└── data/
    └── aclImdb_v1.tar.gz
```

## 💡 Key Takeaways

- Understood the core components of Transformer architecture.
- Gained hands-on experience with PyTorch, tokenization, and DataLoaders.
- Learned how to build, train, and evaluate a deep learning model.

## 🚀 Final Thoughts

This project was not just about achieving an accuracy score. I wanted to understand what happens behind the scenes and build the model step by step.

No black-box magic, just learning by building 🪄
