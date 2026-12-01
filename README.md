# 🎬 SentimentScope — Sentiment Analysis with Transformers

No black-box magic, just learning by building 🪄

A hands-on project to build and customize a Transformer model for movie review sentiment classification using PyTorch.

Part of my **Future AWS AI Programmer Nanodegree** journey.

## 🎯 Project Overview

The goal of this project is to build a Transformer model that classifies IMDB movie reviews as positive or negative.

This is a binary classification task:

- Positive review → `1`
- Negative review → `0`

The project uses a pre-trained BERT tokenizer (`bert-base-uncased`) to convert text into token IDs, while the Transformer classification model itself is implemented and trained from scratch using PyTorch.

## 🏗️ Model Architecture

The diagram shows the main stages of the model, from movie reviews to sentiment predictions.

```mermaid
flowchart TD
    A["🎬 IMDB Reviews"] --> B["BERT Tokenizer"]
    B --> C["PyTorch Dataset & DataLoader"]
    C --> D["Token + Positional Embeddings"]
    D --> E["Transformer Blocks × 4"]
    E --> F["Mean Pooling"]
    F --> G["Linear Classification Layer"]
    G --> H["Positive / Negative Prediction"]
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

1. **Data Exploration** — Explored the IMDB dataset, sentiment distribution, and review lengths.
2. **Data Preparation** — Split the training data into training and validation sets.
3. **Tokenization** — Converted movie reviews into numerical token IDs.
4. **Data Loading** — Created a custom PyTorch Dataset and DataLoaders.
5. **Model Building** — Implemented the Transformer architecture and its core components.
6. **Training** — Trained the model and monitored validation accuracy.
7. **Evaluation** — Evaluated the model on unseen test data.

## 📊 Results

| Metric | Result |
|---|---:|
| Training Samples | 22,500 |
| Validation Samples | 2,500 |
| Test Samples | 25,000 |
| Validation Accuracy | 76.84% |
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

- **SentimentScope.ipynb:** The main project notebook, containing the implementation, experiments, training, and evaluation.
- **Udacity_Starter_Notebook.ipynb:** The original Udacity starter notebook, included for anyone interested in reviewing the original project instructions and requirements. It is provided in its original, incomplete form.

## 📁 Project Structure

```text
SentimentScope/
├── README.md
├── .gitignore
└── notebooks/
    ├── SentimentScope.ipynb
    └── Udacity_Starter_Notebook.ipynb
```

## 📥 Dataset

This project uses the [IMDB Movie Reviews Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).

The dataset contains 50,000 movie reviews, equally divided into positive and negative reviews.

The dataset is not included in this repository due to its file size.

Download the dataset from the link above, extract it, and make sure the `aclImdb` folder is accessible from the notebook's working directory before running the notebook.

## 💡 Key Takeaways

- Understood how the core components of Transformer architecture work together.
- Gained hands-on experience with Self-Attention and Multi-Head Attention.
- Learned how to work with PyTorch Datasets and DataLoaders.
- Built, trained, and evaluated a deep learning classification model.
