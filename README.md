# 🎬 SentimentScope — Sentiment Analysis with Transformers

A hands-on project to build and customize a Transformer model for movie review sentiment classification using PyTorch.

Part of my **Future AWS AI Programmer Nanodegree** journey.

## 🎯 Project Overview

The goal of this project is to build a Transformer model that classifies IMDB movie reviews as positive or negative.

This is a binary classification task:

- Positive review → `1`
- Negative review → `0`

The project uses a pre-trained BERT tokenizer (`bert-base-uncased`) to convert text into token IDs, while the Transformer classification model itself is implemented and trained from scratch using PyTorch.

## 🏗️ Model Architecture

The diagram illustrates the complete workflow, from raw movie reviews to sentiment predictions.

```mermaid
flowchart TD
    A["🎬 IMDB Reviews"] --> B["BERT Tokenizer<br/>Max Length: 128"]
    B --> C["Input IDs"]
    C --> D["PyTorch Dataset & DataLoader<br/>Batch Size: 32"]
    D --> E["Token + Positional Embeddings"]
    E --> F["Transformer Blocks × 4"]
    F --> G["Final Layer Normalization"]
    G --> H["Mean Pooling"]
    H --> I["Linear Classification Layer"]
    I --> J["2 Output Logits"]
    J --> K["Positive / Negative Prediction"]

    subgraph TB["Inside Each Transformer Block"]
        direction TB
        L["Layer Normalization"]
        M["Masked Multi-Head Self-Attention<br/>4 Heads"]
        N["Residual Connection"]
        O["Layer Normalization"]
        P["FeedForward Network"]
        Q["Residual Connection"]
        L --> M --> N --> O --> P --> Q
    end

    F -.-> TB
```

Each Transformer Block contains Masked Multi-Head Self-Attention, a FeedForward Network, Layer Normalization, and residual connections.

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
7. **Evaluation** — Evaluated the trained model on unseen test data.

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
- **Udacity_Starter_Notebook.ipynb:** The original Udacity starter notebook, included for anyone interested in reviewing the original project instructions and requirements. It is provided as a reference and is not completed.

## 📁 Project Structure

```text
SentimentScope/
├── README.md
├── .gitignore
├── notebooks/
│   ├── SentimentScope.ipynb
│   └── Udacity_Starter_Notebook.ipynb
└── data/
```

## 📥 Dataset

This project uses the [IMDB Movie Reviews Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).

Download the dataset and place the extracted `aclImdb` folder inside the `data/` directory before running the notebook.

## 💡 Key Takeaways

- Understood how the core components of Transformer architecture work together.
- Gained hands-on experience with Self-Attention and Multi-Head Attention.
- Learned how to work with PyTorch Datasets and DataLoaders.
- Built, trained, and evaluated a deep learning classification model.

## 🚀 Final Thoughts

This project was not just about achieving an accuracy score. The main goal was to understand what happens behind the scenes and build the model from its core components.

No black-box magic, just learning by building! 🪄
