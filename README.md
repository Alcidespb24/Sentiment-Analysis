# Stock Market Sentiment Analysis

A deep learning project for analyzing sentiment in stock market-related text data using Bidirectional LSTM with CNN and GloVe embeddings.

## 📋 Project Overview

This project implements a sophisticated sentiment analysis model to classify stock market-related text as positive or negative. The model uses a hybrid architecture combining:

- **GloVe word embeddings** (300-dimensional pre-trained vectors)
- **1D Convolutional layers** for feature extraction
- **Bidirectional LSTM** for sequential pattern recognition
- **Dense layers** with dropout for classification

## 🚀 Features

- **Data Preprocessing**: Text cleaning, tokenization, and stemming
- **Exploratory Data Analysis**: Comprehensive visualizations including:
  - Sentiment distribution
  - Text length analysis
  - N-gram analysis (unigrams, bigrams, trigrams)
  - Word frequency distributions
- **Deep Learning Model**: Hybrid CNN-BiLSTM architecture
- **Model Evaluation**: 
  - Confusion matrix
  - ROC curve and AUC score
  - Precision-Recall curve
  - Classification report
  - Prediction probability distributions
- **Web Scraping**: News article extraction using Newspaper4k

## 📁 Project Structure

```
sentiment-analysis/
├── notebook/
│   └── working_ideas.ipynb    # Main analysis notebook
├── data/
│   └── stock_data.csv         # Training dataset
├── main.py                    # Main application script
├── pyproject.toml             # Project dependencies
└── README.md                  # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.12 or higher
- [uv](https://docs.astral.sh/uv/) package manager
- Kaggle account (for dataset access)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "Sentiment Analysis"
   ```

2. **Install uv** (if not already installed)
   ```bash
   # On Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   # On macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. **Install dependencies**
   ```bash
   uv sync
   ```

4. **Download the dataset from Kaggle**
   
   Option 1: Manual download
   - Visit [Kaggle Stock Sentiment Dataset](https://www.kaggle.com/datasets/yash612/stockmarket-sentiment-dataset)
   - Download `stock_data.csv`
   - Place it in the `data/` directory

   Option 2: Using Kaggle API
   ```bash
   # Install Kaggle CLI
   uv pip install kaggle
   
   # Set up Kaggle credentials (download kaggle.json from your Kaggle account)
   # Place kaggle.json in ~/.kaggle/ (Linux/Mac) or C:\Users\<username>\.kaggle\ (Windows)
   
   # Download dataset
   kaggle datasets download -d yash612/stockmarket-sentiment-dataset
   unzip stockmarket-sentiment-dataset.zip -d data/
   ```

5. **Download NLTK data**
   ```python
   import nltk
   nltk.download('stopwords')
   ```

## 📊 Dataset

The project uses a stock market sentiment dataset from Kaggle:
- **Source**: [Stock Market Sentiment Dataset](https://www.kaggle.com/datasets/yash612/stockmarket-sentiment-dataset)
- **File**: `stock_data.csv`
- **Structure**:
  - **Text column**: Stock market-related messages/tweets
  - **Sentiment column**: Binary sentiment labels (1: Positive, -1: Negative)

Download the dataset from Kaggle and place it in the `data/` directory before running the notebook.

## 🔧 Usage

### Running the Notebook

1. Launch Jupyter:
   ```bash
   jupyter notebook
   ```

2. Open `notebook/working_ideas.ipynb`

3. Run cells sequentially to:
   - Load and preprocess data
   - Perform exploratory data analysis
   - Train the sentiment analysis model
   - Evaluate model performance

### Model Architecture

```
Input (50 tokens)
    ↓
Embedding Layer (300d GloVe)
    ↓
Spatial Dropout (0.2)
    ↓
Conv1D (64 filters, kernel=5)
    ↓
Bidirectional LSTM (64 units, dropout=0.2)
    ↓
Dense (512 units, ReLU)
    ↓
Dropout (0.5)
    ↓
Dense (512 units, ReLU)
    ↓
Output (Sigmoid)
```

### Hyperparameters

- **Learning Rate**: 1e-3
- **Batch Size**: 1024
- **Epochs**: 10
- **Max Sequence Length**: 50
- **Train/Test Split**: 80/20
- **Embedding Dimension**: 300

## 📈 Model Performance

The model includes comprehensive evaluation metrics:

- **Accuracy**: Measured on test set
- **Confusion Matrix**: Normalized visualization
- **ROC-AUC**: Receiver Operating Characteristic curve
- **Precision-Recall**: Average precision score
- **Classification Report**: Precision, recall, F1-score per class

## 🔍 Text Preprocessing

The preprocessing pipeline includes:

1. **Lowercase conversion**
2. **URL removal**
3. **Mention removal** (@username)
4. **Special character removal**
5. **Stopword removal**
6. **Stemming** (SnowballStemmer)

## 📦 Dependencies

Core dependencies:
- `tensorflow` - Deep learning framework
- `keras` - High-level neural networks API
- `scikit-learn` - Machine learning utilities
- `nltk` - Natural language processing
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `matplotlib` - Plotting
- `seaborn` - Statistical visualization
- `newspaper4k` - Article scraping

## 📄 License

This project is for educational purposes as part of CAP 5640 coursework.

## 👨‍💻 Author

Alcides Perez - Created for CAP 5640 - MS Computer Science, Fall 2025