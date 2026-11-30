# Customer Review Sentiment Analysis using DistilBERT

A Natural Language Processing (NLP) project that classifies IMDb movie reviews as **Positive** or **Negative** using traditional Machine Learning and Transformer-based Deep Learning.

## Project Overview

The objective of this project is to build a sentiment classification system and compare the performance of two approaches:

1. **TF-IDF + Logistic Regression** – Traditional Machine Learning approach.
2. **DistilBERT** – Pretrained Transformer model fine-tuned for sentiment classification.

Both models were evaluated on the same IMDb test dataset.

## Dataset

- **Dataset:** IMDb Movie Reviews
- **Source:** Hugging Face Datasets (`stanfordnlp/imdb`)
- **Training samples:** 25,000
- **Testing samples:** 25,000
- **Total reviews:** 50,000
- **Classes:**
  - `0` – Negative
  - `1` – Positive

The dataset contains balanced positive and negative reviews.

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Loaded and explored the IMDb dataset.
- Examined dataset structure and sentiment labels.
- Analyzed review lengths and text characteristics.
- Visualized sentiment distribution.

### 2. Traditional Machine Learning – TF-IDF + Logistic Regression

- Cleaned HTML tags and unnecessary whitespace.
- Converted text into numerical features using TF-IDF.
- Used unigram and bigram features.
- Trained a Logistic Regression classifier.
- Evaluated model performance using classification metrics.

### 3. DistilBERT Fine-Tuning

- Loaded the pretrained `distilbert/distilbert-base-uncased` model.
- Tokenized reviews using the DistilBERT tokenizer.
- Used a maximum sequence length of 512.
- Applied dynamic padding using `DataCollatorWithPadding`.
- Prepared PyTorch DataLoaders.
- Fine-tuned the pretrained model for binary sentiment classification.
- Used AdamW optimizer with a learning rate of `2e-5`.
- Applied FP16 mixed precision and gradient accumulation.
- Trained for 2 epochs using an NVIDIA GPU.

## Model Performance

The following table compares both models on the 25,000-review test dataset.

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 89.93% | **93.33%** |
| Precision | 89.64% | **92.44%** |
| Recall | 90.30% | **94.38%** |
| F1-Score | 89.97% | **93.40%** |
| ROC-AUC | Not recorded | **98.19%** |

**Key Result:** DistilBERT achieved 93.33% accuracy, improving upon the traditional TF-IDF + Logistic Regression baseline by approximately 3.40 percentage points.

## DistilBERT Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 11,535 | 965 |
| Actual Positive | 703 | 11,797 |

## Training Results

| Epoch | Average Training Loss |
|---|---:|
| Epoch 1 | 0.2736 |
| Epoch 2 | 0.1279 |

The reduction in training loss indicates that the model learned useful patterns from the training data.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

## Hardware

- **GPU:** NVIDIA GeForce RTX 2050
- **GPU Memory:** 4 GB
- **Training:** GPU-based fine-tuning with FP16 mixed precision

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Soumyadipm123/Sentiment-Analysis.git
cd Sentiment-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install torch transformers datasets scikit-learn pandas numpy matplotlib seaborn jupyter
```

For GPU-based training, install a PyTorch version compatible with your CUDA environment using the official PyTorch installation guide:

https://pytorch.org/get-started/locally/

### 4. Run the notebooks

Open the notebooks in Jupyter or VS Code and execute them in the appropriate order:

1. Dataset exploration and EDA
2. TF-IDF + Logistic Regression baseline
3. DistilBERT fine-tuning and evaluation

The IMDb dataset will be downloaded automatically through Hugging Face Datasets when first loaded.

## Conclusion

This project demonstrates the application of traditional Machine Learning and Transformer-based Deep Learning for sentiment analysis. The experimental results show that fine-tuned DistilBERT outperformed the TF-IDF + Logistic Regression baseline across accuracy, precision, recall, and F1-score.

## Author

**Soumyadip Mahesh**

GitHub: https://github.com/Soumyadipm123