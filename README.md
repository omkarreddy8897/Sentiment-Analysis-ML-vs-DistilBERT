# Sentiment Analysis: Traditional ML vs DistilBERT

## Project Overview

This project compares two approaches to sentiment analysis using IMDb movie reviews:

- **Traditional Machine Learning:** TF-IDF + Logistic Regression
- **Deep Learning / Transformer:** DistilBERT

The objective is to classify movie reviews as Positive or Negative and compare both models based on accuracy, training time, and prediction performance.

## Dataset

- **Dataset:** IMDb Movie Reviews
- **Source:** [Stanford NLP IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)
- Training samples: 25,000
- Testing samples: 25,000
- Classes: Positive and Negative
- Labels: 0 = Negative, 1 = Positive

## Models and Methodology

### 1. TF-IDF + Logistic Regression

- Text preprocessing using TF-IDF.
- Maximum features: 50,000.
- N-gram range: (1, 2).
- Minimum document frequency: 2.
- Logistic Regression with max iterations of 1,000.

### 2. DistilBERT

- Pretrained model: `distilbert-base-uncased`
- Tokenization using DistilBERT tokenizer.
- Maximum sequence length: 256.
- Number of training epochs: 2.
- Learning rate: 2e-5.
- Batch size: 8.
- Trained using Google Colab GPU (Tesla T4).

## Results and Model Comparison

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 90.012% | 91.32% |
| Training Time | 22.95 sec | 527.33 sec |
| Incorrect Predictions | 2,497 | 2,170 |

DistilBERT achieved an accuracy improvement of approximately **1.31 percentage points** over TF-IDF + Logistic Regression.

## Visualizations

### Accuracy Comparison

![Accuracy Comparison](images/accuracy_comparison.png)

### Training Time Comparison

![Training Time Comparison](images/training_time_comparison.png)

### Confusion Matrix Comparison

![Confusion Matrix](images/confusion_matrix.png)

## Key Findings

- DistilBERT achieved higher accuracy than the traditional ML approach.
- TF-IDF + Logistic Regression trained significantly faster.
- DistilBERT made 327 fewer incorrect predictions.
- Transformer-based models can capture contextual information in reviews more effectively, but require more computational resources.

## Error Analysis

DistilBERT produced 2,170 incorrect predictions.

Some misclassified reviews contained:
- Mixed positive and negative opinions.
- Ambiguous sentiment.
- Positive comments alongside criticism.
- Negative comments alongside praise.

These cases show that understanding the overall sentiment of a review can be challenging.

## Limitations

- The experiment used only two training epochs for DistilBERT.
- The validation loss increased from 0.304581 after epoch 1 to 0.345710 after epoch 2, suggesting possible overfitting.
- Results may vary with different preprocessing, hyperparameters, and training configurations.
- Training time depends on the hardware and environment.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- TF-IDF
- Logistic Regression
- DistilBERT
- Google Colab

## Project Structure

```text
Sentiment-Analysis-ML-vs-DistilBERT/
│
├── Sentiment_Analysis_Comparison.ipynb
├── results.json
├── README.md
│
└── images/
    ├── accuracy_comparison.png
    ├── training_time_comparison.png
    └── confusion_matrix.png
```

## Conclusion

This project demonstrates a comparison between traditional machine learning and transformer-based deep learning for sentiment analysis.

DistilBERT achieved better classification accuracy, while TF-IDF + Logistic Regression offered much faster training. The experiment highlights the trade-off between model performance and computational cost.
