# Fake News Detection System

## 5-Stage Implementation Mapping

### Stage 1: Problem Definition

**Objective**: Detect whether news articles are real or fake using machine learning and deep learning techniques.

### Stage 2: Data Collection & Preprocessing

- Dataset: Fake.csv and True.csv
- Text cleaning and normalization
- Tokenization and feature extraction
- Train/validation/test split

### Stage 3: Framework Selection

- **Language**: Python 3.x
- **Traditional ML**: Scikit-learn (Logistic Regression, Random Forest)
- **Deep Learning**: TensorFlow/PyTorch (LSTM, GRU)
- **Transformers**: Hugging Face Transformers (BERT, RoBERTa)

### Stage 4: Model Building

Three approaches implemented:

1. **Logistic Regression** (Baseline)
2. **LSTM** (Deep Learning)
3. **BERT** (State-of-the-art Transformer)

### Stage 5: Performance Evaluation

Metrics tracked:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

## Project Structure

```
fake-news-detection/
├── dataset/
│   ├── Fake.csv
│   └── True.csv
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_logistic_regression.py
│   ├── model_lstm.py
│   ├── model_bert.py
│   └── evaluation.py
├── notebooks/
│   └── exploratory_analysis.ipynb
├── models/
│   └── (saved models will be stored here)
├── results/
│   └── (evaluation results and plots)
├── requirements.txt
└── main.py
```

## Setup Instructions

1. **Create Virtual Environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. **Install Dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

3. **Download NLTK Data**

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

4. **Run the Pipeline**

```bash
# Run all models
python main.py

# Or run individual models
python src/model_logistic_regression.py
python src/model_lstm.py
python src/model_bert.py
```

## Usage

Each component can be run independently:

- `data_preprocessing.py`: Clean and prepare the dataset
- `feature_engineering.py`: Extract features for ML models
- `model_*.py`: Train and evaluate specific models
- `evaluation.py`: Comprehensive evaluation and comparison

## Results

Results will be saved in the `results/` directory including:

- Performance metrics (JSON)
- Confusion matrices (PNG)
- ROC curves (PNG)
- Model comparison charts (PNG)
