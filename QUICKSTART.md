# Quick Start Guide - Fake News Detection

## Installation

1. **Activate Virtual Environment**

```bash
source .venv/bin/activate
```

2. **Install Dependencies** (if not already done)

```bash
pip install -r requirements.txt
```

3. **Download NLTK Data**

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"
```

4. **Download Spacy Model** (optional, for advanced NLP)

```bash
python -m spacy download en_core_web_sm
```

## Running the Complete Pipeline

### Option 1: Run All Models (Recommended for first time)

```bash
python main.py
```

This will:

- Preprocess the data
- Extract features
- Train all three models (Logistic Regression, LSTM, BERT)
- Generate evaluation reports and visualizations

### Option 2: Run Specific Models

```bash
# Only Logistic Regression (fastest)
python main.py --models lr

# Only LSTM
python main.py --models lstm

# Only BERT (slowest but most accurate)
python main.py --models bert

# Combination
python main.py --models lr,lstm
```

### Option 3: Skip Already Completed Steps

```bash
# Skip preprocessing if already done
python main.py --skip-preprocessing

# Skip feature engineering if already done
python main.py --skip-features

# Only run evaluation on existing models
python main.py --evaluate-only
```

## Running Individual Components

### 1. Data Preprocessing Only

```bash
cd src
python data_preprocessing.py
```

### 2. Feature Engineering Only

```bash
cd src
python feature_engineering.py
```

### 3. Train Individual Models

**Logistic Regression:**

```bash
cd src
python model_logistic_regression.py
```

**LSTM:**

```bash
cd src
python model_lstm.py
```

**BERT:**

```bash
cd src
python model_bert.py
```

### 4. Evaluation Only

```bash
cd src
python evaluation.py
```

## Making Predictions

### Interactive Mode

```bash
# Using Logistic Regression (fastest)
python predict.py --model lr

# Using LSTM
python predict.py --model lstm

# Using BERT (most accurate)
python predict.py --model bert
```

### Single Prediction

```bash
python predict.py --model lr --text "Your news article text here..."
```

## Exploratory Data Analysis

```bash
# Start Jupyter Notebook
jupyter notebook notebooks/exploratory_analysis.ipynb
```

## Expected Runtime

- **Data Preprocessing**: ~5-10 minutes
- **Feature Engineering**: ~2-5 minutes
- **Logistic Regression**: ~1-2 minutes
- **LSTM**: ~30-60 minutes (depends on GPU availability)
- **BERT**: ~1-3 hours (depends on GPU availability)

**Note**: LSTM and BERT will be much faster with GPU support.

## Output Files

After running the pipeline, you'll find:

### Models Directory (`models/`)

- `logistic_regression_model.pkl`
- `lstm_model.h5`
- `lstm_tokenizer.pkl`
- `bert_model.pt`
- `tfidf_vectorizer.pkl`

### Results Directory (`results/`)

- `model_comparison.png` - Bar chart comparing all models
- `confusion_matrices_comparison.png` - Side-by-side confusion matrices
- `metrics_radar.png` - Radar chart of metrics
- `evaluation_report.txt` - Comprehensive text report
- `model_comparison.csv` - CSV with all metrics
- Individual model results (JSON, confusion matrices, ROC curves)

### Dataset Directory (`dataset/`)

- `preprocessed_data.csv` - Cleaned and processed data
- `data_splits.pkl` - Train/val/test splits
- `tfidf_features.pkl` - TF-IDF features

## Troubleshooting

### Out of Memory (OOM) Errors

If you encounter OOM errors with LSTM or BERT:

1. **Reduce batch size**:

   - Edit the model file and reduce `batch_size` parameter
   - LSTM: Change from 64 to 32 or 16
   - BERT: Change from 8 to 4 or 2

2. **Reduce sequence length**:

   - LSTM: Change `max_len` from 500 to 300
   - BERT: Change `max_len` from 512 to 256

3. **Use CPU only**:
   - Set `CUDA_VISIBLE_DEVICES=""` before running

### Missing NLTK Data

```bash
python -c "import nltk; nltk.download('all')"
```

### TensorFlow/PyTorch Issues

Make sure you have compatible versions:

```bash
pip install --upgrade tensorflow torch transformers
```

## Tips for Best Results

1. **Start with Logistic Regression** - It's fast and gives you a baseline
2. **Use GPU for deep learning models** - LSTM and BERT benefit greatly from GPU
3. **Monitor memory usage** - Deep learning models can be memory-intensive
4. **Save intermediate results** - Use `--skip-preprocessing` and `--skip-features` to save time
5. **Experiment with hyperparameters** - Edit model files to tune parameters

## Next Steps

1. Review the evaluation report in `results/evaluation_report.txt`
2. Compare model performance in visualizations
3. Use the best model for predictions with `predict.py`
4. Consider ensemble methods combining multiple models
5. Retrain periodically with new data

## Support

For issues or questions:

1. Check the README.md for detailed documentation
2. Review the code comments in each module
3. Examine the evaluation report for insights
