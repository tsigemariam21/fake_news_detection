"""
Main Script - Fake News Detection Pipeline
Orchestrates the entire 5-stage process for fake news detection.
"""

import os
import sys
import argparse
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model_logistic_regression import LogisticRegressionModel
from src.model_lstm import LSTMModel
from src.model_bert import BERTModel
from src.evaluation import ModelEvaluator

import joblib
import warnings
warnings.filterwarnings('ignore')


def print_banner(text):
    """Print a formatted banner."""
    print("\n" + "="*80)
    print(text.center(80))
    print("="*80 + "\n")


def stage1_problem_definition():
    """Stage 1: Define the problem."""
    print_banner("STAGE 1: PROBLEM DEFINITION")
    
    print("Objective: Detect whether news articles are REAL or FAKE")
    print("\nApproach:")
    print("  - Binary classification problem")
    print("  - Input: News article text")
    print("  - Output: Fake (0) or True (1)")
    print("  - Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC")
    
    input("\nPress Enter to continue to Stage 2...")


def stage2_data_preprocessing():
    """Stage 2: Collect and preprocess data."""
    print_banner("STAGE 2: DATA COLLECTION & PREPROCESSING")
    
    print("Tasks:")
    print("  ✓ Load Fake.csv and True.csv")
    print("  ✓ Text cleaning (remove URLs, special characters, etc.)")
    print("  ✓ Tokenization and lemmatization")
    print("  ✓ Remove stopwords")
    print("  ✓ Train/validation/test split (70/10/20)")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.preprocess_dataset()
    
    # Get statistics
    stats = preprocessor.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Split data
    data_splits = preprocessor.split_data()
    
    # Save preprocessed data
    print("\nSaving preprocessed data...")
    df.to_csv('dataset/preprocessed_data.csv', index=False)
    joblib.dump(data_splits, 'dataset/data_splits.pkl')
    print("✓ Data saved!")
    
    input("\nPress Enter to continue to Stage 3...")
    
    return preprocessor, data_splits


def stage3_feature_engineering(data_splits):
    """Stage 3: Feature engineering."""
    print_banner("STAGE 3: FEATURE ENGINEERING")
    
    print("Extracting features for traditional ML models...")
    print("  ✓ TF-IDF features (10,000 max features, 1-2 grams)")
    print("  ✓ Count-based features (Bag of Words)")
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer(max_features=10000, ngram_range=(1, 2))
    
    # Extract TF-IDF features
    tfidf_features = feature_engineer.extract_tfidf_features(
        data_splits['X_train'],
        data_splits['X_val'],
        data_splits['X_test']
    )
    
    # Save features
    print("\nSaving features...")
    joblib.dump(tfidf_features, 'dataset/tfidf_features.pkl')
    feature_engineer.save_vectorizers()
    print("✓ Features saved!")
    
    input("\nPress Enter to continue to Stage 4...")
    
    return feature_engineer, tfidf_features


def stage4_model_building(data_splits, tfidf_features, models_to_train):
    """Stage 4: Build and train models."""
    print_banner("STAGE 4: MODEL BUILDING")
    
    results = {}
    
    # Logistic Regression
    if 'lr' in models_to_train:
        print("\n" + "-"*80)
        print("Training Logistic Regression (Baseline Model)")
        print("-"*80)
        
        lr_model = LogisticRegressionModel(C=1.0, max_iter=1000)
        lr_model.train(tfidf_features['train'], data_splits['y_train'])
        
        val_metrics = lr_model.evaluate(tfidf_features['val'], data_splits['y_val'], 'Validation')
        test_metrics = lr_model.evaluate(tfidf_features['test'], data_splits['y_test'], 'Test')
        
        # Visualizations
        y_test_pred = lr_model.predict(tfidf_features['test'])
        y_test_proba = lr_model.predict_proba(tfidf_features['test'])[:, 1]
        lr_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
        lr_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
        
        # Save
        lr_model.save_model()
        lr_model.save_results()
        
        results['Logistic Regression'] = test_metrics
        print("\n✓ Logistic Regression complete!")
    
    # LSTM
    if 'lstm' in models_to_train:
        print("\n" + "-"*80)
        print("Training LSTM (Deep Learning Model)")
        print("-"*80)
        
        lstm_model = LSTMModel(max_words=10000, max_len=500, embedding_dim=128)
        
        sequences = lstm_model.prepare_sequences(
            data_splits['X_train'],
            data_splits['X_val'],
            data_splits['X_test']
        )
        
        lstm_model.build_model(lstm_units=128)
        lstm_model.train(
            sequences['train'], data_splits['y_train'],
            sequences['val'], data_splits['y_val'],
            epochs=10, batch_size=64
        )
        
        lstm_model.plot_training_history()
        
        val_metrics = lstm_model.evaluate(sequences['val'], data_splits['y_val'], 'Validation')
        test_metrics = lstm_model.evaluate(sequences['test'], data_splits['y_test'], 'Test')
        
        # Visualizations
        y_test_pred = lstm_model.predict(sequences['test'])
        y_test_proba = lstm_model.predict_proba(sequences['test'])
        lstm_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
        lstm_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
        
        # Save
        lstm_model.save_model()
        lstm_model.save_results()
        
        results['LSTM'] = test_metrics
        print("\n✓ LSTM complete!")
    
    # BERT
    if 'bert' in models_to_train:
        print("\n" + "-"*80)
        print("Training BERT (State-of-the-art Transformer)")
        print("-"*80)
        
        bert_model = BERTModel(model_name='bert-base-uncased', max_len=512)
        
        train_loader = bert_model.create_data_loader(
            data_splits['X_train'], data_splits['y_train'],
            batch_size=8, shuffle=True
        )
        val_loader = bert_model.create_data_loader(
            data_splits['X_val'], data_splits['y_val'],
            batch_size=8, shuffle=False
        )
        test_loader = bert_model.create_data_loader(
            data_splits['X_test'], data_splits['y_test'],
            batch_size=8, shuffle=False
        )
        
        bert_model.train(train_loader, val_loader, epochs=3, learning_rate=2e-5)
        bert_model.plot_training_history()
        
        val_metrics = bert_model.evaluate(val_loader, data_splits['y_val'], 'Validation')
        test_metrics = bert_model.evaluate(test_loader, data_splits['y_test'], 'Test')
        
        # Visualizations
        y_test_pred, y_test_proba = bert_model.predict(test_loader)
        bert_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
        bert_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
        
        # Save
        bert_model.save_model()
        bert_model.save_results()
        
        results['BERT'] = test_metrics
        print("\n✓ BERT complete!")
    
    input("\nPress Enter to continue to Stage 5...")
    
    return results


def stage5_evaluation():
    """Stage 5: Performance evaluation and comparison."""
    print_banner("STAGE 5: PERFORMANCE EVALUATION")
    
    print("Comparing all models...")
    print("  ✓ Accuracy")
    print("  ✓ Precision")
    print("  ✓ Recall")
    print("  ✓ F1-Score")
    print("  ✓ ROC-AUC")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load results
    evaluator.load_results()
    
    # Create comparison table
    evaluator.create_comparison_table()
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    evaluator.plot_model_comparison()
    evaluator.plot_confusion_matrices_comparison()
    evaluator.plot_metrics_radar()
    
    # Generate report
    evaluator.generate_report()
    evaluator.save_comparison_csv()
    
    print("\n✓ Evaluation complete!")
    
    return evaluator


def main():
    """Main function to run the entire pipeline."""
    parser = argparse.ArgumentParser(description='Fake News Detection Pipeline')
    parser.add_argument('--models', type=str, default='lr,lstm,bert',
                       help='Models to train (comma-separated): lr,lstm,bert')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip preprocessing if already done')
    parser.add_argument('--skip-features', action='store_true',
                       help='Skip feature engineering if already done')
    parser.add_argument('--evaluate-only', action='store_true',
                       help='Only run evaluation on existing models')
    
    args = parser.parse_args()
    
    # Parse models to train
    models_to_train = [m.strip() for m in args.models.split(',')]
    
    print_banner("FAKE NEWS DETECTION - 5-STAGE PIPELINE")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Models to train: {', '.join(models_to_train)}")
    
    # Stage 1: Problem Definition
    stage1_problem_definition()
    
    if args.evaluate_only:
        # Skip to evaluation
        stage5_evaluation()
    else:
        # Stage 2: Data Preprocessing
        if args.skip_preprocessing and os.path.exists('dataset/data_splits.pkl'):
            print_banner("STAGE 2: LOADING PREPROCESSED DATA")
            data_splits = joblib.load('dataset/data_splits.pkl')
            print("✓ Loaded preprocessed data from dataset/data_splits.pkl")
        else:
            preprocessor, data_splits = stage2_data_preprocessing()
        
        # Stage 3: Feature Engineering
        if args.skip_features and os.path.exists('dataset/tfidf_features.pkl'):
            print_banner("STAGE 3: LOADING FEATURES")
            tfidf_features = joblib.load('dataset/tfidf_features.pkl')
            print("✓ Loaded features from dataset/tfidf_features.pkl")
        else:
            feature_engineer, tfidf_features = stage3_feature_engineering(data_splits)
        
        # Stage 4: Model Building
        results = stage4_model_building(data_splits, tfidf_features, models_to_train)
        
        # Stage 5: Evaluation
        evaluator = stage5_evaluation()
    
    # Final summary
    print_banner("PIPELINE COMPLETE!")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nAll results saved in:")
    print("  📁 models/     - Trained models")
    print("  📁 results/    - Evaluation results and visualizations")
    print("  📁 dataset/    - Preprocessed data and features")
    print("\nNext steps:")
    print("  1. Review results in results/evaluation_report.txt")
    print("  2. Check visualizations in results/")
    print("  3. Use the best model for predictions")
    print("\n✓ All done!")


if __name__ == "__main__":
    main()
