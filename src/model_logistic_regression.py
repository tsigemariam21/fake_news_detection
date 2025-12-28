"""
Stage 4: Model Building - Logistic Regression (Baseline)
Traditional machine learning approach for fake news detection.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime


class LogisticRegressionModel:
    """Logistic Regression model for fake news detection."""
    
    def __init__(self, C=1.0, max_iter=1000):
        """
        Initialize Logistic Regression model.
        
        Args:
            C: Inverse of regularization strength
            max_iter: Maximum number of iterations
        """
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=42,
            solver='liblinear',
            verbose=1
        )
        self.results = {}
        
    def train(self, X_train, y_train):
        """
        Train the logistic regression model.
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print("\n" + "="*60)
        print("TRAINING LOGISTIC REGRESSION MODEL")
        print("="*60)
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Features: {X_train.shape[1]}")
        
        self.model.fit(X_train, y_train)
        
        print("✓ Training complete!")
        
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Features to predict on
            
        Returns:
            Predictions
        """
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Features to predict on
            
        Returns:
            Prediction probabilities
        """
        return self.model.predict_proba(X)
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate model performance.
        
        Args:
            X: Features
            y: True labels
            dataset_name: Name of the dataset (for logging)
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING ON {dataset_name.upper()} SET")
        print(f"{'='*60}")
        
        # Make predictions
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='binary'),
            'recall': recall_score(y, y_pred, average='binary'),
            'f1_score': f1_score(y, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y, y_pred_proba),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
            'classification_report': classification_report(
                y, y_pred, 
                target_names=['Fake', 'True'],
                output_dict=True
            )
        }
        
        # Print metrics
        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"              Fake    True")
        print(f"Actual Fake   {metrics['confusion_matrix'][0][0]:5d}   {metrics['confusion_matrix'][0][1]:5d}")
        print(f"       True   {metrics['confusion_matrix'][1][0]:5d}   {metrics['confusion_matrix'][1][1]:5d}")
        
        print(f"\nClassification Report:")
        print(classification_report(y, y_pred, target_names=['Fake', 'True']))
        
        self.results[dataset_name.lower()] = metrics
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, output_path='results/lr_confusion_matrix.png'):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            output_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Fake', 'True'],
                   yticklabels=['Fake', 'True'])
        plt.title('Confusion Matrix - Logistic Regression', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrix saved to: {output_path}")
    
    def plot_roc_curve(self, y_true, y_pred_proba, output_path='results/lr_roc_curve.png'):
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_pred_proba: Prediction probabilities
            output_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Logistic Regression', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ ROC curve saved to: {output_path}")
    
    def get_feature_importance(self, feature_names, top_n=20):
        """
        Get top important features.
        
        Args:
            feature_names: Names of features
            top_n: Number of top features to return
            
        Returns:
            DataFrame with top features
        """
        if hasattr(self.model, 'coef_'):
            coefficients = self.model.coef_[0]
            
            # Get top positive and negative coefficients
            top_positive_idx = np.argsort(coefficients)[-top_n:][::-1]
            top_negative_idx = np.argsort(coefficients)[:top_n]
            
            print(f"\nTop {top_n} features indicating TRUE news:")
            for idx in top_positive_idx:
                if idx < len(feature_names):
                    print(f"  {feature_names[idx]}: {coefficients[idx]:.4f}")
            
            print(f"\nTop {top_n} features indicating FAKE news:")
            for idx in top_negative_idx:
                if idx < len(feature_names):
                    print(f"  {feature_names[idx]}: {coefficients[idx]:.4f}")
    
    def save_model(self, output_path='models/logistic_regression_model.pkl'):
        """Save the trained model."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(self.model, output_path)
        print(f"\n✓ Model saved to: {output_path}")
    
    def save_results(self, output_path='results/logistic_regression_results.json'):
        """Save evaluation results."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        results_to_save = {
            'model': 'Logistic Regression',
            'timestamp': datetime.now().isoformat(),
            'results': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_to_save, f, indent=4)
        
        print(f"✓ Results saved to: {output_path}")
    
    def load_model(self, model_path='models/logistic_regression_model.pkl'):
        """Load a previously trained model."""
        self.model = joblib.load(model_path)
        print(f"✓ Model loaded from: {model_path}")


def main():
    """Main function to train and evaluate Logistic Regression model."""
    print("\n" + "="*60)
    print("LOGISTIC REGRESSION - FAKE NEWS DETECTION")
    print("="*60)
    
    # Load preprocessed data and features
    print("\nLoading data and features...")
    data_splits = joblib.load('dataset/data_splits.pkl')
    tfidf_features = joblib.load('dataset/tfidf_features.pkl')
    
    # Initialize model
    lr_model = LogisticRegressionModel(C=1.0, max_iter=1000)
    
    # Train model
    lr_model.train(tfidf_features['train'], data_splits['y_train'])
    
    # Evaluate on validation set
    val_metrics = lr_model.evaluate(
        tfidf_features['val'], 
        data_splits['y_val'], 
        'Validation'
    )
    
    # Evaluate on test set
    test_metrics = lr_model.evaluate(
        tfidf_features['test'], 
        data_splits['y_test'], 
        'Test'
    )
    
    # Generate visualizations
    y_test_pred = lr_model.predict(tfidf_features['test'])
    y_test_proba = lr_model.predict_proba(tfidf_features['test'])[:, 1]
    
    lr_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
    lr_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
    
    # Get feature importance
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    feature_names = vectorizer.get_feature_names_out()
    lr_model.get_feature_importance(feature_names, top_n=15)
    
    # Save model and results
    lr_model.save_model()
    lr_model.save_results()
    
    print("\n" + "="*60)
    print("✓ LOGISTIC REGRESSION MODEL COMPLETE!")
    print("="*60)
    
    return lr_model, test_metrics


if __name__ == "__main__":
    main()
