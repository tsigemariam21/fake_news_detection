"""
Stage 4: Model Building - LSTM (Deep Learning)
Deep learning approach using LSTM for fake news detection.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, Bidirectional, 
    SpatialDropout1D, GlobalMaxPooling1D
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import json
from datetime import datetime


class LSTMModel:
    """LSTM model for fake news detection."""
    
    def __init__(self, max_words=10000, max_len=500, embedding_dim=128):
        """
        Initialize LSTM model.
        
        Args:
            max_words: Maximum number of words in vocabulary
            max_len: Maximum sequence length
            embedding_dim: Dimension of word embeddings
        """
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = None
        self.model = None
        self.history = None
        self.results = {}
        
    def prepare_sequences(self, X_train, X_val=None, X_test=None):
        """
        Tokenize and pad sequences.
        
        Args:
            X_train: Training text data
            X_val: Validation text data
            X_test: Test text data
            
        Returns:
            Dictionary with padded sequences
        """
        print("\nPreparing sequences for LSTM...")
        
        # Initialize and fit tokenizer
        self.tokenizer = Tokenizer(num_words=self.max_words, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(X_train)
        
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        print(f"Using top {self.max_words} words")
        
        # Convert texts to sequences
        X_train_seq = self.tokenizer.texts_to_sequences(X_train)
        X_train_pad = pad_sequences(X_train_seq, maxlen=self.max_len, padding='post')
        
        sequences = {'train': X_train_pad}
        
        if X_val is not None:
            X_val_seq = self.tokenizer.texts_to_sequences(X_val)
            X_val_pad = pad_sequences(X_val_seq, maxlen=self.max_len, padding='post')
            sequences['val'] = X_val_pad
        
        if X_test is not None:
            X_test_seq = self.tokenizer.texts_to_sequences(X_test)
            X_test_pad = pad_sequences(X_test_seq, maxlen=self.max_len, padding='post')
            sequences['test'] = X_test_pad
        
        print(f"Sequence shape: {X_train_pad.shape}")
        
        return sequences
    
    def build_model(self, lstm_units=128):
        """
        Build LSTM architecture.
        
        Args:
            lstm_units: Number of LSTM units
        """
        print("\nBuilding LSTM model...")
        
        self.model = Sequential([
            # Embedding layer
            Embedding(
                input_dim=self.max_words,
                output_dim=self.embedding_dim,
                input_length=self.max_len
            ),
            SpatialDropout1D(0.2),
            
            # Bidirectional LSTM layers
            Bidirectional(LSTM(lstm_units, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)),
            Bidirectional(LSTM(lstm_units // 2, dropout=0.2, recurrent_dropout=0.2)),
            
            # Dense layers
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(32, activation='relu'),
            Dropout(0.3),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        
        print("\nModel Architecture:")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=10, batch_size=64):
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
        """
        print("\n" + "="*60)
        print("TRAINING LSTM MODEL")
        print("="*60)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'models/lstm_best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✓ Training complete!")
        
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Sequences to predict on
            
        Returns:
            Binary predictions
        """
        predictions = self.model.predict(X)
        return (predictions > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        """
        Get prediction probabilities.
        
        Args:
            X: Sequences to predict on
            
        Returns:
            Prediction probabilities
        """
        return self.model.predict(X).flatten()
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate model performance.
        
        Args:
            X: Sequences
            y: True labels
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING ON {dataset_name.upper()} SET")
        print(f"{'='*60}")
        
        # Make predictions
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)
        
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
    
    def plot_training_history(self, output_path='results/lstm_training_history.png'):
        """Plot training history."""
        if self.history is None:
            print("No training history available!")
            return
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Train Accuracy', linewidth=2)
        axes[0].plot(self.history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Train Loss', linewidth=2)
        axes[1].plot(self.history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Training history saved to: {output_path}")
    
    def plot_confusion_matrix(self, y_true, y_pred, output_path='results/lstm_confusion_matrix.png'):
        """Plot confusion matrix."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                   xticklabels=['Fake', 'True'],
                   yticklabels=['Fake', 'True'])
        plt.title('Confusion Matrix - LSTM', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrix saved to: {output_path}")
    
    def plot_roc_curve(self, y_true, y_pred_proba, output_path='results/lstm_roc_curve.png'):
        """Plot ROC curve."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='green', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - LSTM', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ ROC curve saved to: {output_path}")
    
    def save_model(self, model_path='models/lstm_model.h5', tokenizer_path='models/lstm_tokenizer.pkl'):
        """Save the trained model and tokenizer."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        self.model.save(model_path)
        print(f"✓ Model saved to: {model_path}")
        
        joblib.dump(self.tokenizer, tokenizer_path)
        print(f"✓ Tokenizer saved to: {tokenizer_path}")
    
    def save_results(self, output_path='results/lstm_results.json'):
        """Save evaluation results."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        results_to_save = {
            'model': 'LSTM',
            'timestamp': datetime.now().isoformat(),
            'hyperparameters': {
                'max_words': self.max_words,
                'max_len': self.max_len,
                'embedding_dim': self.embedding_dim
            },
            'results': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_to_save, f, indent=4)
        
        print(f"✓ Results saved to: {output_path}")
    
    def load_model(self, model_path='models/lstm_model.h5', tokenizer_path='models/lstm_tokenizer.pkl'):
        """Load a previously trained model."""
        self.model = keras.models.load_model(model_path)
        self.tokenizer = joblib.load(tokenizer_path)
        print(f"✓ Model loaded from: {model_path}")
        print(f"✓ Tokenizer loaded from: {tokenizer_path}")


def main():
    """Main function to train and evaluate LSTM model."""
    print("\n" + "="*60)
    print("LSTM - FAKE NEWS DETECTION")
    print("="*60)
    
    # Load preprocessed data
    print("\nLoading data...")
    data_splits = joblib.load('dataset/data_splits.pkl')
    
    # Initialize LSTM model
    lstm_model = LSTMModel(max_words=10000, max_len=500, embedding_dim=128)
    
    # Prepare sequences
    sequences = lstm_model.prepare_sequences(
        data_splits['X_train'],
        data_splits['X_val'],
        data_splits['X_test']
    )
    
    # Build model
    lstm_model.build_model(lstm_units=128)
    
    # Train model
    lstm_model.train(
        sequences['train'], data_splits['y_train'],
        sequences['val'], data_splits['y_val'],
        epochs=10,
        batch_size=64
    )
    
    # Plot training history
    lstm_model.plot_training_history()
    
    # Evaluate on validation set
    val_metrics = lstm_model.evaluate(sequences['val'], data_splits['y_val'], 'Validation')
    
    # Evaluate on test set
    test_metrics = lstm_model.evaluate(sequences['test'], data_splits['y_test'], 'Test')
    
    # Generate visualizations
    y_test_pred = lstm_model.predict(sequences['test'])
    y_test_proba = lstm_model.predict_proba(sequences['test'])
    
    lstm_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
    lstm_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
    
    # Save model and results
    lstm_model.save_model()
    lstm_model.save_results()
    
    print("\n" + "="*60)
    print("✓ LSTM MODEL COMPLETE!")
    print("="*60)
    
    return lstm_model, test_metrics


if __name__ == "__main__":
    main()
