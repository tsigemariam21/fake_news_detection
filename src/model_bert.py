"""
Stage 4: Model Building - BERT (State-of-the-art Transformer)
Transformer-based approach using BERT for fake news detection.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    AdamW, get_linear_schedule_with_warmup
)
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
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class NewsDataset(Dataset):
    """Custom Dataset for news articles."""
    
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class BERTModel:
    """BERT model for fake news detection."""
    
    def __init__(self, model_name='bert-base-uncased', max_len=512):
        """
        Initialize BERT model.
        
        Args:
            model_name: Pre-trained BERT model name
            max_len: Maximum sequence length
        """
        self.model_name = model_name
        self.max_len = max_len
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Initialize tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            output_attentions=False,
            output_hidden_states=False
        )
        self.model.to(self.device)
        
        self.results = {}
        self.training_stats = []
        
    def create_data_loader(self, texts, labels, batch_size=16, shuffle=True):
        """
        Create DataLoader for training/evaluation.
        
        Args:
            texts: Text data
            labels: Labels
            batch_size: Batch size
            shuffle: Whether to shuffle data
            
        Returns:
            DataLoader
        """
        dataset = NewsDataset(
            texts=texts,
            labels=labels,
            tokenizer=self.tokenizer,
            max_len=self.max_len
        )
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train(self, train_loader, val_loader, epochs=3, learning_rate=2e-5):
        """
        Train the BERT model.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Number of training epochs
            learning_rate: Learning rate
        """
        print("\n" + "="*60)
        print("TRAINING BERT MODEL")
        print("="*60)
        
        # Optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=learning_rate, eps=1e-8)
        
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )
        
        best_val_accuracy = 0
        
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"{'='*60}")
            
            # Training
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            progress_bar = tqdm(train_loader, desc='Training')
            for batch in progress_bar:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                # Calculate accuracy
                preds = torch.argmax(logits, dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)
                train_loss += loss.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{train_correct/train_total:.4f}'
                })
            
            avg_train_loss = train_loss / len(train_loader)
            train_accuracy = train_correct / train_total
            
            # Validation
            val_accuracy, val_loss = self._evaluate_epoch(val_loader)
            
            print(f"\nTrain Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}")
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                torch.save(self.model.state_dict(), 'models/bert_best_model.pt')
                print(f"✓ Best model saved! (Val Acc: {val_accuracy:.4f})")
            
            # Store training stats
            self.training_stats.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_accuracy': train_accuracy,
                'val_loss': val_loss,
                'val_accuracy': val_accuracy
            })
        
        print("\n✓ Training complete!")
        
        # Load best model
        self.model.load_state_dict(torch.load('models/bert_best_model.pt'))
    
    def _evaluate_epoch(self, data_loader):
        """Evaluate model for one epoch."""
        self.model.eval()
        
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Validation'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(data_loader)
        accuracy = correct / total
        
        return accuracy, avg_loss
    
    def predict(self, data_loader):
        """
        Make predictions.
        
        Args:
            data_loader: DataLoader
            
        Returns:
            Predictions and probabilities
        """
        self.model.eval()
        
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Predicting'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs[:, 1].cpu().numpy())
        
        return np.array(predictions), np.array(probabilities)
    
    def evaluate(self, data_loader, y_true, dataset_name='Test'):
        """
        Evaluate model performance.
        
        Args:
            data_loader: DataLoader
            y_true: True labels
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"EVALUATING ON {dataset_name.upper()} SET")
        print(f"{'='*60}")
        
        # Make predictions
        y_pred, y_pred_proba = self.predict(data_loader)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='binary'),
            'recall': recall_score(y_true, y_pred, average='binary'),
            'f1_score': f1_score(y_true, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(
                y_true, y_pred,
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
        print(classification_report(y_true, y_pred, target_names=['Fake', 'True']))
        
        self.results[dataset_name.lower()] = metrics
        
        return metrics
    
    def plot_training_history(self, output_path='results/bert_training_history.png'):
        """Plot training history."""
        if not self.training_stats:
            print("No training history available!")
            return
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        epochs = [stat['epoch'] for stat in self.training_stats]
        train_acc = [stat['train_accuracy'] for stat in self.training_stats]
        val_acc = [stat['val_accuracy'] for stat in self.training_stats]
        train_loss = [stat['train_loss'] for stat in self.training_stats]
        val_loss = [stat['val_loss'] for stat in self.training_stats]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot accuracy
        axes[0].plot(epochs, train_acc, label='Train Accuracy', linewidth=2, marker='o')
        axes[0].plot(epochs, val_acc, label='Val Accuracy', linewidth=2, marker='o')
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Plot loss
        axes[1].plot(epochs, train_loss, label='Train Loss', linewidth=2, marker='o')
        axes[1].plot(epochs, val_loss, label='Val Loss', linewidth=2, marker='o')
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Training history saved to: {output_path}")
    
    def plot_confusion_matrix(self, y_true, y_pred, output_path='results/bert_confusion_matrix.png'):
        """Plot confusion matrix."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                   xticklabels=['Fake', 'True'],
                   yticklabels=['Fake', 'True'])
        plt.title('Confusion Matrix - BERT', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrix saved to: {output_path}")
    
    def plot_roc_curve(self, y_true, y_pred_proba, output_path='results/bert_roc_curve.png'):
        """Plot ROC curve."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='purple', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - BERT', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ ROC curve saved to: {output_path}")
    
    def save_model(self, model_path='models/bert_model.pt'):
        """Save the trained model."""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(self.model.state_dict(), model_path)
        print(f"✓ Model saved to: {model_path}")
    
    def save_results(self, output_path='results/bert_results.json'):
        """Save evaluation results."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        results_to_save = {
            'model': 'BERT',
            'model_name': self.model_name,
            'timestamp': datetime.now().isoformat(),
            'training_stats': self.training_stats,
            'results': self.results
        }
        
        with open(output_path, 'w') as f:
            json.dump(results_to_save, f, indent=4)
        
        print(f"✓ Results saved to: {output_path}")


def main():
    """Main function to train and evaluate BERT model."""
    print("\n" + "="*60)
    print("BERT - FAKE NEWS DETECTION")
    print("="*60)
    
    # Load preprocessed data
    print("\nLoading data...")
    data_splits = joblib.load('dataset/data_splits.pkl')
    
    # Initialize BERT model
    bert_model = BERTModel(model_name='bert-base-uncased', max_len=512)
    
    # Create data loaders (use smaller batch size for BERT due to memory)
    print("\nCreating data loaders...")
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
    
    # Train model
    bert_model.train(train_loader, val_loader, epochs=3, learning_rate=2e-5)
    
    # Plot training history
    bert_model.plot_training_history()
    
    # Evaluate on validation set
    val_metrics = bert_model.evaluate(val_loader, data_splits['y_val'], 'Validation')
    
    # Evaluate on test set
    test_metrics = bert_model.evaluate(test_loader, data_splits['y_test'], 'Test')
    
    # Generate visualizations
    y_test_pred, y_test_proba = bert_model.predict(test_loader)
    
    bert_model.plot_confusion_matrix(data_splits['y_test'], y_test_pred)
    bert_model.plot_roc_curve(data_splits['y_test'], y_test_proba)
    
    # Save model and results
    bert_model.save_model()
    bert_model.save_results()
    
    print("\n" + "="*60)
    print("✓ BERT MODEL COMPLETE!")
    print("="*60)
    
    return bert_model, test_metrics


if __name__ == "__main__":
    main()
