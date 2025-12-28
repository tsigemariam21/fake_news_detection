"""
Stage 5: Performance Evaluation
Compare all models and generate comprehensive evaluation reports.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime


class ModelEvaluator:
    """Evaluate and compare multiple models."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.models_results = {}
        
    def load_results(self, results_dir='results'):
        """
        Load results from all models.
        
        Args:
            results_dir: Directory containing results JSON files
        """
        print("Loading model results...")
        
        result_files = {
            'Logistic Regression': 'logistic_regression_results.json',
            'LSTM': 'lstm_results.json',
            'BERT': 'bert_results.json'
        }
        
        for model_name, filename in result_files.items():
            filepath = os.path.join(results_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    self.models_results[model_name] = json.load(f)
                print(f"✓ Loaded {model_name} results")
            else:
                print(f"⚠ {model_name} results not found at {filepath}")
        
        return self.models_results
    
    def create_comparison_table(self):
        """
        Create comparison table of all models.
        
        Returns:
            DataFrame with model comparisons
        """
        print("\n" + "="*80)
        print("MODEL COMPARISON TABLE")
        print("="*80)
        
        comparison_data = []
        
        for model_name, results in self.models_results.items():
            if 'results' in results and 'test' in results['results']:
                test_results = results['results']['test']
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': test_results['accuracy'],
                    'Precision': test_results['precision'],
                    'Recall': test_results['recall'],
                    'F1-Score': test_results['f1_score'],
                    'ROC-AUC': test_results['roc_auc']
                })
        
        df = pd.DataFrame(comparison_data)
        
        if not df.empty:
            # Sort by F1-Score
            df = df.sort_values('F1-Score', ascending=False)
            
            print("\n" + df.to_string(index=False))
            print("\n")
            
            # Highlight best scores
            print("Best Scores:")
            for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
                best_idx = df[metric].idxmax()
                best_model = df.loc[best_idx, 'Model']
                best_score = df.loc[best_idx, metric]
                print(f"  {metric:12s}: {best_model:20s} ({best_score:.4f})")
        
        return df
    
    def plot_model_comparison(self, output_path='results/model_comparison.png'):
        """
        Plot comparison of all models.
        
        Args:
            output_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        comparison_data = []
        
        for model_name, results in self.models_results.items():
            if 'results' in results and 'test' in results['results']:
                test_results = results['results']['test']
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': test_results['accuracy'],
                    'Precision': test_results['precision'],
                    'Recall': test_results['recall'],
                    'F1-Score': test_results['f1_score'],
                    'ROC-AUC': test_results['roc_auc']
                })
        
        if not comparison_data:
            print("No data available for comparison plot")
            return
        
        df = pd.DataFrame(comparison_data)
        
        # Create grouped bar chart
        fig, ax = plt.subplots(figsize=(14, 8))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        x = np.arange(len(metrics))
        width = 0.25
        
        colors = ['#3498db', '#2ecc71', '#9b59b6']
        
        for i, (_, row) in enumerate(df.iterrows()):
            values = [row[metric] for metric in metrics]
            offset = width * (i - len(df) / 2 + 0.5)
            ax.bar(x + offset, values, width, label=row['Model'], 
                  color=colors[i % len(colors)], alpha=0.8)
        
        ax.set_xlabel('Metrics', fontsize=14, fontweight='bold')
        ax.set_ylabel('Score', fontsize=14, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=12)
        ax.legend(fontsize=12, loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        # Add value labels on bars
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', fontsize=9, padding=3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Model comparison plot saved to: {output_path}")
    
    def plot_confusion_matrices_comparison(self, output_path='results/confusion_matrices_comparison.png'):
        """
        Plot confusion matrices of all models side by side.
        
        Args:
            output_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        n_models = len(self.models_results)
        if n_models == 0:
            print("No models to compare")
            return
        
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        cmaps = ['Blues', 'Greens', 'Purples']
        
        for idx, (model_name, results) in enumerate(self.models_results.items()):
            if 'results' in results and 'test' in results['results']:
                cm = np.array(results['results']['test']['confusion_matrix'])
                
                sns.heatmap(cm, annot=True, fmt='d', cmap=cmaps[idx % len(cmaps)],
                           xticklabels=['Fake', 'True'],
                           yticklabels=['Fake', 'True'],
                           ax=axes[idx], cbar=True)
                
                axes[idx].set_title(f'{model_name}\nAccuracy: {results["results"]["test"]["accuracy"]:.4f}',
                                   fontsize=12, fontweight='bold')
                axes[idx].set_ylabel('Actual', fontsize=11)
                axes[idx].set_xlabel('Predicted', fontsize=11)
        
        plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrices comparison saved to: {output_path}")
    
    def plot_metrics_radar(self, output_path='results/metrics_radar.png'):
        """
        Create radar chart comparing models.
        
        Args:
            output_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        colors = ['#3498db', '#2ecc71', '#9b59b6']
        
        for idx, (model_name, results) in enumerate(self.models_results.items()):
            if 'results' in results and 'test' in results['results']:
                test_results = results['results']['test']
                values = [test_results[metric.lower().replace('-', '_')] for metric in metrics]
                values += values[:1]
                
                ax.plot(angles, values, 'o-', linewidth=2, label=model_name, 
                       color=colors[idx % len(colors)])
                ax.fill(angles, values, alpha=0.15, color=colors[idx % len(colors)])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_title('Model Performance Radar Chart', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Metrics radar chart saved to: {output_path}")
    
    def generate_report(self, output_path='results/evaluation_report.txt'):
        """
        Generate comprehensive text report.
        
        Args:
            output_path: Path to save the report
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("FAKE NEWS DETECTION - COMPREHENSIVE EVALUATION REPORT\n")
            f.write("="*80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n\n")
            
            # Model summaries
            for model_name, results in self.models_results.items():
                f.write(f"\n{'='*80}\n")
                f.write(f"{model_name.upper()}\n")
                f.write(f"{'='*80}\n\n")
                
                if 'results' in results and 'test' in results['results']:
                    test_results = results['results']['test']
                    
                    f.write(f"Test Set Performance:\n")
                    f.write(f"  Accuracy:  {test_results['accuracy']:.4f}\n")
                    f.write(f"  Precision: {test_results['precision']:.4f}\n")
                    f.write(f"  Recall:    {test_results['recall']:.4f}\n")
                    f.write(f"  F1-Score:  {test_results['f1_score']:.4f}\n")
                    f.write(f"  ROC-AUC:   {test_results['roc_auc']:.4f}\n\n")
                    
                    f.write(f"Confusion Matrix:\n")
                    cm = test_results['confusion_matrix']
                    f.write(f"                Predicted\n")
                    f.write(f"              Fake    True\n")
                    f.write(f"Actual Fake   {cm[0][0]:5d}   {cm[0][1]:5d}\n")
                    f.write(f"       True   {cm[1][0]:5d}   {cm[1][1]:5d}\n\n")
            
            # Best model
            f.write(f"\n{'='*80}\n")
            f.write(f"BEST MODEL SELECTION\n")
            f.write(f"{'='*80}\n\n")
            
            best_f1 = 0
            best_model = None
            
            for model_name, results in self.models_results.items():
                if 'results' in results and 'test' in results['results']:
                    f1 = results['results']['test']['f1_score']
                    if f1 > best_f1:
                        best_f1 = f1
                        best_model = model_name
            
            if best_model:
                f.write(f"Based on F1-Score, the best model is: {best_model}\n")
                f.write(f"F1-Score: {best_f1:.4f}\n\n")
            
            # Recommendations
            f.write(f"\n{'='*80}\n")
            f.write(f"RECOMMENDATIONS\n")
            f.write(f"{'='*80}\n\n")
            f.write("1. For production deployment, consider the trade-off between:\n")
            f.write("   - Model performance (BERT typically performs best)\n")
            f.write("   - Inference speed (Logistic Regression is fastest)\n")
            f.write("   - Resource requirements (BERT requires more memory/compute)\n\n")
            f.write("2. Consider ensemble methods combining multiple models\n\n")
            f.write("3. Regularly retrain models with new data to maintain performance\n\n")
            f.write("4. Monitor for concept drift in production\n\n")
        
        print(f"\n✓ Evaluation report saved to: {output_path}")
    
    def save_comparison_csv(self, output_path='results/model_comparison.csv'):
        """Save comparison table as CSV."""
        df = self.create_comparison_table()
        if not df.empty:
            df.to_csv(output_path, index=False)
            print(f"✓ Comparison CSV saved to: {output_path}")


def main():
    """Main function to evaluate and compare all models."""
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*80)
    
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
    
    # Save CSV
    evaluator.save_comparison_csv()
    
    print("\n" + "="*80)
    print("✓ EVALUATION COMPLETE!")
    print("="*80)
    print("\nAll results saved in the 'results/' directory:")
    print("  - model_comparison.png")
    print("  - confusion_matrices_comparison.png")
    print("  - metrics_radar.png")
    print("  - evaluation_report.txt")
    print("  - model_comparison.csv")
    
    return evaluator


if __name__ == "__main__":
    main()
