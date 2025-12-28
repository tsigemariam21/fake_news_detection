"""
Feature Engineering for Traditional ML Models
Extract TF-IDF and other features for models like Logistic Regression.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
import joblib
import os


class FeatureEngineer:
    """Extract features from preprocessed text for ML models."""
    
    def __init__(self, max_features=10000, ngram_range=(1, 2)):
        """
        Initialize feature engineer.
        
        Args:
            max_features: Maximum number of features to extract
            ngram_range: Range of n-grams to consider
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        self.svd = None
        
    def extract_tfidf_features(self, X_train, X_val=None, X_test=None):
        """
        Extract TF-IDF features from text.
        
        Args:
            X_train: Training text data
            X_val: Validation text data (optional)
            X_test: Test text data (optional)
            
        Returns:
            Dictionary with TF-IDF features for each split
        """
        print("\nExtracting TF-IDF features...")
        
        # Initialize and fit vectorizer on training data
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        print(f"TF-IDF feature shape: {X_train_tfidf.shape}")
        print(f"Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        
        features = {'train': X_train_tfidf}
        
        if X_val is not None:
            X_val_tfidf = self.tfidf_vectorizer.transform(X_val)
            features['val'] = X_val_tfidf
            
        if X_test is not None:
            X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
            features['test'] = X_test_tfidf
        
        return features
    
    def extract_count_features(self, X_train, X_val=None, X_test=None):
        """
        Extract count-based features (Bag of Words).
        
        Args:
            X_train: Training text data
            X_val: Validation text data (optional)
            X_test: Test text data (optional)
            
        Returns:
            Dictionary with count features for each split
        """
        print("\nExtracting Count (BoW) features...")
        
        self.count_vectorizer = CountVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95
        )
        
        X_train_count = self.count_vectorizer.fit_transform(X_train)
        print(f"Count feature shape: {X_train_count.shape}")
        
        features = {'train': X_train_count}
        
        if X_val is not None:
            X_val_count = self.count_vectorizer.transform(X_val)
            features['val'] = X_val_count
            
        if X_test is not None:
            X_test_count = self.count_vectorizer.transform(X_test)
            features['test'] = X_test_count
        
        return features
    
    def apply_dimensionality_reduction(self, features, n_components=300):
        """
        Apply SVD for dimensionality reduction.
        
        Args:
            features: Dictionary with feature matrices
            n_components: Number of components to keep
            
        Returns:
            Dictionary with reduced features
        """
        print(f"\nApplying dimensionality reduction (SVD) to {n_components} components...")
        
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        
        reduced_features = {}
        reduced_features['train'] = self.svd.fit_transform(features['train'])
        
        print(f"Reduced feature shape: {reduced_features['train'].shape}")
        print(f"Explained variance ratio: {self.svd.explained_variance_ratio_.sum():.4f}")
        
        if 'val' in features:
            reduced_features['val'] = self.svd.transform(features['val'])
            
        if 'test' in features:
            reduced_features['test'] = self.svd.transform(features['test'])
        
        return reduced_features
    
    def get_top_features(self, n_top=20, label_names=['Fake', 'True']):
        """
        Get top features for each class.
        
        Args:
            n_top: Number of top features to return
            label_names: Names of the classes
            
        Returns:
            Dictionary with top features for each class
        """
        if self.tfidf_vectorizer is None:
            print("TF-IDF vectorizer not fitted yet!")
            return None
        
        feature_names = np.array(self.tfidf_vectorizer.get_feature_names_out())
        
        print(f"\nTop {n_top} features by TF-IDF score:")
        print("="*60)
        
        # This is a simplified version - for actual top features per class,
        # you'd need to train a model first and look at feature importances
        
        return feature_names
    
    def save_vectorizers(self, output_dir='models'):
        """Save fitted vectorizers for later use."""
        os.makedirs(output_dir, exist_ok=True)
        
        if self.tfidf_vectorizer is not None:
            joblib.dump(self.tfidf_vectorizer, 
                       f'{output_dir}/tfidf_vectorizer.pkl')
            print(f"Saved TF-IDF vectorizer to {output_dir}/tfidf_vectorizer.pkl")
        
        if self.count_vectorizer is not None:
            joblib.dump(self.count_vectorizer, 
                       f'{output_dir}/count_vectorizer.pkl')
            print(f"Saved Count vectorizer to {output_dir}/count_vectorizer.pkl")
        
        if self.svd is not None:
            joblib.dump(self.svd, f'{output_dir}/svd_reducer.pkl')
            print(f"Saved SVD reducer to {output_dir}/svd_reducer.pkl")
    
    def load_vectorizers(self, output_dir='models'):
        """Load previously saved vectorizers."""
        tfidf_path = f'{output_dir}/tfidf_vectorizer.pkl'
        count_path = f'{output_dir}/count_vectorizer.pkl'
        svd_path = f'{output_dir}/svd_reducer.pkl'
        
        if os.path.exists(tfidf_path):
            self.tfidf_vectorizer = joblib.load(tfidf_path)
            print(f"Loaded TF-IDF vectorizer from {tfidf_path}")
        
        if os.path.exists(count_path):
            self.count_vectorizer = joblib.load(count_path)
            print(f"Loaded Count vectorizer from {count_path}")
        
        if os.path.exists(svd_path):
            self.svd = joblib.load(svd_path)
            print(f"Loaded SVD reducer from {svd_path}")


def main():
    """Main function to demonstrate feature engineering."""
    # Load preprocessed data
    print("Loading preprocessed data...")
    data_splits = joblib.load('dataset/data_splits.pkl')
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer(max_features=10000, ngram_range=(1, 2))
    
    # Extract TF-IDF features
    tfidf_features = feature_engineer.extract_tfidf_features(
        data_splits['X_train'],
        data_splits['X_val'],
        data_splits['X_test']
    )
    
    # Save TF-IDF features
    print("\nSaving TF-IDF features...")
    joblib.dump(tfidf_features, 'dataset/tfidf_features.pkl')
    print("Saved to: dataset/tfidf_features.pkl")
    
    # Extract Count features
    count_features = feature_engineer.extract_count_features(
        data_splits['X_train'],
        data_splits['X_val'],
        data_splits['X_test']
    )
    
    # Save Count features
    print("\nSaving Count features...")
    joblib.dump(count_features, 'dataset/count_features.pkl')
    print("Saved to: dataset/count_features.pkl")
    
    # Save vectorizers
    feature_engineer.save_vectorizers()
    
    print("\n✓ Feature engineering complete!")
    
    return feature_engineer, tfidf_features


if __name__ == "__main__":
    main()
