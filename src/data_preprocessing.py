"""
Stage 2: Data Collection & Preprocessing
This module handles loading, cleaning, and preprocessing the fake news dataset.
"""

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
import os
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class DataPreprocessor:
    """Handle all data preprocessing tasks for fake news detection."""
    
    def __init__(self, fake_path='dataset/Fake.csv', true_path='dataset/True.csv'):
        """
        Initialize the preprocessor with dataset paths.
        
        Args:
            fake_path: Path to fake news CSV file
            true_path: Path to true news CSV file
        """
        self.fake_path = fake_path
        self.true_path = true_path
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.df = None
        
    def load_data(self):
        """Load and combine fake and true news datasets."""
        print("Loading datasets...")
        
        # Load fake news
        fake_df = pd.read_csv(self.fake_path)
        fake_df['label'] = 0  # 0 for fake
        
        # Load true news
        true_df = pd.read_csv(self.true_path)
        true_df['label'] = 1  # 1 for true
        
        # Combine datasets
        self.df = pd.concat([fake_df, true_df], ignore_index=True)
        
        print(f"Total samples loaded: {len(self.df)}")
        print(f"Fake news samples: {len(fake_df)}")
        print(f"True news samples: {len(true_df)}")
        print(f"\nDataset shape: {self.df.shape}")
        print(f"\nColumns: {self.df.columns.tolist()}")
        
        return self.df
    
    def clean_text(self, text):
        """
        Clean and preprocess a single text string.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """
        Tokenize and lemmatize text, removing stopwords.
        
        Args:
            text: Input text string
            
        Returns:
            Processed text string
        """
        if not text:
            return ""
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words and len(word) > 2
        ]
        
        return ' '.join(tokens)
    
    def preprocess_dataset(self):
        """Apply all preprocessing steps to the dataset."""
        if self.df is None:
            self.load_data()
        
        print("\nPreprocessing dataset...")
        
        # Combine title and text for more context
        if 'title' in self.df.columns and 'text' in self.df.columns:
            self.df['content'] = self.df['title'].fillna('') + ' ' + self.df['text'].fillna('')
        elif 'text' in self.df.columns:
            self.df['content'] = self.df['text'].fillna('')
        else:
            raise ValueError("Dataset must contain 'text' or 'title' column")
        
        # Clean text
        print("Cleaning text...")
        self.df['cleaned_content'] = self.df['content'].apply(self.clean_text)
        
        # Tokenize and lemmatize
        print("Tokenizing and lemmatizing...")
        self.df['processed_content'] = self.df['cleaned_content'].apply(
            self.tokenize_and_lemmatize
        )
        
        # Remove empty entries
        self.df = self.df[self.df['processed_content'].str.len() > 0]
        
        # Shuffle the dataset
        self.df = self.df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"\nPreprocessing complete!")
        print(f"Final dataset shape: {self.df.shape}")
        
        return self.df
    
    def split_data(self, test_size=0.2, val_size=0.1, random_state=42):
        """
        Split data into train, validation, and test sets.
        
        Args:
            test_size: Proportion of data for testing
            val_size: Proportion of training data for validation
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary containing train, val, and test splits
        """
        if self.df is None or 'processed_content' not in self.df.columns:
            self.preprocess_dataset()
        
        print("\nSplitting data...")
        
        X = self.df['processed_content'].values
        y = self.df['label'].values
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Test samples: {len(X_test)}")
        
        print(f"\nClass distribution in training set:")
        print(f"Fake: {np.sum(y_train == 0)} ({np.mean(y_train == 0)*100:.2f}%)")
        print(f"True: {np.sum(y_train == 1)} ({np.mean(y_train == 1)*100:.2f}%)")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
    
    def get_statistics(self):
        """Get basic statistics about the dataset."""
        if self.df is None:
            self.load_data()
        
        stats = {
            'total_samples': len(self.df),
            'fake_samples': np.sum(self.df['label'] == 0),
            'true_samples': np.sum(self.df['label'] == 1),
            'columns': self.df.columns.tolist()
        }
        
        if 'processed_content' in self.df.columns:
            stats['avg_word_count'] = self.df['processed_content'].str.split().str.len().mean()
            stats['max_word_count'] = self.df['processed_content'].str.split().str.len().max()
            stats['min_word_count'] = self.df['processed_content'].str.split().str.len().min()
        
        return stats


def main():
    """Main function to demonstrate preprocessing."""
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.preprocess_dataset()
    
    # Get statistics
    stats = preprocessor.get_statistics()
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Split data
    data_splits = preprocessor.split_data()
    
    # Save preprocessed data
    print("\nSaving preprocessed data...")
    df.to_csv('dataset/preprocessed_data.csv', index=False)
    print("Saved to: dataset/preprocessed_data.csv")
    
    # Save splits
    import joblib
    joblib.dump(data_splits, 'dataset/data_splits.pkl')
    print("Saved data splits to: dataset/data_splits.pkl")
    
    print("\n✓ Preprocessing complete!")
    
    return preprocessor, data_splits


if __name__ == "__main__":
    main()
