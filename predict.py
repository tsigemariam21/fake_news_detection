"""
Prediction Script - Use trained models to predict on new articles
"""

import sys
import os
import joblib
import numpy as np
import torch
from tensorflow import keras

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


class FakeNewsPredictor:
    """Predict fake news using trained models."""
    
    def __init__(self, model_type='lr'):
        """
        Initialize predictor.
        
        Args:
            model_type: Type of model to use ('lr', 'lstm', or 'bert')
        """
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self.tokenizer = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the trained model and associated components."""
        print(f"Loading {self.model_type.upper()} model...")
        
        if self.model_type == 'lr':
            # Load Logistic Regression
            self.model = joblib.load('models/logistic_regression_model.pkl')
            self.vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
            print("✓ Logistic Regression model loaded")
            
        elif self.model_type == 'lstm':
            # Load LSTM
            self.model = keras.models.load_model('models/lstm_model.h5')
            self.tokenizer = joblib.load('models/lstm_tokenizer.pkl')
            print("✓ LSTM model loaded")
            
        elif self.model_type == 'bert':
            # Load BERT
            from transformers import BertTokenizer, BertForSequenceClassification
            
            self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            self.model = BertForSequenceClassification.from_pretrained(
                'bert-base-uncased',
                num_labels=2
            )
            self.model.load_state_dict(torch.load('models/bert_model.pt'))
            self.model.eval()
            print("✓ BERT model loaded")
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def preprocess_text(self, text):
        """
        Preprocess text for prediction.
        
        Args:
            text: Raw text string
            
        Returns:
            Preprocessed text
        """
        import re
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        from nltk.stem import WordNetLemmatizer
        
        # Clean text
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'@\w+|#\w+', '', text)
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and lemmatize
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        
        tokens = word_tokenize(text)
        tokens = [
            lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in stop_words and len(word) > 2
        ]
        
        return ' '.join(tokens)
    
    def predict(self, text, return_proba=False):
        """
        Predict whether news is fake or true.
        
        Args:
            text: News article text
            return_proba: Whether to return probability
            
        Returns:
            Prediction (0=Fake, 1=True) and optionally probability
        """
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        if self.model_type == 'lr':
            # Logistic Regression prediction
            X = self.vectorizer.transform([processed_text])
            prediction = self.model.predict(X)[0]
            
            if return_proba:
                proba = self.model.predict_proba(X)[0]
                return prediction, proba
            return prediction
        
        elif self.model_type == 'lstm':
            # LSTM prediction
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            
            seq = self.tokenizer.texts_to_sequences([processed_text])
            padded = pad_sequences(seq, maxlen=500, padding='post')
            
            proba = self.model.predict(padded)[0][0]
            prediction = 1 if proba > 0.5 else 0
            
            if return_proba:
                return prediction, [1-proba, proba]
            return prediction
        
        elif self.model_type == 'bert':
            # BERT prediction
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(device)
            
            encoding = self.tokenizer.encode_plus(
                processed_text,
                add_special_tokens=True,
                max_length=512,
                return_token_type_ids=False,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt',
            )
            
            input_ids = encoding['input_ids'].to(device)
            attention_mask = encoding['attention_mask'].to(device)
            
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                prediction = torch.argmax(logits, dim=1).item()
            
            if return_proba:
                return prediction, probs[0].cpu().numpy()
            return prediction
    
    def predict_with_explanation(self, text):
        """
        Predict and provide explanation.
        
        Args:
            text: News article text
            
        Returns:
            Dictionary with prediction and details
        """
        prediction, proba = self.predict(text, return_proba=True)
        
        label = "TRUE" if prediction == 1 else "FAKE"
        confidence = proba[prediction] * 100
        
        result = {
            'prediction': label,
            'confidence': confidence,
            'probabilities': {
                'fake': proba[0] * 100,
                'true': proba[1] * 100
            },
            'model': self.model_type.upper()
        }
        
        return result


def main():
    """Main function for interactive prediction."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict fake news')
    parser.add_argument('--model', type=str, default='lr', 
                       choices=['lr', 'lstm', 'bert'],
                       help='Model to use for prediction')
    parser.add_argument('--text', type=str, default=None,
                       help='Text to predict (if not provided, enters interactive mode)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = FakeNewsPredictor(model_type=args.model)
    
    if args.text:
        # Single prediction
        result = predictor.predict_with_explanation(args.text)
        
        print("\n" + "="*60)
        print("PREDICTION RESULT")
        print("="*60)
        print(f"Model: {result['model']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nProbabilities:")
        print(f"  Fake: {result['probabilities']['fake']:.2f}%")
        print(f"  True: {result['probabilities']['true']:.2f}%")
        print("="*60)
    else:
        # Interactive mode
        print("\n" + "="*60)
        print("FAKE NEWS DETECTOR - INTERACTIVE MODE")
        print("="*60)
        print(f"Using model: {args.model.upper()}")
        print("Enter news article text (or 'quit' to exit)")
        print("="*60 + "\n")
        
        while True:
            print("\nEnter article text:")
            text = input("> ")
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not text.strip():
                print("Please enter some text!")
                continue
            
            result = predictor.predict_with_explanation(text)
            
            print("\n" + "-"*60)
            print(f"Prediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.2f}%")
            print(f"Probabilities - Fake: {result['probabilities']['fake']:.2f}% | True: {result['probabilities']['true']:.2f}%")
            print("-"*60)


if __name__ == "__main__":
    main()
