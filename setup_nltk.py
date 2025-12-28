"""
Download required NLTK data for the fake news detection project.
Run this script after installing requirements.txt
"""

import nltk
import sys

def download_nltk_data():
    """Download all required NLTK datasets."""
    
    print("="*60)
    print("Downloading NLTK Data")
    print("="*60)
    
    datasets = [
        'stopwords',
        'punkt',
        'wordnet',
        'averaged_perceptron_tagger',
        'maxent_ne_chunker',
        'words'
    ]
    
    success_count = 0
    failed = []
    
    for dataset in datasets:
        try:
            print(f"\nDownloading '{dataset}'...")
            nltk.download(dataset, quiet=False)
            success_count += 1
            print(f"✓ '{dataset}' downloaded successfully")
        except Exception as e:
            print(f"✗ Failed to download '{dataset}': {e}")
            failed.append(dataset)
    
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    print(f"Successfully downloaded: {success_count}/{len(datasets)}")
    
    if failed:
        print(f"Failed downloads: {', '.join(failed)}")
        print("\nYou can try downloading them manually:")
        print("python -c \"import nltk; nltk.download('all')\"")
        return False
    else:
        print("\n✓ All NLTK data downloaded successfully!")
        return True


def verify_nltk_data():
    """Verify that required NLTK data is available."""
    
    print("\n" + "="*60)
    print("Verifying NLTK Data")
    print("="*60)
    
    try:
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        from nltk.stem import WordNetLemmatizer
        
        # Test stopwords
        stop_words = stopwords.words('english')
        print(f"✓ Stopwords loaded: {len(stop_words)} words")
        
        # Test tokenization
        test_text = "This is a test sentence."
        tokens = word_tokenize(test_text)
        print(f"✓ Tokenization working: {tokens}")
        
        # Test lemmatization
        lemmatizer = WordNetLemmatizer()
        lemma = lemmatizer.lemmatize("running", pos='v')
        print(f"✓ Lemmatization working: 'running' -> '{lemma}'")
        
        print("\n✓ All NLTK components verified successfully!")
        return True
        
    except Exception as e:
        print(f"\n✗ Verification failed: {e}")
        print("\nPlease run the download again or manually download NLTK data:")
        print("python -c \"import nltk; nltk.download('all')\"")
        return False


def main():
    """Main function."""
    print("\n" + "="*60)
    print("NLTK Data Setup for Fake News Detection")
    print("="*60)
    
    # Download data
    download_success = download_nltk_data()
    
    if download_success:
        # Verify data
        verify_success = verify_nltk_data()
        
        if verify_success:
            print("\n" + "="*60)
            print("✓ Setup Complete!")
            print("="*60)
            print("\nYou can now run the fake news detection pipeline:")
            print("  python main.py")
            print("\nOr run individual components:")
            print("  python src/data_preprocessing.py")
            return 0
        else:
            print("\n⚠ Verification failed. Please check the errors above.")
            return 1
    else:
        print("\n⚠ Download failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
