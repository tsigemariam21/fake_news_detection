#!/bin/bash

# Fake News Detection - Complete Setup and Run Script
# This script sets up the environment and runs the entire pipeline

set -e  # Exit on error

echo "============================================================"
echo "FAKE NEWS DETECTION - AUTOMATED SETUP AND EXECUTION"
echo "============================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Step 1: Check Python version
echo "Step 1: Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

if python3 -c "import sys; exit(0 if sys.version_info >= (3, 8) else 1)"; then
    print_success "Python version is compatible (3.8+)"
else
    print_error "Python 3.8 or higher is required"
    exit 1
fi

# Step 2: Activate virtual environment
echo ""
echo "Step 2: Activating virtual environment..."
if [ -d ".venv" ]; then
    source .venv/bin/activate
    print_success "Virtual environment activated"
else
    print_error "Virtual environment not found. Please run: python3 -m venv .venv"
    exit 1
fi

# Step 3: Check if dependencies are installed
echo ""
echo "Step 3: Checking dependencies..."
if python -c "import numpy, pandas, sklearn" 2>/dev/null; then
    print_success "Core dependencies are installed"
else
    print_warning "Dependencies not fully installed. Installing now..."
    pip install -r requirements.txt
fi

# Step 4: Download NLTK data
echo ""
echo "Step 4: Setting up NLTK data..."
if python -c "import nltk; nltk.data.find('corpora/stopwords')" 2>/dev/null; then
    print_success "NLTK data already downloaded"
else
    print_warning "Downloading NLTK data..."
    python setup_nltk.py
fi

# Step 5: Check dataset
echo ""
echo "Step 5: Checking dataset..."
if [ -f "dataset/Fake.csv" ] && [ -f "dataset/True.csv" ]; then
    fake_size=$(wc -l < dataset/Fake.csv)
    true_size=$(wc -l < dataset/True.csv)
    print_success "Dataset found: $fake_size fake news, $true_size true news"
else
    print_error "Dataset not found in dataset/ directory"
    echo "Please ensure Fake.csv and True.csv are in the dataset/ directory"
    exit 1
fi

# Step 6: Ask user which models to train
echo ""
echo "============================================================"
echo "CONFIGURATION"
echo "============================================================"
echo ""
echo "Which models would you like to train?"
echo "1) All models (Logistic Regression + LSTM + BERT) [~2-4 hours]"
echo "2) Logistic Regression only [~5-10 minutes]"
echo "3) Logistic Regression + LSTM [~30-60 minutes]"
echo "4) Custom selection"
echo ""
read -p "Enter your choice (1-4): " choice

case $choice in
    1)
        models="lr,lstm,bert"
        print_success "Training all models"
        ;;
    2)
        models="lr"
        print_success "Training Logistic Regression only"
        ;;
    3)
        models="lr,lstm"
        print_success "Training Logistic Regression and LSTM"
        ;;
    4)
        echo ""
        echo "Enter models to train (comma-separated):"
        echo "  lr   = Logistic Regression"
        echo "  lstm = LSTM"
        echo "  bert = BERT"
        read -p "Models: " models
        print_success "Training: $models"
        ;;
    *)
        print_warning "Invalid choice. Training all models by default."
        models="lr,lstm,bert"
        ;;
esac

# Step 7: Run the pipeline
echo ""
echo "============================================================"
echo "RUNNING PIPELINE"
echo "============================================================"
echo ""
echo "This may take a while depending on your hardware..."
echo "You can monitor progress in the terminal output."
echo ""

start_time=$(date +%s)

# Run main pipeline
python main.py --models "$models"

end_time=$(date +%s)
duration=$((end_time - start_time))
minutes=$((duration / 60))
seconds=$((duration % 60))

# Step 8: Summary
echo ""
echo "============================================================"
echo "EXECUTION COMPLETE!"
echo "============================================================"
echo ""
print_success "Total execution time: ${minutes}m ${seconds}s"
echo ""
echo "Results are available in:"
echo "  📁 models/     - Trained models"
echo "  📁 results/    - Evaluation results and visualizations"
echo "  📁 dataset/    - Preprocessed data"
echo ""
echo "Next steps:"
echo "  1. Review results/evaluation_report.txt"
echo "  2. Check visualizations in results/"
echo "  3. Make predictions: python predict.py --model lr"
echo ""
echo "For more information, see:"
echo "  - README.md for full documentation"
echo "  - QUICKSTART.md for usage guide"
echo "  - PROJECT_SUMMARY.md for technical details"
echo ""
print_success "All done! Happy fake news detection! 🎉"
