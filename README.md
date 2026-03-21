# 🚢 Titanic Survival Prediction

A machine learning project that predicts passenger survival on the Titanic using the classic [Kaggle competition dataset](https://www.kaggle.com/c/titanic).

## Overview

This project walks through a complete ML pipeline — from raw data to a tuned model — covering data cleaning, feature engineering, and ensemble classification.

## Pipeline

| Step | Description |
|------|-------------|
| **Data Loading** | Load train (891 passengers) and test (418 passengers) sets |
| **Missing Values** | Impute Age (class median), Fare (group median), Embarked (mode), Cabin (deck letter) |
| **Feature Engineering** | Extract titles from names, bin ages and fares, compute family size and ticket group size |
| **Encoding** | Label encoding + one-hot encoding for categorical features |
| **Scaling** | MinMax normalization to [0, 1] |
| **Modeling** | Random Forest and AdaBoost classifiers with hyperparameter tuning via RandomizedSearchCV and GridSearchCV |

## Results

| Model | Test Accuracy |
|-------|--------------|
| Random Forest (default) | ~79.3% |
| AdaBoost (default) | ~79.9% |
| AdaBoost (tuned) | **~81.0%** |

## Tech Stack

- Python 3
- pandas, numpy, matplotlib
- scikit-learn (RandomForest, AdaBoost, GridSearchCV, MinMaxScaler)

## Project Structure

```
├── train.csv              # Training data (891 samples, with labels)
├── test.csv               # Test data (418 samples, no labels)
├── gender_submission.csv  # Sample submission file
├── Untitled.ipynb         # Main notebook with full pipeline & documentation
└── README.md
```

## Getting Started

1. Clone the repo:
   ```bash
   git clone https://github.com/mikol13/Titanic-Survival-Prediction.git
   cd Titanic-Survival-Prediction
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```

3. Open the notebook:
   ```bash
   jupyter notebook Untitled.ipynb
   ```

## License

This project is for educational purposes.
