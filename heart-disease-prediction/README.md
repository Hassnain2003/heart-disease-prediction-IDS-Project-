# 🫀 Heart Disease Prediction System

A machine learning-powered clinical decision support system for early detection of cardiovascular disease risk using patient biomarkers and clinical data.

## Problem Statement

Cardiovascular disease (CVD) is the leading cause of death globally, accounting for approximately **17.9 million deaths annually**. Early detection and risk stratification are critical for preventive intervention and improving patient outcomes. This system provides a fast, data-driven approach to estimate heart disease risk based on clinical indicators, enabling healthcare providers and patients to make informed decisions about lifestyle changes and medical interventions.

## Dataset Overview

- **Source**: UCI Machine Learning Repository (Heart Disease Dataset)
- **Total Samples**: 1,025 patients (after deduplication)
- **Features**: 13 clinical indicators
- **Target**: Binary classification (0 = No disease, 1 = Disease present)
- **Class Distribution**: Balanced (approximately 51% disease, 49% healthy)

## Clinical Features

| Feature | Description | Range |
|---------|-------------|-------|
| age | Patient age in years | 29–77 |
| sex | Gender (0=Female, 1=Male) | 0–1 |
| cp | Chest pain type (0–3) | 0–3 |
| trestbps | Resting blood pressure (mmHg) | 80–200 |
| chol | Serum cholesterol (mg/dL) | 100–600 |
| fbs | Fasting blood sugar > 120 (0/1) | 0–1 |
| restecg | Resting ECG (0–2) | 0–2 |
| thalach | Max heart rate achieved (bpm) | 60–220 |
| exang | Exercise-induced angina (0/1) | 0–1 |
| oldpeak | ST depression (mm) | 0–6.2 |
| slope | Slope of ST segment (0–2) | 0–2 |
| ca | Number of major vessels (0–4) | 0–4 |
| thal | Thalassemia type (0–3) | 0–3 |

## System Architecture

```
Input Data
    ↓
Preprocessing (scaling, target fix, duplicate removal)
    ↓
GridSearchCV Tuning (Random Forest & Logistic Regression)
    ↓
5-Fold Cross Validation
    ↓
Best Model Selection
    ↓
Streamlit Web UI (prediction, risk gauge, feature importance)
```

## Model Performance

### Test Set Evaluation
- **Random Forest** (Winner by CV accuracy)
  - Test Accuracy: **83.6%**
  - CV Accuracy: **83.4% ± 5.7%**
  - Precision: 82.1% | Recall: 82.1% | F1: 0.821

- **Logistic Regression**
  - Test Accuracy: 78.7%
  - CV Accuracy: 83.1% ± 6.5%
  - Precision: 77.8% | Recall: 75.0% | F1: 0.764

### Real-World Test Suite (10 Clinical Cases)
- **Accuracy**: 80.0% (8/10 correct)
- **Low-Risk Detection**: 100% (5/5 correct)
- **High-Risk Detection**: 60% (3/5 correct)

## Project Structure

```
heart-disease-prediction/
├── heart.csv                          # UCI Heart Disease Dataset
├── app.py                             # Streamlit web application
├── eda.py                             # Exploratory data analysis
├── train_model.py                     # Model training & tuning pipeline
├── model/
│   ├── random_forest_model.pkl        # Best tuned RF model
│   ├── logistic_regression_model.pkl  # Tuned LR model
│   ├── best_model.pkl                 # Selected final model
│   ├── scaler.pkl                     # StandardScaler (fitted)
│   └── thresholds.pkl                 # Recommended decision thresholds
├── confusion_matrix_rf.png            # RF confusion matrix plot
├── confusion_matrix_lr.png            # LR confusion matrix plot
├── eda_*.png                          # EDA visualization charts
├── requirements.txt
└── README.md
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda package manager

### Steps

1. **Clone or navigate to the project folder**:
   ```bash
   cd heart-disease-prediction
   ```

2. **(Optional) Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   
4. **Ensure `heart.csv` is in the project folder** (same directory as these scripts).

## Usage

### 1. Exploratory Data Analysis (EDA)
   Visualize dataset statistics, distributions, and correlations:
   ```bash
   python eda.py
   ```
   Outputs: 5 visualization PNG files (target distribution, age distribution, correlation heatmap, etc.)

### 2. Train & Tune Models
   Train Random Forest and Logistic Regression with GridSearchCV:
   ```bash
   python train_model.py
   ```
   Outputs: Tuned models, scaler, thresholds, and confusion matrices saved to `model/`

### 3. Run the Web Application
   Launch the Streamlit dashboard for interactive predictions:
   ```bash
   streamlit run app.py
   ```
   Then open your browser to `http://localhost:8501`

## Features of the Streamlit App

- **Live Stats Banner**: Global CVD statistics and early detection messaging
- **Professional Medical UI**: Dark gradient theme with glowing header and card-based layout
- **Risk Meter**: Plotly gauge chart showing disease probability (0–100%)
- **Risk Breakdown**: Categorized indicators (dangerous, borderline, healthy)
- **Top 5 Feature Importance**: Shows which clinical factors most influenced the prediction
- **Model Selection**: Toggle between Random Forest, Logistic Regression, and best model
- **Adjustable Threshold**: Fine-tune the decision boundary to balance sensitivity/specificity
- **Clinical Input Summary**: Table of all entered patient data

## Model Training Details

### Preprocessing
- Target mapping detection (auto-inverted if necessary)
- Duplicate row removal (removed 723 duplicates)
- StandardScaler normalization (fit on training data only)
- Stratified train/test split (80/20, stratified by target)

### Hyperparameter Tuning
| Model | Tuning Method | Best Parameters |
|-------|---------------|-----------------|
| Random Forest | GridSearchCV (cv=5) | n_estimators=300, max_depth=4, min_samples_split=5, min_samples_leaf=1 |
| Logistic Regression | GridSearchCV (cv=5) | C=0.1, solver=liblinear, max_iter=1000 |

### Cross-Validation
- **Method**: 5-fold cross validation on full dataset
- **Scoring**: Accuracy (80+ target)
- **Results**: RF = 83.4% ± 5.7%, LR = 83.1% ± 6.5%

## Evaluation Metrics

### Confusion Matrix (Test Set - Random Forest)
```
                  Predicted
                  Neg   Pos
Actual  Neg  [  28  |   5 ]
        Pos  [   5  |  23 ]
```

### Performance Summary
- **Accuracy**: 83.6% (51/61 correct predictions)
- **Precision**: 82.1% (false positive rate controlled)
- **Recall**: 82.1% (disease cases detected)
- **F1-Score**: 0.821 (balanced performance)

## Known Limitations & Future Work

### Current Limitations
- 80% accuracy on real-world cases; misses some high-risk patterns (2/10 failures)
- Limited dataset size (1,025 samples after cleaning)
- No temporal data or patient follow-up information
- Assumes uniform feature importance across demographics

### Recommendations for Improvement
1. **Ensemble Methods**: Implement stacking or voting with additional models (XGBoost, SVM)
2. **Class Weighting**: Increase penalty for false negatives (missed disease detection)
3. **Feature Engineering**: Create interaction terms and derived risk indices
4. **External Validation**: Test on independent held-out dataset or other heart disease repositories
5. **User Feedback Loop**: Collect clinician feedback to refine model and thresholds

## Running Tests

To evaluate the model against 10 labeled clinical cases:
```bash
python ../test_10_cases.py
```

Expected output: Per-case predictions, confidence scores, and final accuracy report.

## Technical Stack

- **Python 3.10+**
- **scikit-learn**: Model training, GridSearchCV, preprocessing
- **Streamlit**: Interactive web interface
- **Plotly**: Risk gauge and feature importance charts
- **pandas, numpy**: Data manipulation
- **matplotlib, seaborn**: Static EDA visualizations
- **joblib**: Model persistence

## Disclaimer

⚠️ **This system is a proof-of-concept decision support tool and NOT a substitute for professional medical diagnosis.** Always consult qualified healthcare providers before making any medical decisions.

## Author Notes

- **Dataset**: UCI Heart Disease Dataset (cleaned and preprocessed)
- **Project Goal**: Early risk screening for CVD using ML
- **Status**: Development/Educational (80% accuracy achieved)

## References

1. UCI Machine Learning Repository – Heart Disease Dataset
2. Scikit-learn Documentation: https://scikit-learn.org
3. Streamlit Documentation: https://docs.streamlit.io
4. Plotly Documentation: https://plotly.com/python/
5. WHO Cardiovascular Disease Fact Sheet: https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)

---
**Last Updated**: May 2026  
**Version**: 1.0