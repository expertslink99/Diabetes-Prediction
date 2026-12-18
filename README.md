
# Diabetes Prediction Using Machine Learning

## About the Project
This project aims to predict diabetes using Machine Learning classification algorithms. It analyzes patient health-related information to identify whether a person is diabetic or non-diabetic.

## Objectives
- Analyze diabetes-related patient data.
- Perform data preprocessing and feature scaling.
- Train different Machine Learning classification models.
- Optimize model performance using hyperparameter tuning.
- Compare models using evaluation metrics.

## Dataset
The dataset contains medical and health-related attributes.

**Target Variable:**
- 0 = Non-Diabetic
- 1 = Diabetic

## Machine Learning Algorithms
The following algorithm are used:

XGBoost Classifier

## Technologies and Libraries
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- CatBoost
- Matplotlib
- Seaborn
- Joblib

## Project Workflow
1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Scaling
5. Train-Test Splitting
6. Model Training
7. Hyperparameter Optimization
8. Model Evaluation
9. Model Saving

## Model Evaluation Metrics
Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Hyperparameter Optimization
RandomizedSearchCV with StratifiedKFold cross-validation is used to optimize the XGBoost model.

## Model Saving
The best trained XGBoost model is saved using Joblib for future predictions.
