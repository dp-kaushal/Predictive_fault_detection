# Predictive Fault Detection in Industrial Robotics

ML pipeline for detecting equipment faults from sensor data, benchmarking
six algorithms (TabNet, Isolation Forest, HistGradientBoosting, Stacking
Classifier, Random Forest, QDA) on the AI4I 2020 Predictive Maintenance
dataset (UCI).

## Features
- Full EDA: class distribution, correlation heatmap, feature distributions
- Six-model comparison with train/test accuracy, cross-validation, 
  precision/recall/F1, ROC-AUC, confusion matrices
- Feature importance analysis via Random Forest

## Setup
1. Download `ai4i2020.csv` from [Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
   and place it in `data/ai4i2020.csv`
2. `pip install -r requirements.txt`
3. `python main01.py`

## Results
See `figures/analysis_table_results.csv` for full metrics.