# Vibration Classification Evaluation

## Project Overview
This project investigates how data-splitting strategies affect machine-learning model performance on fan vibration data.

It compares random row-wise splitting with speed-wise evaluation to study potential data leakage and model generalization to unseen fan speeds.

## Research Question
Does testing on unseen fan speeds produce different Macro F1 and Balanced Accuracy scores compared to random row-wise splitting?

## Dataset
- Dataset: UCI Accelerometer
- Number of samples: 153,000
- Number of weight configurations: 3
- Number of speed levels: 17
- Features: wconfid, pctid, x, y, z

## Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest

## Evaluation Metrics
- Macro F1-score
- Balanced Accuracy
- Confusion Matrices
- Per-speed performance

## Project Structure
- `data/`: Dataset information.
- `notebooks/`: Data exploration notebooks.
- `src/`: Python source code.
- `results/`: Experimental results.
- `requirements.txt`: Required Python libraries.

## Project Status
Currently in the data exploration and project preparation stage.

## Reproducibility
The experiments will use fixed random seeds, documented data-splitting procedures, and specified library versions.

## Limitations
- The study uses one fan dataset.
- Speed-wise evaluation does not test generalization to completely new fans.

## Environment

- Python: 3.13.2
- NumPy: 2.3.5
- Pandas: 3.1.1
- Scikit-learn: 1.9.1
- Matplotlib: 3.10.9
- Seaborn: 0.13.2
