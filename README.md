# Student Academic Performance & Risk Analysis

AIE323 - Data Mining Course Project

## Project Overview

An integrated data mining system for analyzing student academic performance, predicting final grades, identifying academic risk, and discovering behavioral student profiles.

## Dataset

UCI Student Performance Dataset - Portuguese Language.

- 649 student records
- 33 original attributes
- No missing values
- No duplicate records
- 519 training records and 130 testing records

## Project Components

- Exploratory Data Analysis
- Data Preprocessing and Feature Engineering
- Classification and Academic Risk Prediction
- Regression and Final Grade Prediction
- K-Means and Hierarchical Clustering
- Critical Evaluation and Quality Review
- Interactive Streamlit Application

## Academic Risk Levels

| Risk Level | Final Grade |
|---|---|
| High Risk | 0-9 |
| Medium Risk | 10-14 |
| Low Risk | 15-20 |

## Prediction Scenarios

Main Mode uses previous grades G1 and G2 alongside other available features.

Early Warning Mode excludes G1 and G2 to investigate prediction before previous grades are available.

The target G3 and student row identifiers are excluded from model inputs.

## Model Results

| Task | Model | Metric | Result |
|---|---|---|---|
| Main Classification | Gradient Boosting | Accuracy | 88.46% |
| Main Classification | Gradient Boosting | Macro F1 | 84.58% |
| Early Classification | SVM | Macro F1 | 50.39% |
| Main Regression | Ridge | RMSE | 1.2791 |
| Main Regression | Ridge | R2 | 0.8589 |
| Early Regression | Random Forest | RMSE | 3.1984 |
| Clustering | K-Means | Silhouette | 0.1958 |

Model selection and feature selection use training cross-validation. The historical holdout is not independent external validation.

## Interactive Application

The Streamlit application provides:

- Project Overview
- Individual Student Prediction
- Batch CSV Prediction
- Interactive Analytics
- Smart Assistant
- What-If Simulator
- Purple-themed interface

## Bonus Features

### Smart Assistant

A local TF-IDF evidence retrieval assistant answers supported natural-language questions using actual project results.

It is not a generative large language model.

Verified examples are available in bonus_questions.csv.

### What-If Simulator

Users can modify study time, absences, and school support to compare model predictions.

Scenario results are predictive associations, not causal effects.

Verified early-mode examples are available in bonus_scenarios.csv.

## Installation

Recommended Python version: 3.11.

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\activate

Install dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py

## Testing

    python -m unittest discover -v

Latest local verification:

- 7 automated tests passed.
- 6 notebooks checked with zero stored cell errors.
- Streamlit application launched locally.
- Classification and regression notebooks executed.

## Repository Structure

- 01_Dataset_Understanding_EDA.ipynb
- 02_Improved.ipynb
- 03_Improved.ipynb
- 04_Improved.ipynb
- Phase5_Member5/
- 06_Quality_Review.ipynb
- phase2/
- phase3/
- phase4/
- quality/
- app.py
- integration.py
- bonus.py
- requirements.txt

## Limitations

- Limited dataset size and geographic coverage.
- Weak early-warning predictive performance.
- Weak separation between behavioral clusters.
- Limited subgroup sample sizes.
- No independent external validation.
- What-if predictions cannot establish causation.

## Future Improvements

1. External school validation using Macro F1 and RMSE.
2. Collect longitudinal data to improve early-warning recall.
3. Explore mixed-data clustering and stability.
4. Conduct larger subgroup fairness evaluations.
5. Monitor model performance on future student cohorts.

## Deployment

Platform: Streamlit Community Cloud.

Public application URL: https://student-performance-risk-analysis.streamlit.app/

## Responsible Use

This project is an educational decision-support prototype.
Predictions must not be treated as definitive judgments about students.
Do not upload private student records to the public demonstration.

## Academic Context

AIE323 - Data Mining
Student Academic Performance & Risk Analysis
Academic Year 2026-2027

## Project Demo Video

[Watch the Application Demo](https://drive.google.com/file/d/1qrHO9ARvk7T5NRqpmFTXNDtc0PBAEOGz/view?usp=sharing)