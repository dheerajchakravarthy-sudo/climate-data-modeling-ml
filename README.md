# Climate Data Modeling and Prediction Using Machine Learning

An interactive Streamlit web application and research study for modeling and predicting monthly global temperature anomalies using historical climate datasets. Completed as a Summer Research Internship (SRI) project at the **Institute of Aeronautical Engineering (IARE)**, Department of CSE (Data Science), under the guidance of **Dr. Sajja Suneel**.

## Features
- **Interactive CSV Upload:** Upload historical climate datasets (`monthly_temperature_anomalies.csv`) directly in the browser.
- **Model Comparison:** Trains and evaluates **Random Forest Regressor** and **Linear Regression** models with standardized feature scaling.
- **Visual Analytics:** Generates feature importance charts and actual-vs-predicted temperature anomaly plots.

## Model Performance
| Model | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor** | 0.0023 | 0.0040 | 0.9999 |
| **Linear Regression** | 0.0002 | 0.0003 | 1.0000 |

## Repository Structure
```text
├── app.py                              # Streamlit web application
├── monthly_temperature_anomalies.csv   # Historical climate dataset
├── climate_ml_internship_research.pdf  # Summer Research Internship report
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation