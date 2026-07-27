# Car Price Prediction using Machine Learning

## Project Overview

This project predicts the price of used cars using Machine Learning regression models.

The target variable is:

- **priceUSD**

The project includes the complete machine learning workflow:

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Feature Engineering
- Data Preprocessing
- Model Training
- Model Evaluation
- Model Comparison
- Model Saving

---

## Dataset

Dataset used:

**cars.csv**

Main features:

- make
- model
- year
- condition
- mileage(kilometers)
- fuel_type
- volume(cm3)
- color
- transmission
- drive_unit
- segment

Target variable:

- priceUSD

---

## Project Structure

```
car-price-prediction/

├── data/
│   └── cars.csv

├── notebooks/
│   └── 01_eda.ipynb

├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── model_comparison.py

├── models/
│   ├── car_price_model.joblib
│   └── model_comparison.csv

├── requirements.txt
└── README.md
```

---

## Machine Learning Models

The following regression models were compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

---

## Best Model

The best performing model was:

**Random Forest Regressor**

Evaluation results:

- MAE: **1116.80**
- RMSE: **2989.11**
- R²: **0.8669**

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

---

## How to Run

Install required libraries:

```bash
pip install -r requirements.txt
```

Run the scripts in the following order:

1. data_cleaning.py
2. feature_engineering.py
3. data_preprocessing.py
4. model_training.py
5. model_evaluation.py
6. model_comparison.py

---

## Author

Suad Kurgas