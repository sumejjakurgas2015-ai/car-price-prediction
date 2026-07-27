from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_cleaning import load_data, clean_data
from feature_engineering import add_features
from data_preprocessing import preprocess_data


def evaluate_model(model, X_test, y_test):
    """
    Evaluira model pomoću regresionih metrika.
    """

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("Rezultati evaluacije")
    print("--------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"MSE:  {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²:   {r2:.4f}")

    results = pd.DataFrame({
        "Stvarna cijena": y_test.values,
        "Predviđena cijena": predictions
    })

    results["Greška"] = (
        results["Stvarna cijena"] -
        results["Predviđena cijena"]
    ).abs()

    print("\nPrimjeri predviđanja:")
    print(results.head(10).round(2))

    return results


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    data_path = BASE_DIR / "data" / "cars.csv"
    model_path = BASE_DIR / "models" / "car_price_model.joblib"

    # Učitavanje i priprema podataka
    df = load_data(data_path)
    df = clean_data(df)
    df = add_features(df)

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    # Učitavanje sačuvanog modela
    model = joblib.load(model_path)

    # Evaluacija modela
    results = evaluate_model(
        model,
        X_test,
        y_test
    )