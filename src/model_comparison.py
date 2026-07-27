from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_cleaning import load_data, clean_data
from feature_engineering import add_features
from data_preprocessing import preprocess_data


def evaluate_predictions(y_true, predictions):
    """
    Izračunava regresione metrike.
    """

    mae = mean_absolute_error(y_true, predictions)
    mse = mean_squared_error(y_true, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_true, predictions)

    return mae, mse, rmse, r2


def compare_models(X_train, X_test, y_train, y_test, preprocessor):
    """
    Trenira i poredi više regresionih modela.
    """

    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }

    results = []

    for model_name, model in models.items():

        print(f"\nTreniranje modela: {model_name}")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae, mse, rmse, r2 = evaluate_predictions(
            y_test,
            predictions
        )

        results.append({
            "Model": model_name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R²:   {r2:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    return results_df


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    data_path = BASE_DIR / "data" / "cars.csv"
    results_path = BASE_DIR / "models" / "model_comparison.csv"

    df = load_data(data_path)
    df = clean_data(df)
    df = add_features(df)

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    print("Train skup:", X_train.shape)
    print("Test skup:", X_test.shape)

    comparison_results = compare_models(
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )

    print("\nKonačno poređenje modela:")
    print(comparison_results.round(2))

    comparison_results.to_csv(
        results_path,
        index=False
    )

    print(f"\nRezultati su sačuvani u: {results_path}")

    best_model = comparison_results.iloc[0]

    print("\nNajbolji model:")
    print(best_model["Model"])
    print(f"MAE: {best_model['MAE']:.2f}")
    print(f"RMSE: {best_model['RMSE']:.2f}")
    print(f"R²: {best_model['R2']:.4f}")