from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from data_cleaning import load_data, clean_data
from feature_engineering import add_features
from data_preprocessing import preprocess_data


def train_model(X_train, y_train, preprocessor):
    """
    Pravi pipeline, obrađuje podatke i trenira
    Random Forest regresioni model.
    """

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    print("Treniranje modela je počelo...")
    print("Ovo može trajati nekoliko minuta.")

    model_pipeline.fit(X_train, y_train)

    print("Model je uspješno istreniran.")

    return model_pipeline


def save_model(model_pipeline, model_path):
    """
    Čuva trenirani model u .joblib formatu.
    """

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model_pipeline, model_path)

    print(f"Model je sačuvan u: {model_path}")


if __name__ == "__main__":

    # Glavni folder projekta
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Putanje
    data_path = BASE_DIR / "data" / "cars.csv"
    model_path = BASE_DIR / "models" / "car_price_model.joblib"

    # Učitavanje podataka
    df = load_data(data_path)

    # Čišćenje
    df = clean_data(df)

    # Dodavanje novih karakteristika
    df = add_features(df)

    # Podjela podataka i priprema preprocessora
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    print("Train skup:", X_train.shape)
    print("Test skup:", X_test.shape)

    # Treniranje modela
    trained_model = train_model(
        X_train,
        y_train,
        preprocessor
    )

    # Čuvanje modela
    save_model(
        trained_model,
        model_path
    )