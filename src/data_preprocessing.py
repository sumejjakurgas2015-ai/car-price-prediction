import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_cleaning import load_data, clean_data
from feature_engineering import add_features


def preprocess_data(df):

    # Ciljna varijabla
    y = df["priceusd"]

    # Ulazne karakteristike
    X = df.drop("priceusd", axis=1)

    # Numeričke kolone
    numeric_features = [
        "year",
        "mileagekilometers",
        "volumecm3",
        "car_age",
        "mileage_per_year",
        "engine_volume_liters"
    ]

    # Kategorijske kolone
    categorical_features = [
        "make",
        "model",
        "condition",
        "fuel_type",
        "color",
        "transmission",
        "drive_unit",
        "segment",
        "brand_model",
        "is_newer_car",
        "is_high_mileage"
    ]

    # Obrada numeričkih podataka
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # Obrada kategorijskih podataka
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # Kombinovanje
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Podjela na train i test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    file_path = BASE_DIR / "data" / "cars.csv"

    df = load_data(file_path)

    df = clean_data(df)

    df = add_features(df)

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    print("Train skup:", X_train.shape)
    print("Test skup:", X_test.shape)