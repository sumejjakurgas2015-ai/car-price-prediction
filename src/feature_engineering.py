import pandas as pd
from pathlib import Path

from data_cleaning import load_data, clean_data


def add_features(df):
    """
    Dodaje nove karakteristike korisne za predviđanje cijene.
    """

    df = df.copy()

    # Starost automobila
    reference_year = 2026
    df["car_age"] = reference_year - df["year"]

    # Sprečavanje dijeljenja sa nulom
    df["car_age"] = df["car_age"].clip(lower=1)

    # Prosječna kilometraža po godini
    df["mileage_per_year"] = (
        df["mileagekilometers"] / df["car_age"]
    )

    # Zapremina motora u litrima
    df["engine_volume_liters"] = df["volumecm3"] / 1000

    # Da li je automobil noviji
    df["is_newer_car"] = (df["year"] >= 2015).astype(int)

    # Da li automobil ima visoku kilometražu
    df["is_high_mileage"] = (
        df["mileagekilometers"] >= 250000
    ).astype(int)

    # Kombinacija marke i modela
    df["brand_model"] = (
        df["make"].astype(str)
        + "_"
        + df["model"].astype(str)
    )

    return df


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    file_path = BASE_DIR / "data" / "cars.csv"

    df = load_data(file_path)
    df = clean_data(df)
    df = add_features(df)

    print("Prvih 5 redova sa novim karakteristikama:")
    print(df.head())

    print("\nNove kolone:")
    print(
        df[
            [
                "car_age",
                "mileage_per_year",
                "engine_volume_liters",
                "is_newer_car",
                "is_high_mileage",
                "brand_model"
            ]
        ].head()
    )

    print("\nDimenzije skupa podataka:")
    print(df.shape)