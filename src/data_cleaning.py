import pandas as pd
from pathlib import Path


def load_data(file_path):
    """
    Učitava skup podataka.
    """
    return pd.read_csv(file_path)


def clean_data(df):
    """
    Osnovno čišćenje podataka.
    """

    # Preimenuj kolone
    df.columns = (
        df.columns
        .str.lower()
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
        .str.replace(" ", "_")
    )

    # Ukloni duplikate
    df = df.drop_duplicates()

    return df


if __name__ == "__main__":

    # Putanja do glavnog foldera projekta
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Putanja do cars.csv
    file_path = BASE_DIR / "data" / "cars.csv"

    # Učitavanje i čišćenje podataka
    df = load_data(file_path)
    df = clean_data(df)

    print("Prvih 5 redova:")
    print(df.head())

    print("\nInformacije o podacima:")
    print(df.info())

    print("\nDimenzije skupa podataka:")
    print(df.shape)