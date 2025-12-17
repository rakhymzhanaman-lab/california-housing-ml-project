import pandas as pd
import numpy as np


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создание новых признаков на основе исходных данных
    """
    df = df.copy()

    # Бины возраста домов
    df['HouseAge_bin'] = pd.cut(
        df['HouseAge'],
        bins=[0, 10, 20, 30, 40, 60],
        labels=['0-10', '10-20', '20-30', '30-40', '40+']
    )

    # Соотношение комнат к спальням
    df['Rooms_per_Bedroom'] = df['AveRooms'] / df['AveBedrms']

    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Финальная подготовка данных перед моделированием
    """
    df = create_features(df)

    # One-Hot Encoding
    df = pd.get_dummies(df, drop_first=True)

    # Удаление возможных бесконечных значений
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    return df
