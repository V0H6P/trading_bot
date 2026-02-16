import pandas as pd
from sqlalchemy import create_engine
import torch


ENGINE_URL = "mysql+pymysql://trading_user:MotDePasseUltraSecret42!@localhost:3306/trading"
engine = create_engine(ENGINE_URL)

# Nouvelle fonction pour lire les prix d'ouverture par ordre croissant du temps
# en donnant un temps de départ et un nombre de points
def read_open(start_time, nb_of_points=100):
    query = f"select timestamp, open from BTCUSDT where timestamp >= '{start_time}' and timestamp < DATE_ADD('{start_time}', INTERVAL {nb_of_points} MINUTE) order by timestamp limit {nb_of_points};"
    return pd.read_sql(query, con=engine)

def sql_to_df_between_2_date(start_time, end_time, table:str="btcusdt"):
    """
    Docstring for sql_to_df_between_2_date

    Renvoie un dataframe pandas contenant les timestamp et les opens entre les dates précisées depuis la table précisée
    
    :param start_time: date de début au format YYYY-MM-DD hh:mm:ss
    :param end_time: date de fin, même format
    :param table: nom de la table dans laquelle chercher les données : btcusdt (1min), btcusdt_15min, btcusdt_1h
    :type table: str
    """
    query = f"select timestamp, open from {table} where timestamp >= '{start_time}' and timestamp < '{end_time}' order by timestamp;"
    return pd.read_sql(query, con=engine)

def sql_to_df_between_2_date_OHLCVT(start_time, end_time, table:str='btcusdt'):
    """
    Docstring for sql_to_df_between_2_date_OHLCVT

    Renvoie un dataframe pandas contenant OHLCVT entre les dates précisées depuis la table précisée
    
    :param start_time: date de début au format YYYY-MM-DD hh:mm:ss
    :param end_time: date de fin, même format
    :param table: nom de la table dans laquelle chercher les données : btcusdt (1min), btcusdt_15min, btcusdt_1h
    :type table: str
    """
    query = f"select timestamp, open, high, low, close, volume from {table} where timestamp >= '{start_time}' and timestamp < '{end_time}' order by timestamp;"
    return pd.read_sql(query, con=engine)

if __name__ == "__main__":
    df = sql_to_df_between_2_date_OHLCVT("2025-11-15 00:00:00", "2026-02-9 17:20:00", "btcusdt_15min")
    print(df.head())