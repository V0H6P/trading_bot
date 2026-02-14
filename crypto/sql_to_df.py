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

def sql_to_df_between_2_date(start_time, end_time):
    query = f"select timestamp, open from BTCUSDT where timestamp >= '{start_time}' and timestamp < '{end_time}' order by timestamp;"
    return pd.read_sql(query, con=engine)

def sql_to_df_between_2_date_OHLCVT(start_time, end_time):
    query = f"select timestamp, open, high, low, close, volume from BTCUSDT where timestamp >= '{start_time}' and timestamp < '{end_time}' order by timestamp;"
    return pd.read_sql(query, con=engine)

if __name__ == "__main__":
    df = sql_to_df_between_2_date("2025-11-15 00:00:00", "2025-12-04 17:20:00")
    print(df.head())